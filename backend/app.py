"""
=============================================================================
app.py — FastAPI backend for YouTube Sentiment Analysis
=============================================================================

ROUTES:
  POST /api/analyze  — Fetch comments + predict sentiment for a YouTube video
  GET  /api/health   — Health check / model status
  GET  /api/demo     — Demo response (no API key needed)

USAGE:
  cd backend
  uvicorn app:app --host 0.0.0.0 --port 8000 --reload

PRODUCTION:
  uvicorn app:app --host 0.0.0.0 --port 8000
  (each worker loads its own copy of the models, ~1 GB RSS measured in Stage 0)
"""

import os
import re
import sys
import time
import uuid
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from dotenv import load_dotenv

load_dotenv()
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from schemas import AnalyzeRequest, AnalyzeResponse, ErrorResponse, HealthResponse, SentimentDistribution
from predictor import SentimentPredictor, get_predictor, NoValidCommentsError

logging.basicConfig(
    level  = logging.INFO,
    format = '%(asctime)s [%(levelname)s] %(name)s — %(message)s',
)
logger = logging.getLogger(__name__)

# ── Load environment ──────────────────────────────────────────────────────
YOUTUBE_API_KEY = os.getenv('YOUTUBE_API_KEY', '')
DEMO_MODE       = os.getenv('DEMO_MODE', 'false').lower() == 'true'
ALLOWED_ORIGINS = os.getenv('ALLOWED_ORIGINS', 'http://localhost:3000').split(',')


# ── Secret scrubbing (audit SC-01) ────────────────────────────────────────
_KEY_PARAM_RE = re.compile(r'(?i)(key=)[^&\s\'"]+')


def scrub_secrets(text: str) -> str:
    """Remove the API key (and any `key=` URL parameter) from a string."""
    if not text:
        return text
    text = _KEY_PARAM_RE.sub(r'\1<redacted>', text)
    if YOUTUBE_API_KEY:
        text = text.replace(YOUTUBE_API_KEY, '<redacted>')
    return text


class SecretScrubFilter(logging.Filter):
    """Logging filter that redacts secrets from messages and tracebacks."""

    _formatter = logging.Formatter()

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            # Scrub msg and args separately: some formatters (uvicorn's access
            # log) read record.args directly, so they must keep their shape.
            if isinstance(record.msg, str):
                record.msg = scrub_secrets(record.msg)
            if isinstance(record.args, tuple):
                record.args = tuple(scrub_secrets(a) if isinstance(a, str) else a
                                    for a in record.args)
            elif isinstance(record.args, dict):
                record.args = {k: scrub_secrets(v) if isinstance(v, str) else v
                               for k, v in record.args.items()}
            if record.exc_info and not record.exc_text:
                record.exc_text = self._formatter.formatException(record.exc_info)
            if record.exc_text:
                record.exc_text = scrub_secrets(record.exc_text)
        except Exception:
            pass
        return True


def install_log_scrubber() -> None:
    """Attach the scrub filter to every handler of the root and uvicorn loggers."""
    scrubber = SecretScrubFilter()
    for name in (None, 'uvicorn', 'uvicorn.error', 'uvicorn.access'):
        for handler in logging.getLogger(name).handlers:
            if not any(isinstance(f, SecretScrubFilter) for f in handler.filters):
                handler.addFilter(scrubber)


install_log_scrubber()


# ── App lifecycle ─────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Pre-load models when server starts."""
    install_log_scrubber()   # uvicorn may have added handlers after import
    logger.info('🚀 Server starting — loading ML/DL models...')
    if DEMO_MODE:
        logger.warning('DEMO_MODE=true — /api/analyze returns canned demo comments.')
    elif not YOUTUBE_API_KEY:
        logger.warning('YOUTUBE_API_KEY is not set — /api/analyze will return 503.')
    try:
        predictor = get_predictor()
        loaded    = []
        if predictor._ml_loaded:
            loaded.append('ml_ensemble')
        if predictor._dl_loaded:
            loaded.append('dl_bilstm')
        logger.info(f'✅ Models ready: {loaded}')
    except Exception as e:
        logger.warning(f'⚠️  Models not loaded at startup: {e}')
        logger.warning('   Train models first with training/train_ml.py and training/train_dl.py')

    yield
    logger.info('Server shutting down.')


# ── FastAPI app ───────────────────────────────────────────────────────────
app = FastAPI(
    title       = 'YouTube Sentiment Analysis API',
    description = 'Analyze sentiment of YouTube video comments using ML + DL',
    version     = '1.0.0',
    lifespan    = lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins     = ALLOWED_ORIGINS,
    allow_credentials = True,
    allow_methods     = ['*'],
    allow_headers     = ['*'],
)


# ── Routes ────────────────────────────────────────────────────────────────
@app.get('/api/health', response_model=HealthResponse)
async def health_check():
    """Check API and model status. Never raises: reports 'degraded' instead (BE-11)."""
    try:
        predictor = get_predictor()
    except Exception:
        logger.exception('[health] predictor unavailable')
        return HealthResponse(status='degraded', models_loaded=[])
    loaded = []
    if predictor._ml_loaded:
        loaded.append('ml_ensemble')
    if predictor._dl_loaded:
        loaded.append('dl_bilstm')

    return HealthResponse(
        status           = 'ok' if loaded else 'degraded',
        models_loaded    = loaded,
        ml_model_version = getattr(predictor, 'ml_version', None),
    )


# NOTE: a plain `def` on purpose (audit BE-01). FastAPI runs sync endpoints
# in a worker thread, so a long analysis no longer blocks the event loop
# (and /api/health keeps answering). A proper job queue comes in Stage 5.
@app.post('/api/analyze', response_model=AnalyzeResponse)
def analyze_video(request: AnalyzeRequest):
    """
    Main endpoint: fetch YouTube comments and predict sentiment.

    Body:
        {
            "url": "https://youtube.com/watch?v=...",
            "max_comments": 500,
            "model": "ensemble"
        }
    """
    from src.youtube_fetcher import (
        extract_video_id,
        fetch_comments_pipelined,
        fetch_comments_mock,
        stop_message,
        YouTubeAPIError,
        PARTIAL_REASONS,
    )
    from src.config import FETCH_TIMEOUT_SECONDS, COMMENT_ORDER

    total_start = time.time()

    video_id = extract_video_id(request.url)
    if not video_id:
        raise HTTPException(status_code=400, detail='Invalid YouTube URL.')

    max_n     = request.max_comments          # already clamped to config.MAX_COMMENTS
    order     = request.order or COMMENT_ORDER  # 'relevance' (top) or 'time' (latest)
    predictor = get_predictor()
    stop_reason, stop_msg = 'demo', None

    try:
        if DEMO_MODE:
            # Canned comments, clearly flagged; the user's video ID is NOT
            # attached so results can't be mistaken for a real analysis.
            logger.info('[API] DEMO_MODE — using canned demo comments')
            comments, metadata = fetch_comments_mock(n=max_n)
            result = predictor.analyze_video(comments, metadata, mode=request.model)
        elif not YOUTUBE_API_KEY:
            raise HTTPException(
                status_code = 503,
                detail      = 'The server has no YouTube API key configured. '
                              'Set YOUTUBE_API_KEY (or DEMO_MODE=true for canned demo data).',
            )
        else:
            job = fetch_comments_pipelined(
                video_id      = video_id,
                api_key       = YOUTUBE_API_KEY,
                max_comments  = max_n,
                fetch_timeout = FETCH_TIMEOUT_SECONDS,  # 0 = no limit
                order         = order,
            )
            job.metadata['video_id'] = video_id
            result = predictor.analyze_video_pipelined(job.pages, job.metadata, mode=request.model,
                                                       on_stop=job.stop)
            status = dict(job.status)
            if result.consumer_timed_out:
                status['stop_reason'] = 'consumer_timeout'
            stop_reason = status.get('stop_reason') or 'all_fetched'
            stop_msg    = stop_message(status, job.metadata, FETCH_TIMEOUT_SECONDS)

    except HTTPException:
        raise
    except NoValidCommentsError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except YouTubeAPIError as e:
        # Messages are written by youtube_fetcher and never contain the URL/key.
        raise HTTPException(status_code=e.status_code, detail=str(e))
    except RuntimeError:
        logger.exception('[API] Model error')
        raise HTTPException(status_code=503, detail='Sentiment model unavailable.')

    total_elapsed = time.time() - total_start
    logger.info(
        f'[API] ✅ Done in {total_elapsed:.1f}s | '
        f'{result.analyzed_count}/{result.fetched_count} classified | '
        f'Overall: {result.overall_sentiment} ({result.verdict_strength}) | stop: {stop_reason} | '
        f'Model: {result.model_used}'
    )

    return AnalyzeResponse(
        success               = True,
        video_id              = result.video_id,
        video_title           = result.video_title,
        channel               = result.channel,
        thumbnail             = result.thumbnail,
        total_comments_video  = result.total_comments_video,
        fetched_count         = result.fetched_count,
        analyzed_count        = result.analyzed_count,
        skipped               = result.skipped,
        overall_sentiment     = result.overall_sentiment,
        verdict_strength      = result.verdict_strength,
        net_score             = result.net_score,
        agreement             = result.agreement,
        margin_pp             = result.margin_pp,
        mean_model_confidence = result.mean_model_confidence,
        distribution          = SentimentDistribution(
            positive = result.distribution.get('positive', 0),
            negative = result.distribution.get('negative', 0),
            neutral  = result.distribution.get('neutral', 0),
        ),
        top_positive          = result.top_positive,
        top_negative          = result.top_negative,
        processing_time_s     = round(total_elapsed, 2),
        model_used            = result.model_used,
        comment_order         = 'demo' if DEMO_MODE else order,
        is_demo               = DEMO_MODE,
        partial               = stop_reason in PARTIAL_REASONS,
        stop_reason           = stop_reason,
        stop_message          = stop_msg,
        ml_model_version      = getattr(predictor, 'ml_version', None),
    )


@app.get('/api/demo')
async def demo():
    """
    Canned example response in the /api/analyze format (no API key or
    models needed). All numbers are illustrative, not measured.
    """
    return {
        'success'              : True,
        'video_id'             : 'demo_video',
        'video_title'          : 'Demo Video — illustrative example',
        'channel'              : 'Demo Channel',
        'thumbnail'            : '',
        'total_comments_video' : 12500,
        'fetched_count'        : 520,
        'analyzed_count'       : 500,
        'skipped'              : {'empty_from_api': 12, 'spam': 3, 'devanagari': 4,
                                  'other_script': 0, 'no_usable_text': 1},
        'overall_sentiment'    : 'positive',
        'verdict_strength'     : 'clear',
        'net_score'            : 0.426,
        'agreement'            : 0.614,
        'margin_pp'            : 41.6,
        'mean_model_confidence': 0.78,
        'distribution'         : {
            'positive' : 61.4,
            'negative' : 18.8,
            'neutral'  : 19.8,
        },
        'top_positive': [
            'This video is absolutely amazing! Best content ever 🔥',
            'ekdam ramro video thiyo yaar, helpful',
            'Great explanation, finally understood this properly',
        ],
        'top_negative': [
            'kasto bakwas video ho, time waste',
            'Worst video ever, completely misleading',
        ],
        'processing_time_s': 0.0,
        'model_used'       : 'demo',
        'comment_order'    : 'demo',
        'is_demo'          : True,
        'partial'          : False,
        'stop_reason'      : 'demo',
        'stop_message'     : None,
        'ml_model_version' : None,
    }


# ── Exception handlers ────────────────────────────────────────────────────
@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    return JSONResponse(
        status_code = exc.status_code,
        content     = ErrorResponse(
            success = False,
            error   = scrub_secrets(str(exc.detail)),
        ).model_dump(),
    )


@app.exception_handler(Exception)
async def general_exception_handler(request, exc):
    # Never return exception text to the client (audit SC-02): it can contain
    # URLs, file paths or secrets. Log it (scrubbed) with a request ID instead.
    request_id = uuid.uuid4().hex[:8]
    logger.exception(f'Unhandled exception [request_id={request_id}]')
    return JSONResponse(
        status_code = 500,
        content     = ErrorResponse(
            success = False,
            error   = 'Internal server error',
            detail  = f'request_id={request_id}',
        ).model_dump(),
    )


if __name__ == '__main__':
    import uvicorn
    uvicorn.run(
        'app:app',
        host      = '0.0.0.0',
        port      = 8000,
        reload    = True,
        log_level = 'info',
    )
