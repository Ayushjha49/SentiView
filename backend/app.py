"""
=============================================================================
app.py — FastAPI backend for YouTube Sentiment Analysis
=============================================================================

ROUTES:
  POST   /api/analyze                 — Fetch + classify, answer when done (kept for scripts)
  POST   /api/jobs                    — Start an analysis job, returns its id at once
  GET    /api/jobs/{id}/events        — Live progress (Server-Sent Events):
                                        started, fetched, classified, then done | failed | cancelled
  GET    /api/jobs/{id}               — Job state and result (if done)
  DELETE /api/jobs/{id}               — Cancel a running job
  GET    /api/jobs/{id}/comments      — Per-comment results, paginated and filterable
  GET    /api/health                  — Health check / model status
  GET    /api/demo                    — Demo response (no API key needed)

USAGE:
  cd backend
  uvicorn app:app --host 0.0.0.0 --port 8000 --reload

PRODUCTION:
  uvicorn app:app --host 0.0.0.0 --port 8000
  (each worker loads its own copy of the models: ~0.75 GB RSS with MuRIL,
  more once MiniLM has been requested too)
"""

import asyncio
import json
import logging
import os
import re
import sys
import time
import uuid
from contextlib import asynccontextmanager
from typing import Callable, Dict, List, Optional, Tuple

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse

load_dotenv()
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from jobs import Job, JobsBusy, JobStore
from predictor import (
    AnalysisCancelled,
    ModelUnavailableError,
    NoValidCommentsError,
    get_predictor,
    model_label,
)
from schemas import (
    AnalyzeRequest,
    AnalyzeResponse,
    CommentItem,
    CommentsPage,
    ErrorResponse,
    HealthResponse,
    JobCreated,
    ModelInfo,
    SentimentDistribution,
)
from src import config as _cfg

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(name)s — %(message)s',
)
logger = logging.getLogger(__name__)

# ── Load environment ──────────────────────────────────────────────────────
YOUTUBE_API_KEY = os.getenv('YOUTUBE_API_KEY', '')
DEMO_MODE = os.getenv('DEMO_MODE', 'false').lower() == 'true'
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
                record.args = tuple(scrub_secrets(a) if isinstance(a, str) else a for a in record.args)
            elif isinstance(record.args, dict):
                record.args = {
                    k: scrub_secrets(v) if isinstance(v, str) else v for k, v in record.args.items()
                }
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

JOBS = JobStore(
    _cfg.MAX_CONCURRENT_JOBS, _cfg.JOB_TTL_SECONDS, _cfg.MAX_STORED_JOBS, _cfg.MAX_STORED_COMMENTS
)


# ── App lifecycle ─────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Pre-load models when server starts."""
    install_log_scrubber()  # uvicorn may have added handlers after import
    logger.info('🚀 Server starting — loading the sentiment model...')
    if DEMO_MODE:
        logger.warning('DEMO_MODE=true — /api/analyze returns canned demo comments.')
    elif not YOUTUBE_API_KEY:
        logger.warning('YOUTUBE_API_KEY is not set — /api/analyze will return 503.')
    try:
        predictor = get_predictor()
        if predictor.transformer_name:
            logger.info(f'✅ Models ready: {predictor.loaded_models()} (MiniLM loads on first request)')
        else:
            logger.warning(
                '⚠️  No sentiment model loaded: /api/health reports degraded and analysis returns 503. '
                'Put a model folder under models/stage4/ (see ONNX_MODEL in backend/.env.example).'
            )
    except Exception as e:
        logger.warning(f'⚠️  Predictor not ready at startup: {e}')

    yield
    logger.info('Server shutting down.')


# ── FastAPI app ───────────────────────────────────────────────────────────
app = FastAPI(
    title='YouTube Sentiment Analysis API',
    description='Analyze sentiment of YouTube video comments with MuRIL or MiniLM transformers',
    version='1.0.0',
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=['*'],
    allow_headers=['*'],
)


# ── Routes ────────────────────────────────────────────────────────────────
@app.get('/api/health', response_model=HealthResponse)
async def health_check():
    """Check API and model status. Never raises: reports 'degraded' instead (BE-11)."""
    try:
        predictor = get_predictor()
        name = predictor.transformer_name
        models = [ModelInfo(**m) for m in predictor.models_info()]  # never loads MiniLM
    except Exception:
        logger.exception('[health] predictor unavailable')
        return HealthResponse(status='degraded', models_loaded=[])
    if not name:
        error = 'No model in ONNX_MODEL loaded; analysis returns 503. See the server log.'
    elif predictor.main_error:
        error = f'The first choice in ONNX_MODEL did not load; serving {name}. See the server log.'
    else:
        error = None
    return HealthResponse(
        status='ok' if name else 'degraded',
        models_loaded=predictor.loaded_models(),
        models=models,
        default_model=f'transformer:{name}' if name else None,
        transformer_error=error,
    )


def _unavailable_message(predictor, mode: str) -> str:
    from predictor import MINILM_UNAVAILABLE, MURIL_UNAVAILABLE, NO_MODEL

    if mode == 'minilm':
        return MINILM_UNAVAILABLE
    if mode == 'muril' and predictor.transformer_name:
        return MURIL_UNAVAILABLE
    return NO_MODEL


def _comment_rows(result) -> List[Dict]:
    return [
        CommentItem(
            index=i,
            text=cp.text,
            likes=cp.likes,
            published=cp.published,
            label=cp.sentiment,
            confidence=cp.confidence,
            scores=cp.scores,
            language_approx=cp.language,
        ).model_dump()
        for i, cp in enumerate(result.comment_predictions)
    ]


def run_analysis(
    request: AnalyzeRequest,
    on_started: Optional[Callable[[Dict], None]] = None,
    on_progress: Optional[Callable[[str, Dict], None]] = None,
    should_stop: Optional[Callable[[], bool]] = None,
) -> Tuple[AnalyzeResponse, List[Dict]]:
    """
    Fetch comments and classify them; shared by POST /api/analyze and jobs.

    on_started(info): once the video's details are known.
    on_progress(event, counts): 'fetched' / 'classified' after each page, with
        fetched, classified, skipped, target and total_on_video.
    should_stop(): True to cancel (raises predictor.AnalysisCancelled).
    Errors are raised as HTTPException with safe messages.
    """
    from src.config import COMMENT_ORDER, FETCH_TIMEOUT_SECONDS
    from src.youtube_fetcher import (
        PARTIAL_REASONS,
        YouTubeAPIError,
        extract_video_id,
        fetch_comments_mock,
        fetch_comments_pipelined,
        stop_message,
    )

    total_start = time.time()

    video_id = extract_video_id(request.url)
    if not video_id:
        raise HTTPException(status_code=400, detail='Invalid YouTube URL.')

    max_n = request.max_comments  # already clamped to config.MAX_COMMENTS
    order = request.order or COMMENT_ORDER  # 'relevance' (top) or 'time' (latest)
    predictor = get_predictor()
    stop_reason, stop_msg = 'demo', None
    meta: Dict = {}

    def started(metadata: Dict) -> None:
        meta.update(metadata)
        if on_started is not None:
            on_started(
                {
                    'video_id': metadata.get('video_id', ''),
                    'video_title': metadata.get('title', 'Unknown'),
                    'channel': metadata.get('channel', 'Unknown'),
                    'thumbnail': metadata.get('thumbnail', ''),
                    'total_comments_video': metadata.get('comment_count', 0),
                    'target': max_n,
                    'comment_order': 'demo' if DEMO_MODE else order,
                    'is_demo': DEMO_MODE,
                }
            )

    def progress(event: str, counts: Dict) -> None:
        if on_progress is not None:
            on_progress(event, {**counts, 'target': max_n, 'total_on_video': meta.get('comment_count', 0)})

    try:
        # Load the requested model before fetching (MiniLM on its first request), so a
        # model that cannot run costs no YouTube quota. Raises ModelUnavailableError.
        predictor.model_for(request.model)
        if DEMO_MODE:
            # Canned comments, clearly flagged; the user's video ID is NOT
            # attached so results can't be mistaken for a real analysis.
            logger.info('[API] DEMO_MODE — using canned demo comments')
            comments, metadata = fetch_comments_mock(n=max_n)
            started(metadata)
            result = predictor.analyze_video(
                comments, metadata, mode=request.model, on_progress=progress, should_stop=should_stop
            )
        elif not YOUTUBE_API_KEY:
            raise HTTPException(status_code=503, detail=NO_KEY_MESSAGE)
        else:
            job = fetch_comments_pipelined(
                video_id=video_id,
                api_key=YOUTUBE_API_KEY,
                max_comments=max_n,
                fetch_timeout=FETCH_TIMEOUT_SECONDS,  # 0 = no limit
                order=order,
            )
            job.metadata['video_id'] = video_id
            started(job.metadata)
            result = predictor.analyze_video_pipelined(
                job.pages,
                job.metadata,
                mode=request.model,
                on_stop=job.stop,
                on_progress=progress,
                should_stop=should_stop,
            )
            status = dict(job.status)
            if result.consumer_timed_out:
                status['stop_reason'] = 'consumer_timeout'
            stop_reason = status.get('stop_reason') or 'all_fetched'
            stop_msg = stop_message(status, job.metadata, FETCH_TIMEOUT_SECONDS)

    except (HTTPException, AnalysisCancelled):
        raise
    except NoValidCommentsError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ModelUnavailableError as e:
        # The message is written for users (predictor.py) and holds no paths.
        logger.error(f'[API] Model {request.model!r} unavailable: {e}')
        raise HTTPException(status_code=503, detail=str(e))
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

    response = AnalyzeResponse(
        success=True,
        video_id=result.video_id,
        video_title=result.video_title,
        channel=result.channel,
        thumbnail=result.thumbnail,
        total_comments_video=result.total_comments_video,
        fetched_count=result.fetched_count,
        analyzed_count=result.analyzed_count,
        skipped=result.skipped,
        overall_sentiment=result.overall_sentiment,
        verdict_strength=result.verdict_strength,
        net_score=result.net_score,
        agreement=result.agreement,
        margin_pp=result.margin_pp,
        mean_model_confidence=result.mean_model_confidence,
        distribution=SentimentDistribution(
            positive=result.distribution.get('positive', 0),
            negative=result.distribution.get('negative', 0),
            neutral=result.distribution.get('neutral', 0),
        ),
        top_positive=result.top_positive,
        top_negative=result.top_negative,
        processing_time_s=round(total_elapsed, 2),
        model_used=result.model_used,
        model_label=model_label(result.model_used.split(':', 1)[-1]),
        comment_order='demo' if DEMO_MODE else order,
        is_demo=DEMO_MODE,
        partial=stop_reason in PARTIAL_REASONS,
        stop_reason=stop_reason,
        stop_message=stop_msg,
    )
    return response, _comment_rows(result)


NO_KEY_MESSAGE = (
    'The server has no YouTube API key configured. '
    'Set YOUTUBE_API_KEY (or DEMO_MODE=true for canned demo data).'
)


# NOTE: a plain `def` on purpose (audit BE-01). FastAPI runs sync endpoints
# in a worker thread, so a long analysis does not block the event loop
# (and /api/health keeps answering).
@app.post('/api/analyze', response_model=AnalyzeResponse)
def analyze_video(request: AnalyzeRequest):
    """
    Fetch YouTube comments and predict sentiment; answers when done.
    The browser UI uses POST /api/jobs instead, for live progress.

    Body: {"url": "https://youtube.com/watch?v=...", "max_comments": 500, "model": "auto"}
    """
    response, comments = run_analysis(request)
    job = JOBS.add_finished(response.model_dump(), comments)  # for /api/jobs/{id}/comments
    job.result['job_id'] = response.job_id = job.id
    return response


# ── Jobs: live progress over Server-Sent Events ───────────────────────────
def _run_job(job: Job, request: AnalyzeRequest) -> None:
    try:
        response, comments = run_analysis(
            request,
            on_started=lambda info: job.emit('started', info),
            on_progress=job.emit,
            should_stop=job.cancel_event.is_set,
        )
    except AnalysisCancelled:
        logger.info(f'[Job {job.id[:6]}] cancelled')
        job.emit('cancelled', {'message': 'Analysis cancelled.'})
        return
    except HTTPException as e:
        job.fail(e.status_code, scrub_secrets(str(e.detail)))
        return
    except Exception:
        request_id = uuid.uuid4().hex[:8]
        logger.exception(f'Unhandled exception in job [request_id={request_id}]')
        job.fail(500, f'Internal server error (request_id={request_id})')
        return
    result = response.model_dump()
    result['job_id'] = job.id
    job.finish(result, comments)


def _get_job(job_id: str) -> Job:
    job = JOBS.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail='Unknown or expired job.')
    return job


@app.post('/api/jobs', response_model=JobCreated, status_code=202)
def create_job(request: AnalyzeRequest):
    """Start an analysis in the background; follow it at events_url."""
    from src.youtube_fetcher import extract_video_id

    # Fail fast on errors that need no fetch.
    if not extract_video_id(request.url):
        raise HTTPException(status_code=400, detail='Invalid YouTube URL.')
    if not DEMO_MODE and not YOUTUBE_API_KEY:
        raise HTTPException(status_code=503, detail=NO_KEY_MESSAGE)
    predictor = get_predictor()
    if not predictor.is_available(request.model):  # checked from files; does not load MiniLM
        raise HTTPException(status_code=503, detail=_unavailable_message(predictor, request.model))
    try:
        job = JOBS.submit(lambda job: _run_job(job, request))
    except JobsBusy:
        raise HTTPException(
            status_code=429, detail='The server is busy with other analyses. Please try again in a minute.'
        )
    return JobCreated(
        job_id=job.id,
        events_url=f'/api/jobs/{job.id}/events',
        comments_url=f'/api/jobs/{job.id}/comments',
    )


SSE_POLL_S = 0.2
SSE_KEEPALIVE_S = 15.0


@app.get('/api/jobs/{job_id}/events')
async def job_events(job_id: str, request: Request):
    """
    Server-Sent Events. Event types: started, fetched, classified (progress
    counts), then one of done (the full result), failed ({status, error}) or
    cancelled. Each event has an id; a reconnecting client sends Last-Event-ID
    and gets only the events after it.
    """
    job = _get_job(job_id)
    try:
        first = int(request.headers.get('last-event-id', '-1')) + 1
    except ValueError:
        first = 0

    async def stream():
        nxt, last_sent = first, time.monotonic()
        yield 'retry: 3000\n\n'
        while True:
            events = job.events_since(nxt)
            for eid, name, data in events:
                yield f'id: {eid}\nevent: {name}\ndata: {json.dumps(data)}\n\n'
                nxt = eid + 1
            if events:
                last_sent = time.monotonic()
            elif job.finished:
                return
            elif time.monotonic() - last_sent > SSE_KEEPALIVE_S:
                yield ': keep-alive\n\n'
                last_sent = time.monotonic()
            if await request.is_disconnected():
                return
            if not events:
                await asyncio.sleep(SSE_POLL_S)

    return StreamingResponse(
        stream(),
        media_type='text/event-stream',
        headers={'Cache-Control': 'no-cache', 'X-Accel-Buffering': 'no'},
    )


@app.get('/api/jobs/{job_id}')
def job_status(job_id: str):
    """State, latest progress counts, and the result once done (for clients without SSE)."""
    job = _get_job(job_id)
    progress = next(
        (d for _, name, d in reversed(job.events_since(0)) if name in ('fetched', 'classified')), None
    )
    return {
        'success': True,
        'job_id': job.id,
        'state': job.state,
        'progress': progress,
        'result': job.result,
        'error': job.error,
    }


@app.delete('/api/jobs/{job_id}', status_code=202)
def cancel_job(job_id: str):
    job = _get_job(job_id)
    if not job.finished:
        job.cancel()
    return {'success': True, 'job_id': job.id, 'state': job.state}


@app.get('/api/jobs/{job_id}/comments', response_model=CommentsPage)
def job_comments(
    job_id: str,
    page: int = Query(1, ge=1),
    page_size: int = Query(50, ge=1, le=200),
    label: Optional[str] = Query(None, pattern='^(negative|neutral|positive)$'),
    language_approx: Optional[str] = Query(None, max_length=20),
    sort: str = Query('original', pattern='^(original|likes|confidence)$'),
):
    """
    Per-comment results of a finished job. language_approx is a rough word-list
    tag (see schemas.CommentItem), usable as a filter. Only classified comments are listed
    (skipped ones are counted in the result's `skipped`). sort=likes and
    sort=confidence are descending; 'original' is the order YouTube returned.
    """
    job = _get_job(job_id)
    if job.state != 'done':
        raise HTTPException(status_code=409, detail=f'No results: the job is {job.state}.')
    rows = job.comments
    if label:
        rows = [r for r in rows if r['label'] == label]
    if language_approx:
        rows = [r for r in rows if r['language_approx'] == language_approx]
    if sort == 'likes':
        rows = sorted(rows, key=lambda r: (-r['likes'], r['index']))
    elif sort == 'confidence':
        rows = sorted(rows, key=lambda r: (-r['confidence'], r['index']))
    total = len(rows)
    start = (page - 1) * page_size
    return CommentsPage(
        job_id=job.id,
        total=total,
        page=page,
        page_size=page_size,
        pages=max(1, -(-total // page_size)),
        items=rows[start : start + page_size],
    )


@app.get('/api/demo')
async def demo():
    """
    Canned example response in the /api/analyze format (no API key or
    models needed). All numbers are illustrative, not measured.
    """
    return {
        'success': True,
        'video_id': 'demo_video',
        'video_title': 'Demo Video — illustrative example',
        'channel': 'Demo Channel',
        'thumbnail': '',
        'total_comments_video': 12500,
        'fetched_count': 520,
        'analyzed_count': 500,
        'skipped': {'empty_from_api': 12, 'spam': 3, 'devanagari': 4, 'other_script': 0, 'no_usable_text': 1},
        'overall_sentiment': 'positive',
        'verdict_strength': 'clear',
        'net_score': 0.426,
        'agreement': 0.614,
        'margin_pp': 41.6,
        'mean_model_confidence': 0.78,
        'distribution': {
            'positive': 61.4,
            'negative': 18.8,
            'neutral': 19.8,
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
        'model_used': 'demo',
        'model_label': 'Demo',
        'comment_order': 'demo',
        'is_demo': True,
        'partial': False,
        'stop_reason': 'demo',
        'stop_message': None,
    }


# ── Exception handlers ────────────────────────────────────────────────────
@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    return JSONResponse(
        status_code=exc.status_code,
        content=ErrorResponse(
            success=False,
            error=scrub_secrets(str(exc.detail)),
        ).model_dump(),
    )


@app.exception_handler(Exception)
async def general_exception_handler(request, exc):
    # Never return exception text to the client (audit SC-02): it can contain
    # URLs, file paths or secrets. Log it (scrubbed) with a request ID instead.
    request_id = uuid.uuid4().hex[:8]
    logger.exception(f'Unhandled exception [request_id={request_id}]')
    return JSONResponse(
        status_code=500,
        content=ErrorResponse(
            success=False,
            error='Internal server error',
            detail=f'request_id={request_id}',
        ).model_dump(),
    )


if __name__ == '__main__':
    import uvicorn

    uvicorn.run(
        'app:app',
        host='0.0.0.0',
        port=8000,
        reload=True,
        log_level='info',
    )
