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
  One worker: jobs, limits and progress live in this process's memory, and
  each worker would load its own copy of the models (~0.75 GB RSS with MuRIL,
  more once MiniLM has been requested too). backend/Dockerfile runs one.

PUBLIC LIMITS (off unless set; src/config.py, limits.py): PUBLIC_MAX_COMMENTS,
  RATE_LIMIT_PER_HOUR (per visitor, address read with TRUSTED_PROXY_HOPS),
  YOUTUBE_DAILY_QUOTA, MAX_CONCURRENT_JOBS=1 (one analysis at a time).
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
from limits import DailyQuota, QuotaExhausted, RateLimiter, Reservation, client_ip, units_for
from predictor import (
    AnalysisCancelled,
    ModelUnavailableError,
    NoValidCommentsError,
    get_predictor,
    model_label,
)
from schemas import MAX_COMMENTS as COMMENT_LIMIT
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
_KEY_PARAM_RE = re.compile(r'(?i)((?:key|sig)=)[^&\s\'"]+')


def scrub_secrets(text: str) -> str:
    """Remove the API key, the model download URL (MODEL_BASE_URL, which may hold a
    storage token) and any `key=` or `sig=` URL parameter from a string."""
    if not text:
        return text
    base = _cfg.MODEL_BASE_URL
    if base:
        text = text.replace(base, '<model-url>')
        query = base.partition('?')[2]
        if query:
            text = text.replace(query, '<redacted>')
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
RATE = RateLimiter(_cfg.RATE_LIMIT_PER_HOUR)  # analyses per visitor per hour (0 = off)
QUOTA = DailyQuota(_cfg.YOUTUBE_DAILY_QUOTA)  # YouTube units per day (0 = off)


# ── App lifecycle ─────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Pre-load models when server starts."""
    install_log_scrubber()  # uvicorn may have added handlers after import
    t0 = time.time()
    if _cfg.MODEL_BASE_URL:
        # Deployments: fetch a missing model folder before loading (src/model_store.py).
        from src.model_store import prepare_models

        logger.info('Checking model files (MODEL_BASE_URL is set)...')
        try:
            await asyncio.to_thread(
                prepare_models,
                _cfg.ONNX_MODEL,
                _cfg.MINILM_MODEL,
                _cfg.STAGE4_MODELS_DIR,
                _cfg.MODEL_BASE_URL,
            )
        except Exception as e:
            logger.error(f'Model download step failed ({type(e).__name__}); loading what is on disk.')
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
    logger.info(f'Startup took {time.time() - t0:.1f}s')
    _log_limits()

    yield
    logger.info('Server shutting down.')


def _log_limits() -> None:
    on = []
    if _cfg.PUBLIC_MAX_COMMENTS > 0:
        on.append(f'max {COMMENT_LIMIT:,} comments')
    if RATE.enabled:
        on.append(f'{RATE.limit} analyses per visitor per hour (proxy hops {_cfg.TRUSTED_PROXY_HOPS})')
    if QUOTA.enabled:
        on.append(f'YouTube budget {QUOTA.budget:,} units a day')
    if JOBS.max_running == 1:
        on.append('one analysis at a time')
    logger.info('Public limits: ' + ('; '.join(on) if on else 'none'))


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
        max_comments=COMMENT_LIMIT,
        analyses_per_hour=RATE.limit if RATE.enabled else None,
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
    quota: Optional[Reservation] = None,
) -> Tuple[AnalyzeResponse, List[Dict]]:
    """
    Fetch comments and classify them; shared by POST /api/analyze and jobs.

    on_started(info): once the video's details are known.
    on_progress(event, counts): 'fetched' / 'classified' after each page, with
        fetched, classified, skipped, target and total_on_video.
    should_stop(): True to cancel (raises predictor.AnalysisCancelled).
    quota: the daily YouTube budget reserved for this analysis (limits.py); every
        YouTube request is counted against it.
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

    max_n = request.max_comments  # already clamped to config.COMMENT_LIMIT (schemas.py)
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
                on_request=quota.spend if quota is not None else None,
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


def busy_message() -> str:
    if JOBS.max_running == 1:
        return 'Another analysis is running. This server runs one at a time, so please try again in a minute.'
    return 'The server is busy with other analyses. Please try again in a minute.'


def _too_many_message(wait_s: int) -> str:
    minutes = max(1, -(-wait_s // 60))
    when = 'about a minute' if minutes == 1 else f'about {minutes} minutes'
    return (
        f'You have started {RATE.limit} analyses in the last hour, the most this server allows. '
        f'Please try again in {when}.'
    )


def _visitor(http_request: Request) -> str:
    peer = http_request.client.host if http_request.client else None
    return client_ip(peer, http_request.headers.get('x-forwarded-for'), _cfg.TRUSTED_PROXY_HOPS)


def _admit(http_request: Request, request: AnalyzeRequest) -> Tuple[str, Optional[Reservation]]:
    """Public limits checked before an analysis starts: the visitor's hourly limit, then
    the day's YouTube budget (not needed for demo data). Returns (visitor, reservation).
    The caller releases the reservation when the analysis ends, or if it does not start."""
    visitor = _visitor(http_request)
    wait = RATE.retry_after(visitor)
    if wait:
        raise HTTPException(
            status_code=429, detail=_too_many_message(wait), headers={'Retry-After': str(wait)}
        )
    if DEMO_MODE:
        return visitor, None
    try:
        return visitor, QUOTA.reserve(units_for(request.max_comments))
    except QuotaExhausted:
        from src.youtube_fetcher import DAILY_BUDGET_MESSAGE

        raise HTTPException(status_code=503, detail=DAILY_BUDGET_MESSAGE)


def _busy_error() -> HTTPException:
    return HTTPException(status_code=429, detail=busy_message(), headers={'Retry-After': '30'})


# NOTE: a plain `def` on purpose (audit BE-01). FastAPI runs sync endpoints
# in a worker thread, so a long analysis does not block the event loop
# (and /api/health keeps answering).
@app.post('/api/analyze', response_model=AnalyzeResponse)
def analyze_video(request: AnalyzeRequest, http_request: Request):
    """
    Fetch YouTube comments and predict sentiment; answers when done.
    The browser UI uses POST /api/jobs instead, for live progress.

    Body: {"url": "https://youtube.com/watch?v=...", "max_comments": 500, "model": "auto"}
    """
    visitor, quota = _admit(http_request, request)
    try:
        with JOBS.slot():  # counts toward MAX_CONCURRENT_JOBS like a background job
            RATE.record(visitor)
            response, comments = run_analysis(request, quota=quota)
    except JobsBusy:
        raise _busy_error()
    finally:
        if quota is not None:
            quota.release()
    job = JOBS.add_finished(response.model_dump(), comments)  # for /api/jobs/{id}/comments
    job.result['job_id'] = response.job_id = job.id
    return response


# ── Jobs: live progress over Server-Sent Events ───────────────────────────
def _run_job(job: Job, request: AnalyzeRequest, quota: Optional[Reservation] = None) -> None:
    try:
        response, comments = run_analysis(
            request,
            on_started=lambda info: job.emit('started', info),
            on_progress=job.emit,
            should_stop=job.cancel_event.is_set,
            quota=quota,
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
    finally:
        if quota is not None:
            quota.release()  # units reserved but not sent go back to the day's budget
    result = response.model_dump()
    result['job_id'] = job.id
    job.finish(result, comments)


def _get_job(job_id: str) -> Job:
    job = JOBS.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail='Unknown or expired job.')
    return job


@app.post('/api/jobs', response_model=JobCreated, status_code=202)
def create_job(request: AnalyzeRequest, http_request: Request):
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
    visitor, quota = _admit(http_request, request)
    try:
        job = JOBS.submit(lambda job: _run_job(job, request, quota))
    except JobsBusy:
        if quota is not None:
            quota.release()
        raise _busy_error()
    RATE.record(visitor)  # only analyses that started count toward the hourly limit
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

    With SSE_MAX_STREAM_SECONDS set (online, below the proxy's ~4 minute request
    limit), a stream that has been open that long ends after a complete event,
    and the browser reconnects with Last-Event-ID.
    """
    job = _get_job(job_id)
    try:
        first = int(request.headers.get('last-event-id', '-1')) + 1
    except ValueError:
        first = 0

    max_open = _cfg.SSE_MAX_STREAM_SECONDS

    async def stream():
        nxt, last_sent = first, time.monotonic()
        opened = last_sent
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
            if max_open > 0 and time.monotonic() - opened >= max_open and not job.finished:
                return  # the client reconnects and resumes after the last event it got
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
        headers=getattr(exc, 'headers', None),  # e.g. Retry-After on 429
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
