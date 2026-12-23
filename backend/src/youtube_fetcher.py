"""
=============================================================================
youtube_fetcher.py — Fetch comments from YouTube videos via Data API v3
=============================================================================

SETUP:
  1. Go to https://console.cloud.google.com
  2. Enable "YouTube Data API v3"
  3. Create API credentials → API Key
  4. Set YOUTUBE_API_KEY in your .env file

API QUOTA NOTE:
  YouTube API has a quota of 10,000 units/day (free).
  Each commentThreads.list call costs ~1 unit.
  With pagination (100 comments/page), 500 comments = ~5 API calls.

PERFORMANCE NOTES:
  - requests.Session() reuses the underlying TCP connection across all pages,
    avoiding the handshake overhead of opening a new connection every request.
    For 190 pages (19k comments) this saves meaningful latency.

  - REQUEST_DELAY_S defaults to 0.0 (no sleep between pages). The original
    0.1s sleep added ~19s of pure waiting on a 190-page fetch. Only set this
    above 0 in .env (YT_REQUEST_DELAY_S=0.1) if you hit 429 rate-limit errors.

  - fetch_comments_pipelined() starts a background thread immediately and
    returns (queue, metadata). The caller begins predicting page 1 while
    page 2 is still being fetched, overlapping network I/O with model compute.
"""

import logging
import os
import queue
import re
import threading
import time
from typing import Callable, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, urlparse

import requests
from dotenv import load_dotenv

from src.utils import timing_decorator

load_dotenv()
logger = logging.getLogger(__name__)

YOUTUBE_API_BASE = 'https://www.googleapis.com/youtube/v3'


class YouTubeAPIError(RuntimeError):
    """
    A YouTube API / network failure with a message that is safe to show to
    clients. The API key is sent in a header (never in the URL), and the
    message never includes the request URL or raw exception text (audit SC-01).
    """

    def __init__(self, message: str, status_code: int = 502):
        super().__init__(message)
        self.status_code = status_code


# Shown when the server's own daily YouTube budget (YOUTUBE_DAILY_QUOTA, limits.py) is spent.
DAILY_BUDGET_MESSAGE = (
    'This server has used its YouTube allowance for today. Please try again tomorrow '
    '(it resets at midnight Pacific time).'
)


def _count_request(on_request: Optional[Callable[[], bool]]) -> None:
    """Ask the quota budget before every YouTube request (each one costs a unit)."""
    if on_request is not None and not on_request():
        raise YouTubeAPIError(DAILY_BUDGET_MESSAGE, 503)


def _auth_headers(api_key: str) -> Dict[str, str]:
    # Header auth keeps the key out of URLs, so it can't leak via exception
    # messages, proxies or access logs.
    return {'X-Goog-Api-Key': api_key}


# Delay between page requests. Default 0.0 — no delay.
# The original 0.1s sleep wasted ~19s per 190-page fetch for no benefit.
# Only increase if you are hitting 429 rate-limit errors from the API.
# Configure via .env: YT_REQUEST_DELAY_S=0.1
try:
    REQUEST_DELAY_S = max(0.0, float(os.getenv('YT_REQUEST_DELAY_S', '0.0')))
except ValueError:
    REQUEST_DELAY_S = 0.0


# =============================================================================
# URL PARSING
# =============================================================================
_VIDEO_ID_RE = re.compile(r'^[A-Za-z0-9_-]{11}$')
_PATH_ID_PREFIXES = ('shorts', 'live', 'embed', 'v', 'e')
_YT_HOSTS = ('youtube.com', 'youtube-nocookie.com')


def _valid_id(vid: Optional[str]) -> Optional[str]:
    return vid if vid and _VIDEO_ID_RE.match(vid) else None


def extract_video_id(url: str) -> Optional[str]:
    """
    Extract and validate an 11-character YouTube video ID (audit BE-12).

    Accepts:
      - bare ID: dQw4w9WgXcQ
      - youtu.be/<id>
      - (www|m|music).youtube.com/watch?v=<id>
      - youtube.com/(shorts|live|embed|v|e)/<id>
      - youtube-nocookie.com/embed/<id>
    URLs without a scheme are accepted. Other hosts are rejected.
    """
    url = (url or '').strip()
    if _VIDEO_ID_RE.match(url):
        return url
    if '://' not in url:
        url = 'https://' + url

    try:
        parsed = urlparse(url)
    except ValueError:
        return None
    host = (parsed.hostname or '').lower()
    parts = [p for p in parsed.path.split('/') if p]

    if host in ('youtu.be', 'www.youtu.be'):
        return _valid_id(parts[0]) if parts else None

    if any(host == h or host.endswith('.' + h) for h in _YT_HOSTS):
        if parts and parts[0] == 'watch':
            return _valid_id(parse_qs(parsed.query).get('v', [None])[0])
        if len(parts) >= 2 and parts[0] in _PATH_ID_PREFIXES:
            return _valid_id(parts[1])
    return None


# =============================================================================
# VIDEO METADATA
# =============================================================================
@timing_decorator
def get_video_metadata(video_id: str, api_key: str) -> Dict:
    """Fetch video title, channel, view count, like count, comment count."""
    url = f'{YOUTUBE_API_BASE}/videos'
    params = {
        'part': 'snippet,statistics',
        'id': video_id,
    }
    try:
        resp = requests.get(url, params=params, headers=_auth_headers(api_key), timeout=10)
    except requests.exceptions.RequestException as e:
        raise YouTubeAPIError(f'Could not reach the YouTube API ({type(e).__name__}).')
    _handle_error_response(resp, video_id)
    data = resp.json()

    if not data.get('items'):
        raise YouTubeAPIError('Video not found (it may be private or deleted).', 404)

    item = data['items'][0]
    snippet = item.get('snippet', {})
    stats = item.get('statistics', {})

    return {
        'video_id': video_id,
        'title': snippet.get('title', 'Unknown'),
        'channel': snippet.get('channelTitle', 'Unknown'),
        'published_at': snippet.get('publishedAt', ''),
        'view_count': int(stats.get('viewCount', 0)),
        'like_count': int(stats.get('likeCount', 0)),
        'comment_count': int(stats.get('commentCount', 0)),
        'thumbnail': snippet.get('thumbnails', {}).get('medium', {}).get('url', ''),
    }


def _parse_comment_item(item: Dict) -> Dict:
    """Extract comment fields from a YouTube API commentThread item."""
    top = item['snippet']['topLevelComment']['snippet']
    return {
        'text': top.get('textDisplay', ''),
        'likes': top.get('likeCount', 0),
        'author': top.get('authorDisplayName', 'Anonymous'),
        'published': top.get('publishedAt', ''),
        'reply_count': item['snippet'].get('totalReplyCount', 0),
    }


# Reason codes from the API's error body (error.errors[].reason / error.details[].reason).
_QUOTA_REASONS = {'quotaExceeded', 'dailyLimitExceeded', 'rateLimitExceeded', 'userRateLimitExceeded'}
_KEY_REASONS = {
    'keyInvalid',
    'keyExpired',
    'API_KEY_INVALID',
    'API_KEY_EXPIRED',
    'ipRefererBlocked',
    'API_KEY_SERVICE_BLOCKED',
    'accessNotConfigured',
    'SERVICE_DISABLED',
}
_RETRY_STATUS = {429, 500, 502, 503, 504}
MAX_RETRIES = 3  # per request, for timeouts / connection errors / 5xx / 429
BACKOFF_BASE_S = 1.0  # 1 s, 2 s, 4 s


def _error_reasons(resp: requests.Response) -> set:
    try:
        err = resp.json().get('error', {})
    except ValueError:
        return set()
    reasons = {e.get('reason') for e in err.get('errors', []) if isinstance(e, dict)}
    reasons |= {d.get('reason') for d in err.get('details', []) if isinstance(d, dict)}
    return {r for r in reasons if r}


def _handle_error_response(resp: requests.Response, video_id: str) -> None:
    """
    Raise YouTubeAPIError for a non-2xx response, based on the API's error
    reason codes rather than its message text (audit BE-04). Messages are
    fixed strings; the API's own text is never passed through.
    """
    if resp.ok:
        return
    reasons = _error_reasons(resp)
    if 'commentsDisabled' in reasons:
        raise YouTubeAPIError('Comments are disabled for this video.', 403)
    if reasons & _QUOTA_REASONS:
        raise YouTubeAPIError(
            'The YouTube API quota for this server is used up. ' 'Please try again later (it resets daily).',
            503,
        )
    if reasons & _KEY_REASONS:
        raise YouTubeAPIError(
            'The server\'s YouTube API key was rejected. ' 'This is a server configuration problem.', 503
        )
    if resp.status_code == 404 or reasons & {'videoNotFound', 'notFound'}:
        raise YouTubeAPIError('Video not found (it may be private or deleted).', 404)
    if resp.status_code == 403:
        raise YouTubeAPIError('The YouTube API refused access to this video\'s comments.', 403)
    raise YouTubeAPIError(f'YouTube API returned HTTP {resp.status_code}.')


def _get_with_retries(
    session,
    url: str,
    params: Dict,
    deadline: Optional[float],
    stop_event: Optional[threading.Event] = None,
    on_request: Optional[Callable[[], bool]] = None,
) -> requests.Response:
    """GET with up to MAX_RETRIES retries (exponential backoff) on transient errors.
    on_request() is asked before every attempt (each one costs quota)."""
    for attempt in range(MAX_RETRIES + 1):
        last_exc = None
        _count_request(on_request)
        try:
            resp = session.get(url, params=params, timeout=15)
            if resp.status_code not in _RETRY_STATUS:
                return resp
        except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as e:
            last_exc, resp = e, None
        except requests.exceptions.RequestException as e:
            raise YouTubeAPIError(f'YouTube API request failed ({type(e).__name__}).')

        delay = BACKOFF_BASE_S * (2**attempt)
        out_of_time = deadline is not None and time.time() + delay >= deadline
        if attempt == MAX_RETRIES or out_of_time or (stop_event and stop_event.is_set()):
            if resp is not None:
                return resp  # let _handle_error_response map the status
            raise YouTubeAPIError(f'Could not reach the YouTube API ({type(last_exc).__name__}).')
        logger.warning(
            f'[YT] transient error (attempt {attempt + 1}/{MAX_RETRIES + 1}); retrying in {delay:.0f}s'
        )
        if stop_event is not None:
            stop_event.wait(delay)
        else:
            time.sleep(delay)
    raise AssertionError('unreachable')


# Why fetching stopped. 'partial' means the user got fewer comments than
# asked for although the video has more (audit BE-05, BE-15).
STOP_MESSAGES = {
    'max_reached': None,
    'all_fetched': None,
    'relevance_exhausted': (
        'YouTube returns only a limited number of "most relevant" comments '
        '({fetched:,} here) although this video has about {total:,} comments '
        'including replies. To analyze more, use the latest comments instead.'
    ),
    'fetch_timeout': 'Fetching stopped after the {timeout}s time limit; {fetched:,} comments were analyzed.',
    'consumer_timeout': 'Fetching stalled; only the {fetched:,} comments received so far were analyzed.',
}
PARTIAL_REASONS = {'relevance_exhausted', 'fetch_timeout', 'consumer_timeout'}


class FetchJob:
    """
    A background comment fetch. Read pages from `pages` (List[Dict] items,
    an Exception on error, then None). Call `stop()` if you stop reading
    early: the worker then exits instead of blocking on a full queue.
    `status` says why fetching stopped once the None sentinel arrives.
    """

    def __init__(self, metadata: Dict, queue_maxsize: int):
        self.metadata = metadata
        self.pages = queue.Queue(maxsize=queue_maxsize)
        self.stop_event = threading.Event()
        self.status = {'stop_reason': None, 'fetched': 0}
        self.thread: Optional[threading.Thread] = None

    def stop(self) -> None:
        self.stop_event.set()

    def put(self, item) -> bool:
        """Queue an item, giving up if the consumer has stopped."""
        while not self.stop_event.is_set():
            try:
                self.pages.put(item, timeout=0.5)
                return True
            except queue.Full:
                continue
        return False


def _stop_reason(order: str, fetched: int, max_comments: int, total_on_video: int) -> str:
    if fetched >= max_comments:
        return 'max_reached'
    # The API ended early. With order=relevance it caps the number of threads
    # (1,200 of 3,000 on a 2.4M-comment video in Stage 1a). comment_count
    # includes replies, so require a clear gap before calling it partial.
    if order == 'relevance' and total_on_video > 2 * fetched:
        return 'relevance_exhausted'
    return 'all_fetched'


def stop_message(status: Dict, metadata: Dict, fetch_timeout: int) -> Optional[str]:
    tmpl = STOP_MESSAGES.get(status.get('stop_reason'))
    if not tmpl:
        return None
    return tmpl.format(
        fetched=status.get('fetched', 0), total=metadata.get('comment_count', 0), timeout=fetch_timeout
    )


PAGE_SIZE = 100  # commentThreads maxResults


def page_buffer_size(max_comments: int) -> int:
    """Pages needed to buffer a full run, plus 2 for an error and the end marker."""
    return -(-max(int(max_comments), 1) // PAGE_SIZE) + 2


@timing_decorator
def fetch_comments_pipelined(
    video_id: str,
    api_key: str,
    max_comments: int = 500,
    order: str = 'relevance',
    fetch_timeout: int = 0,
    queue_maxsize: Optional[int] = None,
    on_request: Optional[Callable[[], bool]] = None,
) -> FetchJob:
    """
    Fetch video metadata (synchronously), then start fetching comment pages in
    a background thread and return a FetchJob immediately, so the caller can
    classify page 1 while page 2 is being fetched.

    fetch_timeout: stop after this many seconds (0 = no limit); the result
                   is then flagged partial ('fetch_timeout').
    queue_maxsize: max pages buffered. Default: the whole run (one page per
                   100 comments, plus room for the end marker), so fetching
                   never waits for the model and fetch time does not depend
                   on model speed. A 20,000-comment run is 200 pages, about
                   10 MB of comment dicts.
    on_request:    called before every YouTube request (the video's details and
                   each page attempt); returning False stops the fetch with
                   DAILY_BUDGET_MESSAGE (the server's daily budget, limits.py).
    """
    if not api_key:
        raise YouTubeAPIError('YouTube API key not set.', 503)

    _count_request(on_request)  # the video's details cost a unit too
    metadata = get_video_metadata(video_id, api_key)
    logger.info(
        f'[YT-Pipeline] Fetching: "{metadata["title"]}" | '
        f'{metadata["comment_count"]:,} total comments | order={order}'
    )

    if queue_maxsize is None:
        queue_maxsize = page_buffer_size(max_comments)
    job = FetchJob(metadata, queue_maxsize)

    def _worker():
        fetched, page_token = 0, None
        start = time.time()
        deadline = start + fetch_timeout if fetch_timeout > 0 else None
        reason = None
        try:
            with requests.Session() as session:
                session.headers.update(_auth_headers(api_key))
                while fetched < max_comments:
                    if job.stop_event.is_set():
                        reason = 'cancelled'
                        break
                    if deadline is not None and time.time() >= deadline:
                        logger.info(
                            f'[YT-Pipeline] Time limit {fetch_timeout}s reached at {fetched} comments'
                        )
                        reason = 'fetch_timeout'
                        break

                    params = {
                        'part': 'snippet',
                        'videoId': video_id,
                        'maxResults': min(100, max_comments - fetched),
                        'order': order,
                        'textFormat': 'plainText',
                    }
                    if page_token:
                        params['pageToken'] = page_token

                    resp = _get_with_retries(
                        session,
                        f'{YOUTUBE_API_BASE}/commentThreads',
                        params,
                        deadline,
                        job.stop_event,
                        on_request,
                    )
                    _handle_error_response(resp, video_id)
                    data = resp.json()

                    page_batch = [_parse_comment_item(item) for item in data.get('items', [])]
                    if page_batch:
                        fetched += len(page_batch)
                        job.status['fetched'] = fetched
                        if not job.put(page_batch):
                            reason = 'cancelled'
                            break

                    page_token = data.get('nextPageToken')
                    if not page_token:
                        break
                    if REQUEST_DELAY_S > 0:
                        time.sleep(REQUEST_DELAY_S)

            job.status['stop_reason'] = reason or _stop_reason(
                order, fetched, max_comments, metadata.get('comment_count', 0)
            )
        except YouTubeAPIError as e:
            job.status['stop_reason'] = 'error'
            job.put(e)
        except Exception as e:
            logger.exception('[YT-Pipeline] Unexpected fetch error')
            job.status['stop_reason'] = 'error'
            job.put(YouTubeAPIError(f'Comment fetch failed ({type(e).__name__}).'))
        finally:
            job.put(None)  # no-op if the consumer has stopped
            logger.info(
                f'[YT-Pipeline] Fetch thread done: {fetched} comments in '
                f'{time.time() - start:.1f}s ({job.status["stop_reason"]})'
            )

    job.thread = threading.Thread(target=_worker, daemon=True)
    job.thread.start()
    return job


def fetch_comments(
    video_id: str,
    api_key: str,
    max_comments: int = 500,
    order: str = 'relevance',
    fetch_timeout: int = 0,
) -> Tuple[List[Dict], Dict]:
    """Blocking convenience wrapper: fetch everything, return (comments, metadata)."""
    job = fetch_comments_pipelined(video_id, api_key, max_comments, order, fetch_timeout)
    comments = []
    while True:
        item = job.pages.get()
        if item is None:
            break
        if isinstance(item, Exception):
            raise item
        comments.extend(item)
    return comments, job.metadata


# =============================================================================
# UTILITIES
# =============================================================================
def comments_to_texts(comments: List[Dict]) -> List[str]:
    """Extract just the text from comment dicts."""
    return [c['text'] for c in comments if c.get('text', '').strip()]


# ── Mock fetcher for testing without API key ──────────────────────────────
MOCK_COMMENTS = [
    {"text": "This video is absolutely amazing! Best content on YouTube 🔥", "likes": 245},
    {"text": "vayo ni yaar ekdam ramro video thiyo, dherai helpful", "likes": 89},
    {"text": "kasto bakwas video ho, time waste bhayo mero", "likes": 12},
    {"text": "Great explanation, finally understood this topic properly", "likes": 156},
    {"text": "ekdam bekar content, subscribe nai garnuparena", "likes": 3},
    {"text": "Bro your videos are always so helpful, keep it up! 👍", "likes": 78},
    {"text": "okay video ho, not bad not great", "likes": 45},
    {"text": "ramro thiyo tara aru ramro garna sakincha ni", "likes": 34},
    {"text": "Worst video I've ever watched, completely misleading", "likes": 67},
    {"text": "Thank you so much for this! It really helped me 🙏", "likes": 203},
]

MOCK_METADATA = {
    "video_id": "demo_video",
    "title": "Demo Video — Mock Mode",
    "channel": "Test Channel",
    "view_count": 50000,
    "like_count": 2000,
    "comment_count": 850,
    "thumbnail": "",
    "published_at": "2024-01-01T00:00:00Z",
}


def fetch_comments_mock(n: int = 100) -> Tuple[List[Dict], Dict]:
    """Return mock comments for testing without API key."""
    comments = [dict(c) for c in (MOCK_COMMENTS * (n // len(MOCK_COMMENTS) + 1))[:n]]
    return comments, dict(MOCK_METADATA)


# ── Entry point ────────────────────────────────────────────────────────────
if __name__ == '__main__':
    test_urls = [
        'https://www.youtube.com/watch?v=dQw4w9WgXcQ',
        'https://youtu.be/dQw4w9WgXcQ',
        'dQw4w9WgXcQ',
    ]
    for url in test_urls:
        vid_id = extract_video_id(url)
        print(f'{url!r} → {vid_id!r}')
