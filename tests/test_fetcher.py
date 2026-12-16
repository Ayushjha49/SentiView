"""Fetcher robustness (audit BE-04, BE-05, BE-12, BE-15)."""

import time

import pytest

from src import youtube_fetcher as YF

VID = 'dQw4w9WgXcQ'


@pytest.mark.parametrize(
    'url',
    [
        VID,
        f'https://www.youtube.com/watch?v={VID}',
        f'https://www.youtube.com/watch?v={VID}&t=42s&list=PL123',
        f'youtube.com/watch?v={VID}',
        f'https://m.youtube.com/watch?v={VID}',
        f'https://music.youtube.com/watch?v={VID}',
        f'https://youtu.be/{VID}?si=abc',
        f'https://www.youtube.com/shorts/{VID}',
        f'https://www.youtube.com/live/{VID}?feature=share',
        f'https://www.youtube.com/embed/{VID}',
        f'https://www.youtube-nocookie.com/embed/{VID}',
        f'https://www.youtube.com/v/{VID}',
    ],
)
def test_extract_video_id_accepts(url):
    assert YF.extract_video_id(url) == VID


@pytest.mark.parametrize(
    'url',
    [
        '',
        'hello',
        'https://www.youtube.com/watch?v=short',
        f'https://notyoutube.com/watch?v={VID}',
        f'https://youtube.evil.com/watch?v={VID}',
        'https://www.youtube.com/channel/UC1234567890',
        f'https://vimeo.com/{VID}',
    ],
)
def test_extract_video_id_rejects(url):
    assert YF.extract_video_id(url) is None


class Resp:
    def __init__(self, status, payload=None):
        self.status_code, self._p = status, payload if payload is not None else {}
        self.ok = 200 <= status < 300

    def json(self):
        return self._p


def _err(status, reason, where='errors'):
    return Resp(
        status, {'error': {'message': 'Some Google text with key=SECRET', where: [{'reason': reason}]}}
    )


@pytest.mark.parametrize(
    'resp, status, fragment',
    [
        (_err(403, 'commentsDisabled'), 403, 'disabled'),
        (_err(403, 'quotaExceeded'), 503, 'quota'),
        (_err(400, 'API_KEY_INVALID', 'details'), 503, 'key was rejected'),
        (_err(404, 'videoNotFound'), 404, 'not found'),
        (_err(403, 'forbidden'), 403, 'refused'),
        (Resp(500, {}), 502, 'HTTP 500'),
    ],
)
def test_error_reason_mapping(resp, status, fragment):
    with pytest.raises(YF.YouTubeAPIError) as ei:
        YF._handle_error_response(resp, VID)
    assert ei.value.status_code == status
    assert fragment in str(ei.value)
    assert 'SECRET' not in str(ei.value) and 'Google' not in str(ei.value)


class FakeSession:
    """Serves pages of `per_page` comments; optionally fails the first N calls."""

    def __init__(self, n_pages, per_page=100, fail_first=0, exc=None):
        self.n_pages, self.per_page, self.fail_first, self.exc = n_pages, per_page, fail_first, exc
        self.calls, self.headers = 0, {}

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def get(self, url, params=None, timeout=None):
        self.calls += 1
        if self.calls <= self.fail_first:
            if self.exc:
                raise self.exc
            return Resp(503, {})
        page = int(params.get('pageToken', 0))
        items = [
            {
                'snippet': {
                    'topLevelComment': {'snippet': {'textDisplay': f'c{page}-{i}'}},
                    'totalReplyCount': 0,
                }
            }
            for i in range(self.per_page)
        ]
        body = {'items': items}
        if page + 1 < self.n_pages:
            body['nextPageToken'] = str(page + 1)
        return Resp(200, body)


@pytest.fixture
def patch_api(monkeypatch):
    monkeypatch.setattr(YF, 'BACKOFF_BASE_S', 0.01)
    monkeypatch.setattr(
        YF, 'get_video_metadata', lambda vid, key: {'video_id': vid, 'title': 't', 'comment_count': 2_000_000}
    )

    def install(session):
        monkeypatch.setattr(YF.requests, 'Session', lambda: session)
        return session

    return install


def _drain(job):
    out = []
    while True:
        item = job.pages.get(timeout=5)
        if item is None:
            return out
        if isinstance(item, Exception):
            raise item
        out.extend(item)


def test_relevance_exhausted_is_reported(patch_api):
    patch_api(FakeSession(n_pages=12))
    job = YF.fetch_comments_pipelined(VID, 'k', max_comments=3000, order='relevance')
    assert len(_drain(job)) == 1200
    assert job.status['stop_reason'] == 'relevance_exhausted'
    assert 'most relevant' in YF.stop_message(job.status, job.metadata, 120)


def test_max_reached_is_not_partial(patch_api):
    patch_api(FakeSession(n_pages=12))
    job = YF.fetch_comments_pipelined(VID, 'k', max_comments=500, order='relevance')
    assert len(_drain(job)) == 500
    assert job.status['stop_reason'] == 'max_reached'
    assert 'max_reached' not in YF.PARTIAL_REASONS


def test_transient_errors_are_retried(patch_api):
    s = patch_api(FakeSession(n_pages=1, fail_first=2))
    job = YF.fetch_comments_pipelined(VID, 'k', max_comments=100)
    assert len(_drain(job)) == 100 and s.calls == 3


def test_retries_are_capped(patch_api):
    s = patch_api(FakeSession(n_pages=1, fail_first=99, exc=YF.requests.exceptions.ConnectionError('x')))
    job = YF.fetch_comments_pipelined(VID, 'k', max_comments=100)
    with pytest.raises(YF.YouTubeAPIError):
        _drain(job)
    assert s.calls == YF.MAX_RETRIES + 1


def test_consumer_stop_releases_producer_thread(patch_api):
    patch_api(FakeSession(n_pages=50))
    job = YF.fetch_comments_pipelined(VID, 'k', max_comments=5000, queue_maxsize=1)
    job.pages.get(timeout=5)  # read one page, then walk away
    time.sleep(0.2)  # producer is now blocked on the full queue
    job.stop()
    job.thread.join(timeout=3)
    assert not job.thread.is_alive()
    assert job.status['stop_reason'] == 'cancelled'
