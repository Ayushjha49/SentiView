"""Stage 1b acceptance (d): quota-exceeded mid-fetch → clear 503; no fetch thread left blocked."""

import threading
import time

from fastapi.testclient import TestClient
from test_fetcher import Resp
from test_predictor import _stub_predictor

import app as A
from src import youtube_fetcher as YF


class QuotaAfterFirstPage:
    """Page 1 succeeds, then the API reports quotaExceeded."""

    def __init__(self):
        self.calls, self.headers = 0, {}

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def get(self, url, params=None, timeout=None):
        self.calls += 1
        if self.calls == 1:
            items = [
                {
                    'snippet': {
                        'topLevelComment': {'snippet': {'textDisplay': f'great video {i}'}},
                        'totalReplyCount': 0,
                    }
                }
                for i in range(100)
            ]
            return Resp(200, {'items': items, 'nextPageToken': '1'})
        return Resp(
            403, {'error': {'message': 'quota text from Google', 'errors': [{'reason': 'quotaExceeded'}]}}
        )


def _fetch_threads():
    return [t for t in threading.enumerate() if t.name.startswith('Thread-') and t.daemon]


def test_quota_exceeded_mid_fetch(monkeypatch):
    pred, _ = _stub_predictor(monkeypatch)
    monkeypatch.setattr(A, 'get_predictor', lambda: pred)
    monkeypatch.setattr(A, 'YOUTUBE_API_KEY', 'FAKEKEY123')
    monkeypatch.setattr(A, 'DEMO_MODE', False)
    monkeypatch.setattr(
        YF, 'get_video_metadata', lambda vid, key: {'video_id': vid, 'title': 't', 'comment_count': 5000}
    )
    monkeypatch.setattr(YF.requests, 'Session', QuotaAfterFirstPage)

    before = len(_fetch_threads())
    r = TestClient(A.app, raise_server_exceptions=False).post(
        '/api/analyze', json={'url': 'https://youtu.be/dQw4w9WgXcQ', 'max_comments': 1000, 'model': 'muril'}
    )
    assert r.status_code == 503
    assert 'quota' in r.json()['error'].lower()
    assert 'Google' not in r.text and 'FAKEKEY123' not in r.text

    deadline = time.time() + 3
    while len(_fetch_threads()) > before and time.time() < deadline:
        time.sleep(0.05)
    assert len(_fetch_threads()) <= before, 'fetch thread still alive'


def test_model_error_mid_stream_releases_fetcher(monkeypatch):
    from test_fetcher import FakeSession

    pred, _ = _stub_predictor(monkeypatch)

    def boom(*a, **k):
        raise RuntimeError('model exploded at /secret/path')

    monkeypatch.setattr(pred, 'predict', boom)
    monkeypatch.setattr(A, 'get_predictor', lambda: pred)
    monkeypatch.setattr(A, 'YOUTUBE_API_KEY', 'FAKEKEY123')
    monkeypatch.setattr(A, 'DEMO_MODE', False)
    monkeypatch.setattr(
        YF, 'get_video_metadata', lambda vid, key: {'video_id': vid, 'title': 't', 'comment_count': 10**6}
    )
    monkeypatch.setattr(YF.requests, 'Session', lambda: FakeSession(n_pages=200))

    before = len(_fetch_threads())
    r = TestClient(A.app, raise_server_exceptions=False).post(
        '/api/analyze', json={'url': 'https://youtu.be/dQw4w9WgXcQ', 'max_comments': 5000, 'model': 'muril'}
    )
    assert r.status_code == 503 and 'secret' not in r.text
    deadline = time.time() + 3
    while len(_fetch_threads()) > before and time.time() < deadline:
        time.sleep(0.05)
    assert len(_fetch_threads()) <= before, 'fetch thread still blocked on a full queue'
