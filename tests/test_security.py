"""API key never reaches clients (audit SC-01/SC-02) and endpoint error mapping."""

import logging

import pytest
import requests
from fastapi.testclient import TestClient

import app as A
from src import youtube_fetcher as YF

FAKE_KEY = 'AIzaFAKEKEY-for-tests-1234567890abcdefg'


class FakeResp:
    def __init__(self, status, payload=None):
        self.status_code, self._payload = status, payload or {}
        self.ok = 200 <= status < 300

    def json(self):
        return self._payload


def test_metadata_request_sends_key_in_header_not_url(monkeypatch):
    captured = {}

    def fake_get(url, params=None, headers=None, timeout=None):
        captured.update(url=url, params=params, headers=headers)
        return FakeResp(400)

    monkeypatch.setattr(YF.requests, 'get', fake_get)
    with pytest.raises(YF.YouTubeAPIError) as ei:
        YF.get_video_metadata('dQw4w9WgXcQ', FAKE_KEY)
    assert 'key' not in captured['params']
    assert captured['headers'] == {'X-Goog-Api-Key': FAKE_KEY}
    assert FAKE_KEY not in str(ei.value) and 'key=' not in str(ei.value)


def test_network_error_message_has_no_url(monkeypatch):
    def boom(*a, **k):
        raise requests.exceptions.ConnectionError(f'https://x/videos?id=1&key={FAKE_KEY}')

    monkeypatch.setattr(YF.requests, 'get', boom)
    with pytest.raises(YF.YouTubeAPIError) as ei:
        YF.get_video_metadata('dQw4w9WgXcQ', FAKE_KEY)
    assert FAKE_KEY not in str(ei.value)


def test_scrub_secrets(monkeypatch):
    monkeypatch.setattr(A, 'YOUTUBE_API_KEY', FAKE_KEY)
    s = A.scrub_secrets(f'400 Client Error for url: https://x/v3/videos?id=1&key={FAKE_KEY}&a=b {FAKE_KEY}')
    assert FAKE_KEY not in s and 'key=<redacted>' in s


def test_log_filter_scrubs_message_and_traceback(monkeypatch):
    monkeypatch.setattr(A, 'YOUTUBE_API_KEY', FAKE_KEY)
    try:
        raise RuntimeError(f'url ...&key={FAKE_KEY}')
    except RuntimeError:
        import sys

        rec = logging.LogRecord('t', logging.ERROR, __file__, 1, 'failed %s', (FAKE_KEY,), sys.exc_info())
    A.SecretScrubFilter().filter(rec)
    out = logging.Formatter().format(rec)
    assert FAKE_KEY not in out


class FakeJob:
    def __init__(self):
        import queue

        self.pages, self.metadata, self.status = (
            queue.Queue(),
            {},
            {'stop_reason': 'all_fetched', 'fetched': 0},
        )

    def stop(self):
        pass


class StubPredictor:
    def __init__(self, exc=None):
        self.exc = exc

    def model_for(self, mode=None):
        return None  # the model 'loads'; the failure comes from the analysis below

    def analyze_video_pipelined(self, *a, **k):
        raise self.exc


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(A, 'YOUTUBE_API_KEY', FAKE_KEY)
    monkeypatch.setattr(A, 'DEMO_MODE', False)
    return TestClient(A.app, raise_server_exceptions=False)  # no `with`: models not loaded


def _post(client):
    return client.post(
        '/api/analyze', json={'url': 'https://youtu.be/dQw4w9WgXcQ', 'max_comments': 50, 'model': 'muril'}
    )


def test_unexpected_error_returns_generic_500(client, monkeypatch):
    monkeypatch.setattr(A, 'get_predictor', lambda: StubPredictor(KeyError(f'&key={FAKE_KEY}')))
    monkeypatch.setattr(YF, 'fetch_comments_pipelined', lambda **k: FakeJob())
    r = _post(client)
    assert r.status_code == 500
    assert FAKE_KEY not in r.text and 'key=' not in r.text
    assert 'request_id=' in r.json()['detail']


def test_model_error_returns_503_without_details(client, monkeypatch):
    monkeypatch.setattr(A, 'get_predictor', lambda: StubPredictor(RuntimeError('/secret/path.pkl missing')))
    monkeypatch.setattr(YF, 'fetch_comments_pipelined', lambda **k: FakeJob())
    r = _post(client)
    assert r.status_code == 503 and 'secret' not in r.text


def test_youtube_error_status_passthrough(client, monkeypatch):
    def fail(**k):
        raise YF.YouTubeAPIError('YouTube API returned HTTP 400.')

    monkeypatch.setattr(A, 'get_predictor', lambda: StubPredictor())
    monkeypatch.setattr(YF, 'fetch_comments_pipelined', fail)
    r = _post(client)
    assert r.status_code == 502 and r.json()['error'] == 'YouTube API returned HTTP 400.'


def test_missing_key_is_503_not_silent_mock(client, monkeypatch):
    monkeypatch.setattr(A, 'YOUTUBE_API_KEY', '')
    monkeypatch.setattr(A, 'get_predictor', lambda: StubPredictor())
    r = _post(client)
    assert r.status_code == 503 and 'YOUTUBE_API_KEY' in r.json()['error']


def test_invalid_url_does_not_echo_input(client, monkeypatch):
    monkeypatch.setattr(A, 'get_predictor', lambda: StubPredictor())
    r = client.post('/api/analyze', json={'url': 'not a url <script>', 'model': 'muril'})
    assert r.status_code == 400 and '<script>' not in r.text


def test_analyze_endpoint_is_sync():
    import inspect

    assert not inspect.iscoroutinefunction(A.analyze_video)


def test_log_filter_keeps_args_shape_for_uvicorn_access_log(monkeypatch):
    monkeypatch.setattr(A, 'YOUTUBE_API_KEY', FAKE_KEY)
    rec = logging.LogRecord(
        'uvicorn.access',
        logging.INFO,
        __file__,
        1,
        '%s - "%s %s HTTP/%s" %d',
        ('127.0.0.1:1', 'GET', f'/api/health?key={FAKE_KEY}', '1.1', 200),
        None,
    )
    A.SecretScrubFilter().filter(rec)
    assert isinstance(rec.args, tuple) and len(rec.args) == 5
    assert FAKE_KEY not in rec.getMessage()
