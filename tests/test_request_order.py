"""The UI's "Top comments" / "Latest comments" choice reaches the fetcher (Stage 7.2)."""

import pytest
from fastapi.testclient import TestClient
from test_predictor import _stub_predictor

import app as A
from src import youtube_fetcher as YF


def _capture_order(monkeypatch):
    pred, _ = _stub_predictor(monkeypatch)
    seen = {}

    def fake_fetch(**kwargs):
        seen['order'] = kwargs['order']
        raise YF.YouTubeAPIError('stop here', status_code=502)

    monkeypatch.setattr(A, 'get_predictor', lambda: pred)
    monkeypatch.setattr(A, 'YOUTUBE_API_KEY', 'FAKEKEY123')
    monkeypatch.setattr(A, 'DEMO_MODE', False)
    monkeypatch.setattr(YF, 'fetch_comments_pipelined', fake_fetch)
    return seen


@pytest.mark.parametrize('order', ['relevance', 'time'])
def test_order_is_passed_to_fetcher(monkeypatch, order):
    seen = _capture_order(monkeypatch)
    TestClient(A.app, raise_server_exceptions=False).post(
        '/api/analyze', json={'url': 'https://youtu.be/dQw4w9WgXcQ', 'model': 'muril', 'order': order}
    )
    assert seen['order'] == order


def test_missing_order_uses_server_default(monkeypatch):
    from src.config import COMMENT_ORDER

    seen = _capture_order(monkeypatch)
    TestClient(A.app, raise_server_exceptions=False).post(
        '/api/analyze', json={'url': 'https://youtu.be/dQw4w9WgXcQ', 'model': 'muril'}
    )
    assert seen['order'] == COMMENT_ORDER


def test_unknown_order_is_rejected():
    r = TestClient(A.app, raise_server_exceptions=False).post(
        '/api/analyze', json={'url': 'https://youtu.be/dQw4w9WgXcQ', 'model': 'muril', 'order': 'random'}
    )
    assert r.status_code == 422
