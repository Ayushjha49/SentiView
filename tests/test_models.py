"""Transformer-only serving: the MuRIL / MiniLM choice (request field "model").

Two tiny ONNX models are written on the fly under a temporary models/stage4/:
'muril_v4' and 'minilm'. The MiniLM copy has its label columns swapped in
onnx_meta.json, so it calls 'good' NEGATIVE where MuRIL calls it positive: the
labels alone show which model really ran.
"""

import json
import threading
import time

import pytest

pytest.importorskip('onnx')
pytest.importorskip('onnxruntime')
pytest.importorskip('tokenizers')

from fastapi.testclient import TestClient  # noqa: E402
from test_onnx_backend import _write_tiny_model  # noqa: E402

import app as A  # noqa: E402
import predictor as P  # noqa: E402
from jobs import JobStore  # noqa: E402
from src import config  # noqa: E402
from src import youtube_fetcher as YF  # noqa: E402
from src.onnx_model import OnnxSentimentModel  # noqa: E402

URL = 'https://youtu.be/dQw4w9WgXcQ'
GOOD = [{'text': 'good good'}, {'text': 'good'}]


@pytest.fixture
def models_dir(tmp_path, monkeypatch):
    root = tmp_path / 'stage4'
    _write_tiny_model(root / 'muril_v4')
    minilm = _write_tiny_model(root / 'minilm')
    meta = json.loads((minilm / 'onnx_meta.json').read_text())
    meta['labels'] = ['negative', 'positive', 'neutral']  # swap: 'good' now reads as negative
    (minilm / 'onnx_meta.json').write_text(json.dumps(meta))
    monkeypatch.setattr(config, 'STAGE4_MODELS_DIR', root)
    monkeypatch.setattr(config, 'ONNX_MODEL', 'muril_v4,muril_v2,minilm')
    monkeypatch.setattr(config, 'MINILM_MODEL', 'minilm')
    return root


@pytest.fixture
def ran(monkeypatch):
    """Names of the model folders whose proba() actually ran."""
    names = []
    original = OnnxSentimentModel.proba

    def spy(self, texts):
        names.append(self.name)
        return original(self, texts)

    monkeypatch.setattr(OnnxSentimentModel, 'proba', spy)
    return names


@pytest.fixture
def pred(models_dir):
    p = P.SentimentPredictor()
    p.load_main()
    return p


@pytest.fixture
def client(pred, monkeypatch):
    monkeypatch.setattr(A, 'get_predictor', lambda: pred)
    monkeypatch.setattr(A, 'DEMO_MODE', True)
    monkeypatch.setattr(A, 'JOBS', JobStore(max_running=2))
    monkeypatch.setattr(YF, 'fetch_comments_mock', lambda n=100: (list(GOOD), {'title': 'demo'}))
    return TestClient(A.app, raise_server_exceptions=False)


# ── Which model runs ────────────────────────────────────────────────────────
def test_minilm_request_really_runs_minilm(pred, ran):
    r = pred.analyze_video(GOOD, {}, mode='minilm')
    assert r.model_used == 'transformer:minilm'
    assert set(ran) == {'minilm'}  # MuRIL never ran
    assert [cp.sentiment for cp in r.comment_predictions] == ['negative', 'negative']  # MiniLM's labels


@pytest.mark.parametrize('mode', ['muril', 'auto', None])
def test_muril_and_auto_run_muril(pred, ran, mode):
    r = pred.analyze_video(GOOD, {}, mode=mode)
    assert r.model_used == 'transformer:muril_v4'
    assert set(ran) == {'muril_v4'}
    assert [cp.sentiment for cp in r.comment_predictions] == ['positive', 'positive']
    assert pred._minilm is None  # MiniLM not loaded by a MuRIL request


@pytest.mark.parametrize(
    'mode, used, label, sentiment',
    [
        ('muril', 'transformer:muril_v4', 'MuRIL v4', 'positive'),
        ('auto', 'transformer:muril_v4', 'MuRIL v4', 'positive'),
        ('minilm', 'transformer:minilm', 'MiniLM', 'negative'),
    ],
)
def test_api_reports_the_model_that_ran(client, ran, mode, used, label, sentiment):
    r = client.post('/api/analyze', json={'url': URL, 'model': mode, 'max_comments': 10})
    assert r.status_code == 200, r.text
    body = r.json()
    assert (body['model_used'], body['model_label'], body['overall_sentiment']) == (used, label, sentiment)
    assert set(ran) == {used.split(':')[1]}


def test_minilm_loads_on_first_request_then_stays(pred, client):
    assert pred._minilm is None  # not loaded at startup
    for _ in range(3):
        assert client.post('/api/analyze', json={'url': URL, 'model': 'minilm'}).status_code == 200
    assert pred.minilm_loads == 1
    assert pred.loaded_models() == ['transformer:muril_v4', 'transformer:minilm']


# ── Health ──────────────────────────────────────────────────────────────────
def test_health_lists_models_without_loading_minilm(pred, client):
    body = client.get('/api/health').json()
    assert body['status'] == 'ok'
    models = {m['id']: m for m in body['models']}
    assert models['muril'] == {
        'id': 'muril',
        'label': 'MuRIL v4',
        'folder': 'muril_v4',
        'loaded': True,
        'available': True,
        'note': None,
    }
    assert models['minilm']['available'] is True and models['minilm']['loaded'] is False
    assert pred._minilm is None and pred.minilm_loads == 0  # health did not load it
    assert 'ml_model_version' not in body


def test_degraded_when_no_transformer_loads(tmp_path, monkeypatch):
    monkeypatch.setattr(config, 'STAGE4_MODELS_DIR', tmp_path / 'empty')
    monkeypatch.setattr(config, 'ONNX_MODEL', 'muril_v4,muril_v2,minilm')
    monkeypatch.setattr(P, '_predictor_instance', None)
    monkeypatch.setattr(A, 'get_predictor', P.get_predictor)  # the real singleton, no models on disk
    monkeypatch.setattr(A, 'DEMO_MODE', True)
    client = TestClient(A.app, raise_server_exceptions=False)
    body = client.get('/api/health').json()
    assert body['status'] == 'degraded' and body['models_loaded'] == []
    assert body['default_model'] is None and body['transformer_error']
    assert not any(m['available'] for m in body['models'])
    for mode in ('auto', 'muril', 'minilm'):
        r = client.post('/api/analyze', json={'url': URL, 'model': mode})
        assert r.status_code == 503, mode
        assert 'not available' in r.json()['error'] or 'could be loaded' in r.json()['error']
        assert str(tmp_path) not in r.text  # no paths in the answer
    assert client.post('/api/jobs', json={'url': URL}).status_code == 503


# ── MiniLM missing or broken: a clear 503, never another model ──────────────
def test_missing_minilm_gives_503(pred, client, models_dir, ran, monkeypatch):
    monkeypatch.setattr(config, 'MINILM_MODEL', 'minilm_not_here')
    health = {m['id']: m for m in client.get('/api/health').json()['models']}
    assert health['minilm']['available'] is False and health['minilm']['note']
    assert health['muril']['available'] is True

    r = client.post('/api/analyze', json={'url': URL, 'model': 'minilm'})
    assert r.status_code == 503
    assert 'MiniLM' in r.json()['error'] and str(models_dir) not in r.text
    assert ran == []  # MuRIL was not run in its place
    assert client.post('/api/jobs', json={'url': URL, 'model': 'minilm'}).status_code == 503  # fails fast
    assert client.post('/api/analyze', json={'url': URL, 'model': 'muril'}).status_code == 200


def test_broken_minilm_is_503_and_not_retried(pred, client, models_dir, monkeypatch):
    (models_dir / 'minilm' / 'model.int8.onnx').write_bytes(b'not an onnx graph')
    opened = []
    original = pred._open
    monkeypatch.setattr(pred, '_open', lambda name: opened.append(name) or original(name))

    assert {m['id']: m for m in client.get('/api/health').json()['models']}['minilm']['available'] is True
    for _ in range(2):
        r = client.post('/api/analyze', json={'url': URL, 'model': 'minilm'})
        assert r.status_code == 503 and 'MiniLM' in r.json()['error']
    assert opened == ['minilm']  # one failed load, remembered
    assert {m['id']: m for m in client.get('/api/health').json()['models']}['minilm']['available'] is False


# ── Request validation ──────────────────────────────────────────────────────
@pytest.mark.parametrize('old', ['transformer', 'ensemble', 'ml', 'dl'])
def test_retired_model_values_are_rejected(client, old):
    for route in ('/api/analyze', '/api/jobs'):
        r = client.post(route, json={'url': URL, 'model': old})
        assert r.status_code == 422
        assert 'no longer available' in r.text and 'muril' in r.text


def test_unknown_model_value_is_rejected(client):
    r = client.post('/api/analyze', json={'url': URL, 'model': 'bert'})
    assert r.status_code == 422 and 'auto, muril, minilm' in r.text


def test_predictor_rejects_unknown_mode(pred):
    with pytest.raises(ValueError):
        pred.predict(['good'], mode='ensemble')


# ── Concurrency ─────────────────────────────────────────────────────────────
def test_simultaneous_first_requests_load_minilm_once(pred, monkeypatch):
    opened = []
    original = pred._open

    def slow_open(name):
        opened.append(name)
        time.sleep(0.3)  # long enough for every thread to arrive while loading
        return original(name)

    monkeypatch.setattr(pred, '_open', slow_open)
    n = 6
    barrier, got, errors = threading.Barrier(n), [], []

    def request():
        barrier.wait()
        try:
            got.append(pred.analyze_video(GOOD, {}, mode='minilm'))
        except Exception as e:  # pragma: no cover - reported below
            errors.append(e)

    threads = [threading.Thread(target=request) for _ in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    assert not errors
    assert opened == ['minilm'] and pred.minilm_loads == 1
    assert {r.model_used for r in got} == {'transformer:minilm'} and len(got) == n


# ── MiniLM as the last resort for the main model ────────────────────────────
def test_muril_refused_when_only_minilm_loaded(models_dir, monkeypatch):
    monkeypatch.setattr(config, 'ONNX_MODEL', 'muril_v9_missing,minilm')
    p = P.SentimentPredictor()
    assert p.load_main().name == 'minilm'
    with pytest.raises(P.ModelUnavailableError, match='MuRIL'):
        p.predict(['good'], mode='muril')  # never silently MiniLM for an explicit MuRIL request
    _, used = p.predict(['good'], mode='auto')
    assert used == 'transformer:minilm'  # 'auto' runs it, and says so
    assert p.load_minilm() is p._main and p.minilm_loads == 0  # no second copy
    info = {m['id']: m for m in p.models_info()}
    assert info['muril']['available'] is False and info['minilm']['loaded'] is True
