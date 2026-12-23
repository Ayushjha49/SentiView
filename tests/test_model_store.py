"""Model files downloaded at startup (src/model_store.py, MODEL_BASE_URL). A local HTTP
server stands in for private storage; its URL carries a fake access token that must
never appear in a log line or an error."""

import json
import logging
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src import config
from src import model_store as MS
from src.onnx_model import find_serve_file

SECRET = 'sv=2026&sig=TOPSECRETtoken123'


def _make_folder(root: Path, name: str, serve='model.int8.onnx') -> Path:
    d = root / name
    d.mkdir(parents=True)
    (d / 'onnx_meta.json').write_text(
        json.dumps({'labels': ['negative', 'neutral', 'positive'], 'serve_file': serve})
    )
    (d / 'tokenizer.json').write_text('{"tok": 1}')
    (d / serve).write_bytes(b'\x00model-bytes' * 1000)
    (d / 'model.onnx').write_bytes(b'fp32 export, not needed to serve')
    (d / 'train.log').write_text('not needed')
    return d


def _manifest(folder: Path) -> dict:
    serve = find_serve_file(folder).name
    files = {}
    for name in ('onnx_meta.json', 'tokenizer.json', serve):
        p = folder / name
        files[name] = {'bytes': p.stat().st_size, 'sha256': MS.sha256_of(p)}
    return {'serve_file': serve, 'files': files}


@pytest.fixture
def storage(tmp_path):
    """Serves tmp_path/remote over HTTP and records each request's path and query."""
    remote = tmp_path / 'remote'
    remote.mkdir()
    seen = []

    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *a, **kw):
            super().__init__(*a, directory=str(remote), **kw)

        def do_GET(self):
            seen.append(self.path)
            return super().do_GET()

        def log_message(self, *a):
            pass

    httpd = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f'http://127.0.0.1:{httpd.server_address[1]}/models?{SECRET}'
    yield remote, base, seen
    httpd.shutdown()


@pytest.fixture(autouse=True)
def fast_retries(monkeypatch):
    monkeypatch.setattr(MS, 'BACKOFF_S', 0.01)


def test_file_url_keeps_the_token():
    assert MS.file_url('https://a.blob.example/c?sv=1&sig=x', 'muril_v4', 'model.onnx') == (
        'https://a.blob.example/c/muril_v4/model.onnx?sv=1&sig=x'
    )
    assert MS.file_url('https://a.example/c/', 'm', 'f') == 'https://a.example/c/m/f'


def test_downloads_only_the_files_needed_and_checks_them(storage, tmp_path, caplog):
    remote, base, seen = storage
    src = _make_folder(remote / 'models', 'muril_v4')
    manifest = {'muril_v4': _manifest(src)}
    local = tmp_path / 'local'
    caplog.set_level(logging.DEBUG)
    ready = MS.prepare_models('muril_v4,minilm', '', local, base, manifest)
    assert ready == ['muril_v4']
    assert sorted(p.name for p in (local / 'muril_v4').iterdir()) == [
        'model.int8.onnx',
        'onnx_meta.json',
        'tokenizer.json',
    ]
    for name in manifest['muril_v4']['files']:
        assert (local / 'muril_v4' / name).read_bytes() == (src / name).read_bytes()
    assert sorted(p.split('?')[0] for p in seen) == [
        '/models/muril_v4/model.int8.onnx',
        '/models/muril_v4/onnx_meta.json',
        '/models/muril_v4/tokenizer.json',
    ]
    assert all(p.endswith('?' + SECRET) for p in seen)  # the token is sent with each file
    assert 'sig=' not in caplog.text and '127.0.0.1' not in caplog.text
    # On disk now: a second start downloads nothing.
    seen.clear()
    assert MS.prepare_models('muril_v4', '', local, base, manifest) == ['muril_v4'] and not seen


def test_bad_hash_leaves_no_model_and_logs_no_secret(storage, tmp_path, caplog):
    remote, base, seen = storage
    src = _make_folder(remote / 'models', 'muril_v4')
    manifest = {'muril_v4': _manifest(src)}
    (src / 'model.int8.onnx').write_bytes(b'\x01tampered!!!' * 1000)  # same size, other bytes
    local = tmp_path / 'local'
    caplog.set_level(logging.DEBUG)
    assert MS.prepare_models('muril_v4', '', local, base, manifest) == []
    assert not (local / 'muril_v4' / 'model.int8.onnx').exists()
    assert not list((local / 'muril_v4').glob('*.part'))
    assert 'SHA-256 does not match' in caplog.text
    assert len([p for p in seen if 'model.int8' in p]) == MS.ATTEMPTS
    assert 'TOPSECRET' not in caplog.text and 'sig=' not in caplog.text


def test_missing_remote_file_is_not_retried(storage, tmp_path, caplog):
    remote, base, seen = storage
    src = _make_folder(tmp_path / 'elsewhere', 'muril_v4')
    manifest = {'muril_v4': _manifest(src)}  # listed, but not uploaded
    caplog.set_level(logging.INFO)
    assert MS.prepare_models('muril_v4', '', tmp_path / 'local', base, manifest) == []
    assert len(seen) == 1 and 'HTTP 404' in caplog.text and 'TOPSECRET' not in caplog.text


def test_unreachable_storage_logs_only_the_error_type(tmp_path, caplog):
    src = _make_folder(tmp_path / 'elsewhere', 'muril_v4')
    manifest = {'muril_v4': _manifest(src)}
    caplog.set_level(logging.DEBUG)
    base = f'http://127.0.0.1:9/models?{SECRET}'  # nothing listens on port 9
    assert MS.prepare_models('muril_v4', '', tmp_path / 'local', base, manifest) == []
    assert 'ConnectionError' in caplog.text and 'TOPSECRET' not in caplog.text and ':9/' not in caplog.text


def test_falls_back_to_the_next_choice_and_fetches_minilm(storage, tmp_path):
    remote, base, seen = storage
    manifest = {n: _manifest(_make_folder(remote / 'models', n)) for n in ('muril_v2', 'minilm')}
    ready = MS.prepare_models('muril_v4,muril_v2,minilm', 'minilm', tmp_path / 'local', base, manifest)
    assert ready == ['muril_v2', 'minilm']  # muril_v4 is not in the manifest; stop at muril_v2


def test_a_model_on_disk_is_never_downloaded(storage, tmp_path):
    remote, base, seen = storage
    local = tmp_path / 'local'
    _make_folder(local, 'muril_v4')
    manifest = {'muril_v4': _manifest(_make_folder(remote / 'models', 'muril_v4'))}
    assert MS.prepare_models('muril_v4', '', local, base, manifest) == ['muril_v4'] and not seen


def test_without_a_base_url_nothing_happens(tmp_path):
    assert MS.prepare_models('muril_v4', 'minilm', tmp_path, '', {'muril_v4': {}}) == []
    assert not list(tmp_path.iterdir())


def test_startup_downloads_then_loads_and_never_logs_the_url(storage, tmp_path, monkeypatch, caplog):
    """The real app startup with MODEL_BASE_URL set, a tiny ONNX model in storage."""
    pytest.importorskip('onnx')
    from test_onnx_backend import _write_tiny_model

    import app as A

    remote, base, seen = storage
    src = _write_tiny_model(remote / 'models' / 'tiny')
    manifest = {'tiny': _manifest(src)}
    monkeypatch.setattr(MS, 'load_manifest', lambda: manifest)
    monkeypatch.setattr(config, 'MODEL_BASE_URL', base)
    monkeypatch.setattr(config, 'STAGE4_MODELS_DIR', tmp_path / 'models')
    monkeypatch.setattr(config, 'ONNX_MODEL', 'tiny')
    monkeypatch.setattr(config, 'MINILM_MODEL', '')
    import predictor as P

    monkeypatch.setattr(P, '_predictor_instance', None)  # a fresh predictor, loaded at startup
    caplog.set_level(logging.DEBUG)
    with TestClient(A.app) as client:
        health = client.get('/api/health').json()
    assert health['status'] == 'ok' and health['default_model'] == 'transformer:tiny'
    assert (tmp_path / 'models' / 'tiny' / 'model.int8.onnx').exists()
    assert 'TOPSECRET' not in caplog.text and 'sig=' not in caplog.text
    assert 'Startup took' in caplog.text
    assert A.scrub_secrets(f'GET {base}/tiny/x') == 'GET <model-url>/tiny/x'
    assert 'TOPSECRET' not in A.scrub_secrets(f'http://h/x/tiny/model.onnx?{SECRET}')


# ── The committed manifest ──────────────────────────────────────────────────
def test_manifest_lists_the_three_serving_files():
    manifest = MS.load_manifest()
    assert set(manifest) == {'muril_v4', 'minilm'}
    for entry in manifest.values():
        assert set(entry['files']) == {'onnx_meta.json', 'tokenizer.json', entry['serve_file']}
        for spec in entry['files'].values():
            assert spec['bytes'] > 0 and len(spec['sha256']) == 64


def test_manifest_covers_the_default_models():
    manifest = MS.load_manifest()
    assert config.ONNX_MODEL.split(',')[0] in manifest and config.MINILM_MODEL in manifest


_LOCAL = [
    d
    for d in ('muril_v4', 'minilm')
    if (config.ROOT_DIR / 'models' / 'stage4' / d / 'onnx_meta.json').exists()
]


@pytest.mark.slow
@pytest.mark.skipif(not _LOCAL, reason='no local model folders')
@pytest.mark.parametrize('folder', _LOCAL)
def test_manifest_matches_the_local_model_files(folder):
    d = config.ROOT_DIR / 'models' / 'stage4' / folder
    entry = MS.load_manifest()[folder]
    assert entry['serve_file'] == json.loads((d / 'onnx_meta.json').read_text())['serve_file']
    for name, spec in entry['files'].items():
        assert MS._matches(
            d / name, spec
        ), f'{folder}/{name} changed: run scripts/deploy/write_model_manifest.py'
