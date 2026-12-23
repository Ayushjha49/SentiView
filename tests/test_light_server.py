"""The server runs without TensorFlow, Keras, XGBoost, scikit-learn or SciPy, from exactly
the files the Docker image gets (/.dockerignore), and the image holds no secrets, data
or model files. No Docker needed: the image's file set is rebuilt here from the
.dockerignore rules, copied to a temporary folder, and the server is started from that
copy in a fresh Python process in which importing any of those libraries fails."""

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
HEAVY = (
    'tensorflow',
    'keras',
    'xgboost',
    'sklearn',
    'scipy',
    'torch',
    'transformers',
    'pandas',
    'matplotlib',
)
SKIP_DIRS = {'.git', 'venv', '.venv', 'node_modules', '.next', 'data', 'models', 'notebooks', 'logs'}


# ── .dockerignore, as Docker reads it ───────────────────────────────────────
def _to_regex(pattern: str) -> re.Pattern:
    """Docker pattern -> regex: '**' spans folders, '*' and '?' stay inside one name."""
    rx = re.escape(pattern).replace(r'\*\*/', '(?:.*/)?').replace(r'\*\*', '.*')
    rx = rx.replace(r'\*', '[^/]*').replace(r'\?', '[^/]')
    return re.compile(f'^{rx}$')


def _rules():
    rules = []
    for line in (ROOT / '.dockerignore').read_text().splitlines():
        line = line.strip()
        if line and not line.startswith('#'):
            neg = line.startswith('!')
            rules.append((neg, _to_regex(line[1:] if neg else line)))
    return rules


def in_image(path: str, rules=None) -> bool:
    """Docker's rule: a pattern applies if it matches the path or one of its parent folders;
    the last pattern that applies decides, '!' meaning keep."""
    parts = path.split('/')
    candidates = ['/'.join(parts[:i]) for i in range(1, len(parts) + 1)]
    keep = True
    for neg, regex in rules or _rules():
        if any(regex.match(c) for c in candidates):
            keep = neg
    return keep


def image_files():
    rules = _rules()
    out = []
    for dirpath, dirnames, filenames in os.walk(ROOT):
        rel_dir = Path(dirpath).relative_to(ROOT)
        dirnames[:] = [d for d in dirnames if not (rel_dir == Path('.') and d in SKIP_DIRS)]
        for f in filenames:
            rel = (rel_dir / f).as_posix()
            if in_image(rel, rules):
                out.append(rel)
    return sorted(out)


def test_image_holds_only_serving_files():
    files = image_files()
    assert 'requirements/serve.txt' in files and 'backend/model_manifest.json' in files
    assert {'backend/app.py', 'backend/src/onnx_model.py', 'backend/src/model_store.py'} <= set(files)
    for f in files:
        assert f == 'requirements/serve.txt' or f.startswith('backend/'), f
        assert not f.endswith(('.pkl', '.keras', '.onnx', '.csv', '.jsonl', '.pyc')), f
        assert '.env' not in Path(f).name, f
    assert 'backend/legacy_predictor.py' not in files


@pytest.mark.parametrize(
    'path',
    [
        '.env',
        'backend/.env',
        'backend/.env.example',
        'frontend/.env.local',
        'backend/saved_ml_models/ml_lr.pkl',
        'backend/saved_dl_models/dl_bilstm_final.keras',
        'models/stage4/muril_v4/model.w8_a8_e8.onnx',
        'data/gold/gold_v1.jsonl',
        'data/train/x.csv',
        'backend/__pycache__/app.cpython-311.pyc',
        'backend/src/__pycache__/config.cpython-311.pyc',
        'notebooks/a.ipynb',
        'frontend/pages/index.js',
        'requirements/train.txt',
        'backend/training/train_ml.py',
        'tests/test_jobs.py',
    ],
)
def test_never_in_the_image(path):
    assert not in_image(path)


# ── Dockerfile ──────────────────────────────────────────────────────────────
def test_dockerfile():
    text = (ROOT / 'backend' / 'Dockerfile').read_text()
    lines = [ln.strip() for ln in text.splitlines() if ln.strip() and not ln.strip().startswith('#')]
    assert lines[0].startswith('FROM python:3.11-slim')
    users = [ln for ln in lines if ln.startswith('USER ')]
    assert users and users[-1] != 'USER root'
    assert lines.index(users[-1]) < lines.index(next(ln for ln in lines if ln.startswith('CMD')))
    assert 'pip install -r /tmp/serve.txt' in text
    copies = [ln for ln in lines if ln.startswith('COPY')]
    assert copies == ['COPY requirements/serve.txt /tmp/serve.txt', 'COPY backend/ /app/backend/']
    cmd = next(ln for ln in lines if ln.startswith('CMD'))
    assert '--workers 1' in cmd and '${PORT:-8000}' in cmd and 'exec uvicorn app:app' in cmd
    assert 'PORT=8000' in text
    assert not re.search(r'(?im)^\s*(ENV|ARG)\s+.*(KEY|SECRET|TOKEN|MODEL_BASE_URL)', text)


def test_serve_requirements_are_light():
    serve = (ROOT / 'requirements' / 'serve.txt').read_text().lower()
    names = {
        re.split(r'[=<>\[ ]', ln.strip())[0] for ln in serve.splitlines() if ln.strip() and ln[0] not in '#-'
    }
    assert names == {
        'numpy',
        'fastapi',
        'uvicorn',
        'pydantic',
        'python-dotenv',
        'requests',
        'onnxruntime',
        'tokenizers',
    }
    assert '-r ' not in serve
    baseline = (ROOT / 'requirements' / 'baseline.txt').read_text()
    for pkg in ('tensorflow', 'keras', 'xgboost', 'scikit-learn', 'scipy'):
        assert re.search(rf'(?m)^{pkg}==', baseline), pkg
    assert '-r baseline.txt' in (ROOT / 'requirements' / 'train.txt').read_text()


# ── The server, from the image's files, with the heavy libraries blocked ─────
RUN_SERVER = r'''
import importlib.abc, json, sys
HEAVY = set(sys.argv[1].split(','))
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.split('.')[0] in HEAVY:
            raise ImportError('blocked in this test: ' + name)
sys.meta_path.insert(0, Block())

from fastapi.testclient import TestClient
import app as A

with TestClient(A.app) as c:
    health = c.get('/api/health').json()
    job = c.post('/api/jobs', json={'url': 'https://youtu.be/dQw4w9WgXcQ', 'max_comments': 300}).json()
    with c.stream('GET', job['events_url']) as r:
        names = [ln.split(': ', 1)[1] for ln in r.iter_lines() if ln.startswith('event: ')]
    page = c.get(job['comments_url']).json()
print(json.dumps({
    'health': health['status'], 'model': health['default_model'], 'max_comments': health['max_comments'],
    'last_event': names[-1], 'comments': page['total'],
    'heavy_loaded': sorted(m for m in sys.modules if m.split('.')[0] in HEAVY),
}))
'''


def test_server_runs_from_the_image_files_without_heavy_libraries(tmp_path):
    pytest.importorskip('onnx')
    from test_onnx_backend import _write_tiny_model

    app_dir = tmp_path / 'app'
    for rel in image_files():
        dest = app_dir / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / rel, dest)
    model = _write_tiny_model(tmp_path / 'tiny')
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(('ONNX', 'MINILM', 'MODEL', 'PUBLIC', 'RATE', 'YOUTUBE', 'TRUSTED', 'MAX_'))
    }
    env.update(DEMO_MODE='true', ONNX_MODEL=str(model), MINILM_MODEL='', PUBLIC_MAX_COMMENTS='5000')
    out = subprocess.run(
        [sys.executable, '-c', RUN_SERVER, ','.join(HEAVY)],
        cwd=app_dir / 'backend',
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert out.returncode == 0, out.stderr[-3000:]
    res = json.loads(out.stdout.strip().splitlines()[-1])
    assert res == {
        'health': 'ok',
        'model': 'transformer:tiny',
        'max_comments': 5000,
        'last_event': 'done',
        'comments': res['comments'],
        'heavy_loaded': [],
    }
    assert res['comments'] > 0


def test_image_workflow_runs_by_hand_only():
    yaml = pytest.importorskip('yaml')
    wf = yaml.safe_load((ROOT / '.github' / 'workflows' / 'backend-image.yml').read_text())
    on = wf.get(True, wf.get('on'))  # YAML reads a bare `on:` key as True
    assert list(on) == ['workflow_dispatch']
    step = next(
        s for s in wf['jobs']['image']['steps'] if s.get('uses', '').startswith('docker/build-push-action')
    )
    assert step['with']['platforms'] == 'linux/amd64' and step['with']['file'] == 'backend/Dockerfile'
    assert 'ghcr.io' in (ROOT / '.github' / 'workflows' / 'backend-image.yml').read_text()
