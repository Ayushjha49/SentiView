"""
write_model_manifest.py — list the files a server needs for each model folder, with their
sizes and SHA-256, in backend/model_manifest.json (read by backend/src/model_store.py).

    venv/bin/python scripts/deploy/write_model_manifest.py              # muril_v4 and minilm
    venv/bin/python scripts/deploy/write_model_manifest.py muril_v4     # only these folders

Per folder: onnx_meta.json, tokenizer.json and the file the server loads (onnx_meta.json's
serve_file). Those are the files to upload to private storage, under <folder>/<file>.
The manifest holds names, sizes and hashes only, never model data, so it is committed.
Run it again after changing a model folder, or startup downloads will fail their check.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'backend'))

from src.model_store import MANIFEST_PATH, sha256_of
from src.onnx_model import find_serve_file

MODELS_DIR = ROOT / 'models' / 'stage4'
DEFAULT_FOLDERS = ['muril_v4', 'minilm']


def folder_entry(model_dir: Path) -> dict:
    serve = find_serve_file(model_dir)  # also checks that onnx_meta.json and tokenizer.json exist
    files = {}
    for name in ('onnx_meta.json', 'tokenizer.json', serve.name):
        p = model_dir / name
        files[name] = {'bytes': p.stat().st_size, 'sha256': sha256_of(p)}
    return {'serve_file': serve.name, 'files': files}


def main(folders):
    manifest = {
        'about': 'Files each model folder needs to be served; written by scripts/deploy/write_model_manifest.py.',
        'models': {f: folder_entry(MODELS_DIR / f) for f in folders},
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + '\n')
    for f, entry in manifest['models'].items():
        for name, spec in entry['files'].items():
            print(f'{f}/{name}\t{spec["bytes"]:,} bytes\t{spec["sha256"]}')
    print(f'-> {MANIFEST_PATH.relative_to(ROOT)}')


if __name__ == '__main__':
    main(sys.argv[1:] or DEFAULT_FOLDERS)
