"""
model_store.py — download a missing model folder at startup (deployments only).

The server image holds code only. When MODEL_BASE_URL is set (src/config.py) and a model
the server would load is missing, its files are downloaded from
<MODEL_BASE_URL>/<folder>/<file> before the models load. Without MODEL_BASE_URL nothing
here runs, and a model already on disk is never downloaded again, so a local server
behaves as before.

Only the files listed for the folder in backend/model_manifest.json are fetched: the
three a server needs (onnx_meta.json, tokenizer.json and the served model file, not the
fp32 export or training logs). scripts/deploy/write_model_manifest.py writes that list
from the local model folders. Each file is streamed to <name>.part, checked against the
manifest's size and SHA-256, and only then renamed into place, so a broken download never
looks like a model.

MODEL_BASE_URL may hold a secret (for example a storage access token in its query
string). It is never logged and never put in an error message: logs name only the folder
and file, and errors only the exception type or HTTP status.

Which folders: the ONNX_MODEL choices in order, stopping at the first one that is on disk
or downloads, then MINILM_MODEL (loaded on its first request, but its files must be there
for /api/health to offer it).
"""

import hashlib
import json
import logging
import os
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional
from urllib.parse import quote, urlsplit, urlunsplit

logger = logging.getLogger(__name__)
# urllib3 logs request URLs at DEBUG level; keep it quiet whatever the root level is.
logging.getLogger('urllib3').setLevel(logging.WARNING)

MANIFEST_PATH = Path(__file__).resolve().parent.parent / 'model_manifest.json'
CHUNK = 1 << 20
ATTEMPTS = 3
BACKOFF_S = 2.0


class ModelDownloadError(RuntimeError):
    """A file could not be downloaded or failed its check. The message holds no URL."""


def load_manifest(path: Path = MANIFEST_PATH) -> Dict[str, Dict]:
    if not path.exists():
        return {}
    return json.loads(path.read_text()).get('models', {})


def file_url(base_url: str, folder: str, name: str) -> str:
    """<base>/<folder>/<name>, keeping the base URL's query string (an access token)."""
    parts = urlsplit(base_url)
    path = f"{parts.path.rstrip('/')}/{quote(folder)}/{quote(name)}"
    return urlunsplit((parts.scheme, parts.netloc, path, parts.query, ''))


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(CHUNK), b''):
            h.update(block)
    return h.hexdigest()


def _matches(path: Path, spec: Dict) -> bool:
    return path.exists() and path.stat().st_size == spec['bytes'] and sha256_of(path) == spec['sha256']


def _download_file(url: str, dest: Path, spec: Dict, label: str, session) -> None:
    """Stream url to dest, checking size and SHA-256; retries ATTEMPTS times."""
    import requests

    part = dest.with_name(dest.name + '.part')
    last = 'unknown error'
    for attempt in range(1, ATTEMPTS + 1):
        try:
            with session.get(url, stream=True, timeout=(10, 60)) as resp:
                if resp.status_code != 200:
                    last = f'HTTP {resp.status_code}'
                    if resp.status_code in (401, 403, 404):
                        break  # retrying will not help
                    raise ModelDownloadError(last)
                h, size = hashlib.sha256(), 0
                with open(part, 'wb') as f:
                    for block in resp.iter_content(CHUNK):
                        f.write(block)
                        h.update(block)
                        size += len(block)
            if size != spec['bytes']:
                last = f'size {size} bytes, expected {spec["bytes"]}'
            elif h.hexdigest() != spec['sha256']:
                last = 'SHA-256 does not match the manifest'
            else:
                os.replace(part, dest)
                return
        except ModelDownloadError:
            pass
        except (requests.exceptions.RequestException, OSError) as e:
            last = type(e).__name__  # never str(e): it can contain the URL
        part.unlink(missing_ok=True)
        if attempt < ATTEMPTS:
            logger.warning(f'[models] {label}: attempt {attempt} failed ({last}); retrying')
            time.sleep(BACKOFF_S * attempt)
    part.unlink(missing_ok=True)
    raise ModelDownloadError(f'{label}: download failed ({last})')


def download_folder(folder: str, dest_dir: Path, base_url: str, manifest: Dict, session=None) -> None:
    """Fetch the manifest's files for `folder` into dest_dir (files already correct are kept)."""
    import requests

    spec = manifest[folder]
    dest_dir.mkdir(parents=True, exist_ok=True)
    own = session is None
    session = session or requests.Session()
    try:
        # Small files first, the model last: onnx_meta.json says which model file is served.
        for name, fspec in sorted(spec['files'].items(), key=lambda kv: kv[1]['bytes']):
            label = f'{folder}/{name}'
            dest = dest_dir / name
            if _matches(dest, fspec):
                continue
            t0 = time.time()
            _download_file(file_url(base_url, folder, name), dest, fspec, label, session)
            logger.info(f'[models] {label}: {fspec["bytes"] / 2**20:.1f} MB in {time.time() - t0:.1f}s')
    finally:
        if own:
            session.close()


def _present(model_dir: Path) -> bool:
    from src.onnx_model import find_serve_file

    try:
        find_serve_file(model_dir)
        return True
    except FileNotFoundError:
        return False


def _ensure(model_dir: Path, base_url: str, manifest: Dict, session) -> bool:
    """True if the folder is on disk now (already, or after a download)."""
    if _present(model_dir):
        return True
    folder = model_dir.name
    if folder not in manifest:
        logger.warning(f'[models] {folder} is missing and not in model_manifest.json; not downloaded')
        return False
    t0 = time.time()
    try:
        download_folder(folder, model_dir, base_url, manifest, session)
    except ModelDownloadError as e:
        logger.error(f'[models] {e}')
        return False
    logger.info(f'[models] {folder} ready in {time.time() - t0:.1f}s')
    return _present(model_dir)


def prepare_models(
    main_setting: str,
    minilm_setting: str,
    models_dir: Path,
    base_url: str,
    manifest: Optional[Dict] = None,
    session=None,
    resolve: Optional[Callable[[str, Path], Optional[Path]]] = None,
) -> List[str]:
    """Download what the server is about to load and is missing. Returns the folders
    now on disk. Does nothing (returns []) without base_url."""
    if not base_url:
        return []
    if resolve is None:
        from src.onnx_model import resolve_model_dir as resolve
    manifest = load_manifest() if manifest is None else manifest
    ready = []
    for choice in (main_setting or '').split(','):
        model_dir = resolve(choice, models_dir)
        if model_dir is not None and _ensure(model_dir, base_url, manifest, session):
            ready.append(model_dir.name)
            break  # the first main choice that is on disk is the one served
    minilm_dir = resolve(minilm_setting, models_dir)
    if minilm_dir is not None and minilm_dir.name not in ready:
        if _ensure(minilm_dir, base_url, manifest, session):
            ready.append(minilm_dir.name)
    return ready
