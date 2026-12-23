#!/usr/bin/env python3
"""
smoke_test.py — fixed end-to-end checks against the running backend.

Records, per (video × model mode):
  status, wall time, analyzed count, distribution, verdict fields,
  model_used, server-reported processing time, peak server RSS during the call,
  /api/health latency probed while the analysis runs (BE-01 check),
  and SHA-1 fingerprints of the sample comments (no comment text is stored).

Also records server cold-start time and idle RSS when --start-server is used.

Usage (from the repo root):
  venv/bin/python scripts/smoke_test.py --start-server --port 8011 --health-only --out baselines/stage0
  venv/bin/python scripts/smoke_test.py --start-server --port 8011 --out baselines/stage0

Each analyze call costs ~1 + ceil(max_comments/100) YouTube quota units
(defaults: 2 videos × 2 models × 6 = 24 units). Older runs in baselines/ used the
retired model values ml, dl and ensemble, which the API now rejects.
"""

import argparse
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
VIDEOS_FILE = ROOT / 'scripts' / 'smoke_videos.json'
KEY_RE = re.compile(r'(key=)[^&\s"\']+', re.IGNORECASE)


# ── Helpers ────────────────────────────────────────────────────────────────
def scrub(text: str) -> str:
    """Remove anything that looks like an API key from error text before saving."""
    return KEY_RE.sub(r'\1<redacted>', text or '')


sys.path.insert(0, str(ROOT / 'backend' / 'src'))
from lang_markers import _TOKEN_RE, ENGLISH, HINDI, NEPALI  # noqa: E402


def marker_counts(text: str) -> dict:
    """Language hint for a sample comment without storing its text."""
    toks = [t.replace("'", '') for t in _TOKEN_RE.findall(text.lower())]
    return {
        'ne': sum(t in NEPALI for t in toks),
        'hi': sum(t in HINDI for t in toks),
        'en': sum(t in ENGLISH for t in toks),
        'tokens': len(toks),
    }


def fingerprint(text: str) -> str:
    return hashlib.sha1(text.encode('utf-8')).hexdigest()[:12]


def rss_mb(pid: int) -> float | None:
    """Resident set size of a process tree (pid + children), in MB, via ps."""
    try:
        out = subprocess.run(
            ['ps', '-A', '-o', 'pid=,ppid=,rss='], capture_output=True, text=True, check=True
        ).stdout
    except Exception:
        return None
    rows = [tuple(map(int, line.split())) for line in out.strip().splitlines()]
    children = {}
    for p, pp, _ in rows:
        children.setdefault(pp, []).append(p)
    rss = {p: r for p, _, r in rows}
    total, stack = 0, [pid]
    while stack:
        p = stack.pop()
        total += rss.get(p, 0)
        stack.extend(children.get(p, []))
    return round(total / 1024, 1) if total else None


class RssSampler:
    """Samples peak RSS of the server while a request runs."""

    def __init__(self, pid: int | None, interval: float = 0.25):
        self.pid, self.interval, self.peak = pid, interval, None
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.is_set():
            v = rss_mb(self.pid) if self.pid else None
            if v is not None and (self.peak is None or v > self.peak):
                self.peak = v
            self._stop.wait(self.interval)

    def __enter__(self):
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._t.join()


class HealthProber:
    """Calls /api/health every few seconds while an analysis runs (BE-01)."""

    def __init__(self, base: str, delay: float = 2.0, timeout: float = 2.0):
        self.base, self.delay, self.timeout = base, delay, timeout
        self.results: list[dict] = []
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        if self._stop.wait(self.delay):
            return
        while not self._stop.is_set():
            t0 = time.perf_counter()
            try:
                r = requests.get(f'{self.base}/api/health', timeout=self.timeout)
                self.results.append(
                    {'ok': r.status_code == 200, 'latency_s': round(time.perf_counter() - t0, 3)}
                )
            except requests.exceptions.RequestException:
                self.results.append({'ok': False, 'latency_s': None, 'timeout': True})
            self._stop.wait(self.delay)

    def __enter__(self):
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._t.join()

    def summary(self) -> dict:
        n = len(self.results)
        ok = [r for r in self.results if r['ok']]
        return {
            'probes': n,
            'answered_within_timeout': len(ok),
            'max_latency_s': max((r['latency_s'] for r in ok), default=None),
        }


def start_server(port: int) -> tuple[subprocess.Popen, float]:
    """Start uvicorn (no reload) from backend/ and wait for /api/health."""
    import socket

    with socket.socket() as sock:
        if sock.connect_ex(('127.0.0.1', port)) == 0:
            raise RuntimeError(f'Port {port} is already in use; pass --port with a free port.')
    log = open(ROOT / 'logs' / 'smoke_server.log', 'w')
    proc = subprocess.Popen(
        [
            str(ROOT / 'venv' / 'bin' / 'python'),
            '-m',
            'uvicorn',
            'app:app',
            '--host',
            '127.0.0.1',
            '--port',
            str(port),
        ],
        cwd=ROOT / 'backend',
        stdout=log,
        stderr=subprocess.STDOUT,
    )
    t0 = time.perf_counter()
    base = f'http://127.0.0.1:{port}'
    while time.perf_counter() - t0 < 180:
        if proc.poll() is not None:
            raise RuntimeError('Server exited during startup; see logs/smoke_server.log')
        try:
            if requests.get(f'{base}/api/health', timeout=1).status_code == 200:
                return proc, round(time.perf_counter() - t0, 2)
        except requests.exceptions.RequestException:
            pass
        time.sleep(0.25)
    proc.terminate()
    raise RuntimeError('Server did not become healthy within 180 s')


def git_info() -> dict:
    def run(*a):
        return subprocess.run(['git', *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()

    return {
        'commit': run('rev-parse', '--short', 'HEAD'),
        'branch': run('rev-parse', '--abbrev-ref', 'HEAD'),
        'dirty': bool(run('status', '--porcelain', '--untracked-files=no')),
    }


def analyze(base: str, video: dict, mode: str, max_comments: int, pid: int | None, timeout: float) -> dict:
    url = f"https://www.youtube.com/watch?v={video['id']}"
    rec = {'video_key': video['key'], 'video_id': video['id'], 'mode': mode, 'max_comments': max_comments}
    t0 = time.perf_counter()
    with RssSampler(pid) as rss, HealthProber(base) as probe:
        try:
            r = requests.post(
                f'{base}/api/analyze',
                json={'url': url, 'model': mode, 'max_comments': max_comments},
                timeout=timeout,
            )
            rec['http_status'] = r.status_code
            try:
                body = r.json()
            except ValueError:
                body = {'error': r.text[:300]}
        except requests.exceptions.RequestException as e:
            rec['http_status'] = None
            body = {'error': f'{type(e).__name__}: {e}'}
    rec['wall_time_s'] = round(time.perf_counter() - t0, 2)
    rec['peak_server_rss_mb'] = rss.peak
    rec['health_during_analysis'] = probe.summary()

    if rec['http_status'] == 200 and body.get('success'):
        # Keep every scalar field the API returns (field set changes between stages),
        # but never the comment text itself.
        for k, v in body.items():
            if k in ('top_positive', 'top_negative'):
                rec[k] = [{'sha1': fingerprint(t), 'chars': len(t), 'markers': marker_counts(t)} for t in v]
            elif k != 'thumbnail':
                rec[k] = v
    else:
        rec['error'] = scrub(str(body.get('error') or body.get('detail') or body))[:500]
    return rec


# ── Main ───────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', required=True, help='output directory, e.g. baselines/stage0')
    ap.add_argument('--base-url', default='http://127.0.0.1:8000')
    ap.add_argument(
        '--start-server', action='store_true', help='start uvicorn on --port and measure cold start + RSS'
    )
    ap.add_argument('--port', type=int, default=8000)
    ap.add_argument('--server-pid', type=int, help='pid of an already running server (for RSS)')
    ap.add_argument('--modes', default='muril,minilm', help='request model values (auto, muril, minilm)')
    ap.add_argument('--videos', help='comma-separated video keys from smoke_videos.json (default: all)')
    ap.add_argument('--max-comments', type=int, default=500)
    ap.add_argument('--timeout', type=float, default=300)
    ap.add_argument(
        '--health-only', action='store_true', help='only measure startup/health; no YouTube quota used'
    )
    args = ap.parse_args()

    out = (ROOT / args.out) if not os.path.isabs(args.out) else Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(VIDEOS_FILE.read_text())
    if not args.health_only and not cfg.get('approved'):
        sys.exit(f'{VIDEOS_FILE.name} is not approved yet (set "approved": true after review).')

    proc, pid, base = None, args.server_pid, args.base_url
    summary = {
        'timestamp_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'git': git_info(),
        'max_comments': args.max_comments,
        'runs': [],
    }
    try:
        if args.start_server:
            proc, cold = start_server(args.port)
            pid, base = proc.pid, f'http://127.0.0.1:{args.port}'
            time.sleep(1.0)
            summary['cold_start_s'] = cold
            summary['idle_rss_mb'] = rss_mb(pid)
            print(f'server ready in {cold}s, idle RSS {summary["idle_rss_mb"]} MB')

        t0 = time.perf_counter()
        h = requests.get(f'{base}/api/health', timeout=10)
        summary['health'] = {
            'status': h.status_code,
            'body': h.json(),
            'latency_s': round(time.perf_counter() - t0, 3),
        }
        print('health:', summary['health'])

        if not args.health_only:
            wanted = set(args.videos.split(',')) if args.videos else None
            videos = [v for v in cfg['videos'] if wanted is None or v['key'] in wanted]
            if wanted and len(videos) != len(wanted):
                sys.exit(f'unknown video key(s): {wanted - {v["key"] for v in videos}}')
            for video in videos:
                for mode in args.modes.split(','):
                    rec = analyze(base, video, mode, args.max_comments, pid, args.timeout)
                    summary['runs'].append(rec)
                    (out / f"{video['key']}__{mode}.json").write_text(json.dumps(rec, indent=2))
                    dist = rec.get('distribution')
                    print(
                        f"{video['key']:<18} {mode:<9} http={rec['http_status']} "
                        f"wall={rec['wall_time_s']}s n={rec.get('analyzed_count')} "
                        f"dist={dist} verdict={rec.get('overall_sentiment')} "
                        f"rss_peak={rec['peak_server_rss_mb']}MB "
                        f"health={rec['health_during_analysis']}"
                        + (f" error={rec['error']}" if 'error' in rec else '')
                    )
        if pid:
            summary['final_rss_mb'] = rss_mb(pid)
    finally:
        if proc:
            proc.send_signal(signal.SIGINT)
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
        (out / 'summary.json').write_text(json.dumps(summary, indent=2))
        print(f'saved → {out.relative_to(ROOT) if out.is_relative_to(ROOT) else out}')


if __name__ == '__main__':
    main()
