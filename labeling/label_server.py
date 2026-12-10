"""
label_server.py — tiny local labelling tool for the gold set (Stage 2).

USAGE (from the repo root):
    venv/bin/python labeling/label_server.py \
        --items data/gold/blind100_items.jsonl \
        --out   data/gold/labels_owner_blind.jsonl
then open http://127.0.0.1:8765

- Items file: JSON lines with at least {"item_id", "text"}; optional "video_title".
  It contains NO proposed labels (blind labelling).
- Output: one JSON line per action, appended; the last line per item_id wins,
  so you can go back and change a label. Resumes where you stopped.
- Binds to 127.0.0.1 only. Standard library only.
"""
import argparse
import json
import threading
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
SENTIMENTS = {'positive', 'negative', 'neutral', 'mixed', 'skip'}
LANGS = {'en', 'ne_rom', 'ne_en_mix', 'hi_rom', 'ne_dev', 'hi_dev', 'other'}
FLAGS = {'sarcasm', 'unsure'}
_lock = threading.Lock()


def load_items(path: Path) -> list:
    items = [json.loads(l) for l in path.read_text(encoding='utf-8').splitlines() if l.strip()]
    for it in items:
        if 'item_id' not in it or 'text' not in it:
            raise SystemExit(f'{path}: every line needs item_id and text')
    # Only what the labeller needs to see; anything else (e.g. strata) stays hidden.
    return [{'item_id': it['item_id'], 'text': it['text'], 'video_title': it.get('video_title', '')}
            for it in items]


def load_labels(path: Path) -> dict:
    labels = {}
    if path.exists():
        for line in path.read_text(encoding='utf-8').splitlines():
            if line.strip():
                rec = json.loads(line)
                labels[rec['item_id']] = rec
    return labels


def make_handler(items, out_path: Path, annotator: str):
    ids = {it['item_id'] for it in items}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body, ctype='application/json'):
            data = body if isinstance(body, bytes) else json.dumps(body).encode()
            self.send_response(code)
            self.send_header('Content-Type', ctype)
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path in ('/', '/index.html'):
                return self._send(200, (HERE / 'index.html').read_bytes(), 'text/html; charset=utf-8')
            if self.path == '/api/state':
                return self._send(200, {'items': items, 'labels': load_labels(out_path), 'annotator': annotator})
            self._send(404, {'error': 'not found'})

        def do_POST(self):
            if self.path != '/api/label':
                return self._send(404, {'error': 'not found'})
            try:
                rec = json.loads(self.rfile.read(int(self.headers.get('Content-Length', 0))))
                assert rec['item_id'] in ids
                assert rec['sentiment'] in SENTIMENTS
                assert rec.get('lang') in LANGS | {None}
                assert rec['sentiment'] == 'skip' or rec.get('lang') in LANGS
                assert set(rec.get('flags', [])) <= FLAGS
            except Exception:
                return self._send(400, {'error': 'invalid label'})
            rec = {'item_id': rec['item_id'], 'sentiment': rec['sentiment'], 'lang': rec.get('lang'),
                   'flags': sorted(set(rec.get('flags', []))), 'annotator': annotator,
                   'ts': datetime.now(timezone.utc).isoformat(timespec='seconds')}
            with _lock, out_path.open('a', encoding='utf-8') as f:
                f.write(json.dumps(rec, ensure_ascii=False) + '\n')
            self._send(200, {'ok': True})

    return Handler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--items', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--annotator', default='owner')
    ap.add_argument('--port', type=int, default=8765)
    args = ap.parse_args()
    items = load_items(Path(args.items))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    srv = ThreadingHTTPServer(('127.0.0.1', args.port), make_handler(items, out, args.annotator))
    done = len(load_labels(out))
    print(f'{len(items)} items, {done} already labelled → http://127.0.0.1:{args.port}  (Ctrl+C to stop)')
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
