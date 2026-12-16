"""
label_server.py — tiny local labelling tool for the gold set (Stage 2).

USAGE (from the repo root):
    venv/bin/python labeling/label_server.py --mode resolve \
        --items data/gold/resolve_v1_items.jsonl --out data/gold/resolve_v1_owner.jsonl
    venv/bin/python labeling/label_server.py --mode spotcheck \
        --items data/gold/spotcheck_v1_items.jsonl --out data/gold/spotcheck_v1_owner.jsonl
then open http://127.0.0.1:8765

Modes
- label     (default) blind labelling. Items: {"item_id", "text", optional "video_title"}.
- resolve   items also carry "a" and "b": two proposed labels {sentiment, lang, flags}.
            Key A or B accepts that proposal; or type a different label.
            Records carry choice = "A" | "B" | "other".
- spotcheck items also carry "agreed": the label both passes agreed on.
            Key Y = correct; typing a sentiment records your label (verdict "wrong"
            if it differs from the agreed one, "correct" if it is the same).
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


MODES = ('label', 'resolve', 'spotcheck')
PROPOSAL_FIELDS = {'label': (), 'resolve': ('a', 'b'), 'spotcheck': ('agreed',)}


def load_items(path: Path, mode: str = 'label') -> list:
    items = [json.loads(l) for l in path.read_text(encoding='utf-8').splitlines() if l.strip()]
    for it in items:
        if 'item_id' not in it or 'text' not in it:
            raise SystemExit(f'{path}: every line needs item_id and text')
    # Only what the labeller needs to see; anything else (e.g. strata) stays hidden.
    out = []
    for it in items:
        rec = {'item_id': it['item_id'], 'text': it['text'], 'video_title': it.get('video_title', '')}
        for f in PROPOSAL_FIELDS[mode]:
            if f not in it:
                raise SystemExit(f'{path}: mode {mode} needs field "{f}" on every line')
            rec[f] = it[f]
        out.append(rec)
    return out


def load_labels(path: Path) -> dict:
    labels = {}
    if path.exists():
        for line in path.read_text(encoding='utf-8').splitlines():
            if line.strip():
                rec = json.loads(line)
                labels[rec['item_id']] = rec
    return labels


def make_handler(items, out_path: Path, annotator: str, mode: str = 'label'):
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
                return self._send(
                    200,
                    {'items': items, 'labels': load_labels(out_path), 'annotator': annotator, 'mode': mode},
                )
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
                if mode == 'resolve':
                    assert rec.get('choice') in ('A', 'B', 'other')
                if mode == 'spotcheck':
                    assert rec.get('verdict') in ('correct', 'wrong')
            except Exception:
                return self._send(400, {'error': 'invalid label'})
            extra = {k: rec[k] for k in ('choice', 'verdict') if k in rec}
            rec = {
                'item_id': rec['item_id'],
                'sentiment': rec['sentiment'],
                'lang': rec.get('lang'),
                'flags': sorted(set(rec.get('flags', []))),
                **extra,
                'annotator': annotator,
                'mode': mode,
                'ts': datetime.now(timezone.utc).isoformat(timespec='seconds'),
            }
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
    ap.add_argument('--mode', choices=MODES, default='label')
    args = ap.parse_args()
    items = load_items(Path(args.items), args.mode)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    srv = ThreadingHTTPServer(('127.0.0.1', args.port), make_handler(items, out, args.annotator, args.mode))
    done = len(load_labels(out))
    print(
        f'[{args.mode}] {len(items)} items, {done} already labelled → http://127.0.0.1:{args.port}  (Ctrl+C to stop)'
    )
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
