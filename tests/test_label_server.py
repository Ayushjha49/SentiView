"""Labelling server: label / resolve / spotcheck modes validate and record correctly."""
import importlib.util
import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('label_server', ROOT / 'labeling' / 'label_server.py')
ls = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ls)

LAB = {'sentiment': 'positive', 'lang': 'en', 'flags': []}


def _serve(tmp_path, mode, extra):
    items = tmp_path / 'items.jsonl'
    items.write_text(json.dumps({'item_id': 'g1', 'text': 'hi', 'secret': 'x', **extra}) + '\n')
    out = tmp_path / 'out.jsonl'
    srv = ThreadingHTTPServer(('127.0.0.1', 0), ls.make_handler(ls.load_items(items, mode), out, 't', mode))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, out, f'http://127.0.0.1:{srv.server_port}'


def _post(base, rec):
    req = urllib.request.Request(base + '/api/label', data=json.dumps(rec).encode(),
                                 headers={'Content-Type': 'application/json'})
    try:
        return urllib.request.urlopen(req).status
    except urllib.error.HTTPError as e:
        return e.code


def test_label_mode_hides_extra_fields(tmp_path):
    srv, out, base = _serve(tmp_path, 'label', {'a': LAB})
    state = json.load(urllib.request.urlopen(base + '/api/state'))
    assert state['mode'] == 'label' and set(state['items'][0]) == {'item_id', 'text', 'video_title'}
    srv.shutdown()


def test_resolve_requires_choice_and_records_it(tmp_path):
    srv, out, base = _serve(tmp_path, 'resolve', {'a': LAB, 'b': {**LAB, 'sentiment': 'neutral'}})
    state = json.load(urllib.request.urlopen(base + '/api/state'))
    assert 'a' in state['items'][0] and 'secret' not in state['items'][0]
    assert _post(base, {'item_id': 'g1', **LAB}) == 400
    assert _post(base, {'item_id': 'g1', **LAB, 'choice': 'A'}) == 200
    rec = json.loads(out.read_text().splitlines()[-1])
    assert rec['choice'] == 'A' and rec['mode'] == 'resolve'
    srv.shutdown()


def test_spotcheck_requires_verdict(tmp_path):
    srv, out, base = _serve(tmp_path, 'spotcheck', {'agreed': LAB})
    assert _post(base, {'item_id': 'g1', **LAB, 'verdict': 'maybe'}) == 400
    assert _post(base, {'item_id': 'g1', **LAB, 'sentiment': 'negative', 'verdict': 'wrong'}) == 200
    assert json.loads(out.read_text())['verdict'] == 'wrong'
    srv.shutdown()


def test_resolve_mode_needs_proposals(tmp_path):
    p = tmp_path / 'items.jsonl'
    p.write_text(json.dumps({'item_id': 'g1', 'text': 'hi'}) + '\n')
    with pytest.raises(SystemExit):
        ls.load_items(p, 'resolve')
