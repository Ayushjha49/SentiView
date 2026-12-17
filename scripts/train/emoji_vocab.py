"""
emoji_vocab.py: the emojis finetune.py --emoji-tokens adds to the tokenizer.

    venv/bin/python scripts/train/emoji_vocab.py --data data/train/<trainset>.csv [--n 150]

Counts emojis, as backend/src/onnx_model.normalise leaves them (spaced, no skin tones or
variation selectors, flags as one unit), over the training set's text and the unlabelled
YouTube comment pools (data/gold/pool_*.jsonl, data/relabel/pool_v3.jsonl). Gold comments
are never counted. Keeps the --n most common and names each one with its CLDR short name
(the `emoji` package: "❤" -> "red heart", flags -> "flag of nepal"); finetune.py starts each
new embedding at the mean embedding of that name.

Output: scripts/train/emoji_tokens.json (committed; Colab needs no emoji package)
    [{"token": "❤", "name": "red heart", "count": 1234}, ...]
"""

import argparse
import collections
import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'backend'))
from src.onnx_model import EMOJI_PATTERN, normalise  # noqa: E402

OUT = ROOT / 'scripts' / 'train' / 'emoji_tokens.json'
WHOLE = re.compile(f'^(?:{EMOJI_PATTERN})$')


def name_of(e):
    import emoji

    raw = emoji.demojize(e, delimiters=('', ''))
    if raw == e:  # not in the emoji package's list (e.g. a plain arrow or ©)
        import unicodedata

        raw = ' '.join(unicodedata.name(c, '') for c in e) or 'symbol'
    words = raw.replace('_', ' ').replace('-', ' ').lower()
    if len(e) == 2 and all(0x1F1E6 <= ord(c) <= 0x1F1FF for c in e):
        words = f'flag of {words}'
    return ' '.join(words.split())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True, help='training CSV (column text)')
    ap.add_argument('--n', type=int, default=150)
    args = ap.parse_args()

    gold = {json.loads(line)['comment_id'] for line in (ROOT / 'data/gold/gold_v1.jsonl').open()}
    texts = [r['text'] for r in csv.DictReader(open(args.data))]
    n_train = len(texts)
    pools = sorted((ROOT / 'data/gold').glob('pool_*.jsonl')) + sorted(
        (ROOT / 'data/relabel').glob('pool_v3.jsonl')
    )
    for p in pools:
        texts += [c['text'] for c in map(json.loads, p.open()) if c['comment_id'] not in gold]
    counts = collections.Counter(w for t in texts for w in normalise(t).split() if WHOLE.match(w))
    top = [{'token': e, 'name': name_of(e), 'count': n} for e, n in counts.most_common(args.n)]
    OUT.write_text(json.dumps(top, ensure_ascii=False, indent=1) + '\n')
    print(
        f'{len(counts)} distinct emojis in {n_train:,} training rows + {len(texts) - n_train:,} pool comments '
        f'({", ".join(p.name for p in pools)}); top {len(top)} cover '
        f'{sum(e["count"] for e in top) / max(1, sum(counts.values())):.1%} of emoji occurrences -> {OUT.relative_to(ROOT)}'
    )
    print(' '.join(f"{e['token']}={e['name']}" for e in top[:25]))


if __name__ == '__main__':
    main()
