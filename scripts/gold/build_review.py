"""
Build the owner-review files for Stage 2.1 from the two labelling passes.

Outputs (gitignored):
  data/gold/resolve_v1_items.jsonl    items where the passes disagree on sentiment or language;
                                      fields a/b hold the two labels in RANDOM order per item
  data/gold/resolve_v1_key.json       which pass is shown as A / B (never sent to the browser)
  data/gold/spotcheck_v1_items.jsonl  30 agreed items, weighted to Romanized Nepali and Hinglish
"""

import argparse
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GOLD = ROOT / 'data' / 'gold'
SEED = 7
SPOT_QUOTA = {'ne_rom': 10, 'hi_rom': 10, 'ne_en_mix': 3, 'en': 3, 'ne_dev': 2, 'hi_dev': 2}


def load(name):
    return {
        r['item_id']: r for r in map(json.loads, (GOLD / name).read_text(encoding='utf-8').splitlines()) if r
    }


def lab(r):
    return {'sentiment': r['sentiment'], 'lang': r['lang'], 'flags': r.get('flags', [])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--items', default='items_v1.jsonl')
    ap.add_argument('--a', default='labels_passA.jsonl')
    ap.add_argument('--b', default='labels_passB.jsonl')
    ap.add_argument('--prefix', default='v1', help='output names: resolve_<prefix>_items.jsonl, ...')
    ap.add_argument('--no-spotcheck', action='store_true')
    args = ap.parse_args()
    items = load(args.items)
    A, B = load(args.a), load(args.b)
    rng = random.Random(SEED)
    resolve, key, agreed = [], {}, []
    for iid in sorted(items):
        a, b, it = A[iid], B[iid], items[iid]
        base = {'item_id': iid, 'text': it['text'], 'video_title': it['video_title']}
        if a['sentiment'] != b['sentiment'] or a['lang'] != b['lang']:
            first, second = (
                (('passA', a), ('passB', b)) if rng.random() < 0.5 else (('passB', b), ('passA', a))
            )
            resolve.append({**base, 'a': lab(first[1]), 'b': lab(second[1])})
            key[iid] = {
                'A': first[0],
                'B': second[0],
                'differs_on': [f for f in ('sentiment', 'lang') if a[f] != b[f]],
            }
        else:
            agreed.append({**base, 'agreed': lab(a)})

    spot = []
    for lang, k in SPOT_QUOTA.items():
        pool = [x for x in agreed if x['agreed']['lang'] == lang]
        spot += rng.sample(pool, min(k, len(pool)))
    rng.shuffle(spot)

    def write(name, rows):
        with (GOLD / name).open('w', encoding='utf-8') as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + '\n')

    rng.shuffle(resolve)
    write(f'resolve_{args.prefix}_items.jsonl', resolve)
    if not args.no_spotcheck:
        write(f'spotcheck_{args.prefix}_items.jsonl', spot)
    (GOLD / f'resolve_{args.prefix}_key.json').write_text(json.dumps(key, indent=1))
    n_sent = sum('sentiment' in v['differs_on'] for v in key.values())
    n_lang_only = sum(v['differs_on'] == ['lang'] for v in key.values())
    print(f'resolve: {len(resolve)} items ({n_sent} sentiment disagreements, {n_lang_only} language-only)')
    print(
        f'agreed: {len(agreed)}  spot-check: {len(spot)} '
        f'{ {l: sum(x["agreed"]["lang"] == l for x in spot) for l in SPOT_QUOTA} }'
    )


if __name__ == '__main__':
    main()
