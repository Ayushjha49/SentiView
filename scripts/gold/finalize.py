"""
Finalise gold set v1 labels from all labelling sources (Stage 2.1).

Precedence per item (later wins):
  1. pass A label (when both passes agreed, it equals pass B)
  2. owner resolution of a disagreement (resolve_*_owner.jsonl)
  3. owner spot-check verdict "wrong" + owner's label (spotcheck_v1_owner.jsonl)
  4. language re-tag under guide v0.3 (NE vs NE-EN rule), data/gold/lang_retag_v03.json,
     applied only where the owner did not set the language personally.
  5. owner decisions under later guide versions, scripts/gold/overrides_v06.json
     ({item_id: {sentiment?, lang?, reason}}); source gets '+guide_v0.6'.

Batches: v1 (g001-g500), topup (g501-g607), topup2 (g608-g662).

Outputs:
  data/gold/gold_v1_labels.csv  COMMITTED: item_id, comment_id, video_id, sentiment, lang,
                                flags, source  (no text)
  data/gold/gold_v1.jsonl       gitignored: the same plus text and video_title, for evaluation
"""

import csv
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
G = ROOT / 'data' / 'gold'
BATCHES = [  # items, pass A, owner resolutions, owner spot-check
    ('items_v1.jsonl', 'labels_passA.jsonl', 'resolve_v1_owner.jsonl', 'spotcheck_v1_owner.jsonl'),
    ('items_v1_topup.jsonl', 'labels_topup_passA.jsonl', 'resolve_v1_topup_owner.jsonl', None),
    ('items_v1_topup2.jsonl', 'labels_topup2_passA.jsonl', 'resolve_v1_topup2_owner.jsonl', None),
]


def last(name):
    out = {}
    if name and (G / name).exists():
        for line in (G / name).read_text(encoding='utf-8').splitlines():
            if line.strip():
                r = json.loads(line)
                out[r['item_id']] = r
    return out


def merged():
    """Return {item_id: record} with labels and provenance, before the v0.3 language re-tag."""
    rows = {}
    for items_f, a_f, res_f, spot_f in BATCHES:
        items, A, res, spot = last(items_f), last(a_f), last(res_f), last(spot_f)
        for iid, it in items.items():
            lab, src, owner_lang = A[iid], 'two_pass_agreed', False
            if iid in res:
                lab, src, owner_lang = res[iid], f"owner_resolved_{res[iid].get('choice', 'other')}", True
            if iid in spot:
                owner_lang = True
                if spot[iid]['verdict'] == 'wrong':
                    lab, src = spot[iid], 'owner_spotcheck_corrected'
                else:
                    src = 'owner_spotcheck_confirmed'
            rows[iid] = {
                'item_id': iid,
                'comment_id': it['comment_id'],
                'video_id': it['video_id'],
                'video_title': it.get('video_title', ''),
                'text': it['text'],
                'sentiment': lab['sentiment'],
                'lang': lab['lang'],
                'flags': sorted(lab.get('flags', [])),
                'source': src,
                'owner_lang': owner_lang,
            }
    return rows


def main():
    rows = merged()
    retag = (
        json.loads((G / 'lang_retag_v03.json').read_text()) if (G / 'lang_retag_v03.json').exists() else {}
    )
    changed = Counter()
    for iid, new_lang in retag.items():
        r = rows[iid]
        if r['owner_lang'] or r['lang'] == new_lang:
            continue
        changed[f"{r['lang']}->{new_lang}"] += 1
        r['lang'] = new_lang
        r['source'] += '+lang_v0.3'

    overrides = json.loads((ROOT / 'scripts' / 'gold' / 'overrides_v06.json').read_text())
    for iid, o in overrides.items():
        r = rows[iid]
        for field in ('sentiment', 'lang'):
            if field in o and r[field] != o[field]:
                changed[f'{field} {r[field]}->{o[field]} (v0.6)'] += 1
                r[field] = o[field]
        r['source'] += '+guide_v0.6'

    with (G / 'gold_v1_labels.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['item_id', 'comment_id', 'video_id', 'sentiment', 'lang', 'flags', 'source'])
        for r in sorted(rows.values(), key=lambda r: r['item_id']):
            w.writerow(
                [
                    r['item_id'],
                    r['comment_id'],
                    r['video_id'],
                    r['sentiment'],
                    r['lang'],
                    ';'.join(r['flags']),
                    r['source'],
                ]
            )
    with (G / 'gold_v1.jsonl').open('w', encoding='utf-8') as f:
        for r in sorted(rows.values(), key=lambda r: r['item_id']):
            f.write(json.dumps({k: v for k, v in r.items() if k != 'owner_lang'}, ensure_ascii=False) + '\n')

    print(f'items {len(rows)}  changes applied: {dict(changed)} (total {sum(changed.values())})')
    print('sentiment', dict(Counter(r['sentiment'] for r in rows.values())))
    print('lang', dict(Counter(r['lang'] for r in rows.values())))
    print('source', dict(Counter(r['source'] for r in rows.values())))


if __name__ == '__main__':
    main()
