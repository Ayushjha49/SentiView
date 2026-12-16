"""
Agreement between the two independent labelling passes of the gold set (Stage 2.1).

Reads data/gold/labels_passA.jsonl and labels_passB.jsonl (gitignored) and reports Cohen's
kappa for sentiment (5 labels, incl. mixed/skip), overall and per language group, plus kappa for
the language tag. Language group = the tag both passes agree on, else pass A's tag (stated in the
report). Writes reports/gold_v1_agreement.json (counts and kappas only, no text).
"""

import argparse
import json
from collections import Counter
from pathlib import Path

from sklearn.metrics import cohen_kappa_score

ROOT = Path(__file__).resolve().parents[2]
GOLD = ROOT / 'data' / 'gold'


def load(name):
    return {r['item_id']: r for r in map(json.loads, (GOLD / name).read_text().splitlines()) if r}


def kappa(a, b):
    if len(a) < 2 or len(set(a) | set(b)) < 2:
        return None
    return round(float(cohen_kappa_score(a, b)), 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--a', default='labels_passA.jsonl')
    ap.add_argument('--b', default='labels_passB.jsonl')
    ap.add_argument('--report', default='gold_v1_agreement.json')
    args = ap.parse_args()
    A, B = load(args.a), load(args.b)
    ids = sorted(A)
    assert set(ids) == set(B), 'passes cover different items'
    sa = [A[i]['sentiment'] for i in ids]
    sb = [B[i]['sentiment'] for i in ids]
    group = {
        i: A[i]['lang'] if A[i]['lang'] == B[i]['lang'] or not B[i]['lang'] else A[i]['lang'] for i in ids
    }

    report = {
        'n': len(ids),
        'sentiment': {
            'kappa': kappa(sa, sb),
            'raw_agreement': round(sum(x == y for x, y in zip(sa, sb)) / len(ids), 3),
            'disagreements': sum(x != y for x, y in zip(sa, sb)),
            'pass_A_counts': dict(Counter(sa)),
            'pass_B_counts': dict(Counter(sb)),
        },
        'language_tag': {
            'kappa': kappa([A[i]['lang'] or 'none' for i in ids], [B[i]['lang'] or 'none' for i in ids]),
            'raw_agreement': round(sum(A[i]['lang'] == B[i]['lang'] for i in ids) / len(ids), 3),
        },
        'per_language_group': {},
        'confusions': {},
    }
    for g in sorted(set(group.values()), key=str):
        gi = [i for i in ids if group[i] == g]
        ga, gb = [A[i]['sentiment'] for i in gi], [B[i]['sentiment'] for i in gi]
        report['per_language_group'][str(g)] = {
            'n': len(gi),
            'kappa': kappa(ga, gb),
            'raw_agreement': round(sum(x == y for x, y in zip(ga, gb)) / len(gi), 3),
        }
    conf = Counter(f'A:{x} / B:{y}' for x, y in zip(sa, sb) if x != y)
    report['confusions'] = dict(conf.most_common())

    (ROOT / 'reports').mkdir(exist_ok=True)
    (ROOT / 'reports' / args.report).write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
