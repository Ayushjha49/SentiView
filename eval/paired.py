"""
paired.py: paired bootstrap of the primary-metric difference between two prediction files.

    venv/bin/python -m eval.paired data/gold/preds_A.csv data/gold/preds_B.csv [--n 2000]

Both files come from eval.evaluate (columns item_id, gold, lang, pred) or are
raw external files (item_id, p_*) joined with gold. Prints B - A with a 95% CI
and the share of resamples where B > A. Resampling is within language group.
"""

import argparse
import csv
import json

import numpy as np

from eval.evaluate import GOLD, LABELS, LATIN_GROUPS, primary


def load(path):
    out = {}
    for r in csv.DictReader(open(path)):
        out[r['item_id']] = r.get('pred') or LABELS[int(np.argmax([float(r['p_' + l]) for l in LABELS]))]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('a')
    ap.add_argument('b')
    ap.add_argument('--n', type=int, default=2000)
    args = ap.parse_args()
    A, B = load(args.a), load(args.b)
    gold = [json.loads(l) for l in GOLD.open()]
    rows = [
        g
        for g in gold
        if g['item_id'] in A and g['item_id'] in B and g['sentiment'] != 'mixed' and g['lang'] in LATIN_GROUPS
    ]
    y = np.array([r['sentiment'] for r in rows])
    lang = np.array([r['lang'] for r in rows])
    pa = np.array([A[r['item_id']] for r in rows])
    pb = np.array([B[r['item_id']] for r in rows])
    rng = np.random.default_rng(0)
    groups = [np.where(lang == g)[0] for g in LATIN_GROUPS]
    diffs = []
    for _ in range(args.n):
        idx = np.concatenate([rng.choice(ix, len(ix)) for ix in groups])
        diffs.append(primary(y[idx], pb[idx], lang[idx]) - primary(y[idx], pa[idx], lang[idx]))
    d = primary(y, pb, lang) - primary(y, pa, lang)
    print(
        f'n={len(rows)}  primary A={primary(y, pa, lang):.3f}  B={primary(y, pb, lang):.3f}  '
        f'B-A={d:+.3f} [{np.percentile(diffs, 2.5):+.3f}, {np.percentile(diffs, 97.5):+.3f}]  '
        f'P(B>A)={np.mean(np.array(diffs) > 0):.2f}  changed preds={int((pa != pb).sum())}'
    )


if __name__ == '__main__':
    main()
