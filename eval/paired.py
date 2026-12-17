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
    r = paired_diff(y, lang, pa, pb, args.n)
    print(
        f"n={len(rows)}  primary A={r['a']:.3f}  B={r['b']:.3f}  "
        f"B-A={r['diff']:+.3f} [{r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}]  "
        f"P(B>A)={r['p_b_better']:.2f}  changed preds={int((pa != pb).sum())}"
    )


def paired_diff(y, lang, pa, pb, n=2000, metric=primary, seed=0):
    """metric(B) - metric(A) with a paired bootstrap 95% CI (resampled within language group)."""
    rng = np.random.default_rng(seed)
    groups = [np.where(lang == g)[0] for g in LATIN_GROUPS if (lang == g).any()]
    diffs = []
    for _ in range(n):
        idx = np.concatenate([rng.choice(ix, len(ix)) for ix in groups])
        diffs.append(metric(y[idx], pb[idx], lang[idx]) - metric(y[idx], pa[idx], lang[idx]))
    a, b = metric(y, pa, lang), metric(y, pb, lang)
    return {
        'a': float(a),
        'b': float(b),
        'diff': float(b - a),
        'ci': [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
        'p_b_better': float(np.mean(np.array(diffs) > 0)),
        'n_boot': n,
    }


if __name__ == '__main__':
    main()
