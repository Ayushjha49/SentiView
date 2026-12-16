"""
build_trainset.py: the Stage 4 fine-tuning set from the Stage 2b relabels.

    venv/bin/python scripts/train/build_trainset.py [--labels new|old]
        [--synthetic include|exclude] [--frac 1.0] [--seed 42]

Rows (all from the relabelling scope, data/relabel/scope_v1.csv)
  - in-session labels (Romanized Nepali / NE-EN mix / Hinglish), self_labels.jsonl
  - API labels at confidence >= 0.9 (English and unclear rows), api_labels.jsonl
  - the hard-English sample (low-confidence API rows relabelled in-session),
    hard_en_labels.jsonl; these replace the API label for the same row
Labels "mixed" and "skip" are dropped (three classes; a mixed class is decided
in Stage 4.5). --labels old keeps the same rows but uses the original CSV label,
for the old-vs-new comparison.

Language per row: the in-session annotator's tag for in-session and
hard-English rows; "en" for API rows (the router sent only English or unclear
rows there; the API annotator's own tag is unreliable, see RELABEL_PLAN.md).

Validation split (for early stopping and thresholds): 10 % of the rows,
stratified by language x label, seeded. It comes from training data only;
gold comments were removed from the scope and this script re-checks that no
row's normalised text equals a gold comment's.

Outputs
  data/train/stage4_<labels>_<synthetic>_f<frac>.csv  (gitignored: has text)
      text, label, lang, split, source, ref, origin
  reports/trainset_<same name>.json                    (committed: counts only)
"""

import argparse
import csv
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts' / 'relabel'))
from api_annotate import KEEP_CONFIDENCE, production_labels  # noqa: E402
from common import RELABEL, gold_rows, read_jsonl, scope_rows, text_of  # noqa: E402

OUT_DIR = ROOT / 'data' / 'train'
SYNTH = ROOT / 'reports' / 'synthetic_flags_v1.csv'
CLASSES = ['negative', 'neutral', 'positive']
VAL_SHARE = 0.10


def norm(text):
    import re

    return ' '.join(re.sub(r'[^\w]+', ' ', str(text).lower()).split())


def collect():
    """{(source, ref): {label, lang, origin}}; later origins override earlier ones."""
    rows = {}
    for k, v in production_labels().items():
        if v['confidence'] >= KEEP_CONFIDENCE:
            rows[k] = {'label': v['sentiment'], 'lang': 'en', 'origin': 'api'}
    for r in read_jsonl(RELABEL / 'self_labels.jsonl'):
        rows[(r['source'], str(r['ref']))] = {'label': r['sentiment'], 'lang': r['lang'], 'origin': 'self'}
    for r in read_jsonl(RELABEL / 'hard_en_labels.jsonl'):
        rows[(r['source'], str(r['ref']))] = {'label': r['sentiment'], 'lang': r['lang'], 'origin': 'hard_en'}
    return rows


def stratified_take(keys, strata_of, share, rng):
    """Pick round(share * n) keys per stratum (at least 1 when the stratum has 2+ rows)."""
    groups = defaultdict(list)
    for k in keys:
        groups[strata_of(k)].append(k)
    out = set()
    for s in sorted(groups):
        g = sorted(groups[s])
        rng.shuffle(g)
        n = round(share * len(g))
        if n == 0 and len(g) >= 2 and share < 1:
            n = 1
        out.update(g[:n])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--labels', choices=['new', 'old'], default='new')
    ap.add_argument('--synthetic', choices=['include', 'exclude'], default='include')
    ap.add_argument(
        '--frac', type=float, default=1.0, help='stratified share of the training part (learning curve)'
    )
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()

    scope = {(r['source'], r['ref']): r for r in scope_rows('self') + scope_rows('api')}
    rows = collect()
    dropped = Counter()
    for k in list(rows):
        if rows[k]['label'] not in CLASSES:
            dropped[f"label_{rows[k]['label']}"] += 1
            del rows[k]
    if args.labels == 'old':
        for k in list(rows):
            old = scope.get(k, {}).get('old_label', '')
            if old in CLASSES:
                rows[k]['label'] = old
            else:  # fetched comments have no old label
                dropped['no_old_label'] += 1
                del rows[k]
    synthetic = {r['row'] for r in csv.DictReader(SYNTH.open())}
    n_synth = sum(1 for (src, ref) in rows if src == 'train' and ref in synthetic)
    if args.synthetic == 'exclude':
        for k in [k for k in rows if k[0] == 'train' and k[1] in synthetic]:
            del rows[k]
        dropped['synthetic'] = n_synth

    texts = {k: text_of(*k) for k in rows}
    gold_norm = {norm(g['text']) for g in gold_rows().values()}
    overlap = [k for k, t in texts.items() if norm(t) in gold_norm]
    assert not overlap, f'{len(overlap)} rows match a gold comment'

    rng = random.Random(args.seed)
    strata = lambda k: (rows[k]['lang'], rows[k]['label'])  # noqa: E731
    val = stratified_take(rows, strata, VAL_SHARE, rng)
    train = set(rows) - val
    if args.frac < 1:
        train = stratified_take(train, strata, args.frac, random.Random(args.seed + 1))
    assert not (train & val)

    name = f'stage4_{args.labels}_{args.synthetic}_f{args.frac:g}'
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f'{name}.csv'
    keys = sorted(train) + sorted(val)
    with out.open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['text', 'label', 'lang', 'split', 'source', 'ref', 'origin'])
        for k in keys:
            r = rows[k]
            w.writerow(
                [
                    ' '.join(texts[k].split()),
                    r['label'],
                    r['lang'],
                    'val' if k in val else 'train',
                    k[0],
                    k[1],
                    r['origin'],
                ]
            )

    def dist(ks):
        by_lang = defaultdict(Counter)
        for k in ks:
            by_lang[rows[k]['lang']][rows[k]['label']] += 1
            by_lang['ALL'][rows[k]['label']] += 1
        return {
            lang: {
                'n': sum(c.values()),
                **{lab: f'{c[lab]} ({c[lab] / sum(c.values()):.0%})' for lab in CLASSES},
            }
            for lang, c in sorted(by_lang.items())
        }

    summary = {
        'name': name,
        'args': vars(args),
        'rows': len(keys),
        'train': len(train),
        'val': len(val),
        'origin': dict(Counter(rows[k]['origin'] for k in keys)),
        'synthetic_flagged_rows_in_set_before_filter': n_synth,
        'dropped': dict(dropped),
        'label_by_lang_train': dist(train),
        'label_by_lang_val': dist(val),
        'min_class_share_train': round(
            min(Counter(rows[k]['label'] for k in train)[c] for c in CLASSES) / len(train), 3
        ),
    }
    (ROOT / 'reports' / f'trainset_{name}.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(f'{out.relative_to(ROOT)}: {len(train):,} train + {len(val):,} val')
    print(f"origin {summary['origin']}; dropped {dict(dropped)}")
    print(f"{'lang':10s} {'n':>7s}  " + '  '.join(f'{c:>14s}' for c in CLASSES))
    for lang, d in summary['label_by_lang_train'].items():
        print(f"{lang:10s} {d['n']:7d}  " + '  '.join(f'{d[c]:>14s}' for c in CLASSES))


if __name__ == '__main__':
    main()
