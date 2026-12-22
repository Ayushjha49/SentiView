"""
muril_v2_gold.py: MuRIL v2 (trained with the relabelled SemEval Hinglish tweets) against
MuRIL v1 (the app's default), each as served (serve_file in its onnx_meta.json).

    venv/bin/python -m eval.muril_v2_gold [--boot 1000] [--no-bench]
    venv/bin/python -m eval.muril_v2_gold --old muril_v2 --new muril_v4 \
        --new-val data/train/stage4_new_include_semeval_v3_f1.csv --rule v3   # v4 vs v2

The defaults compare v2 (new) with v1 (old); --old/--new/--new-val run the same comparison for
any two model folders, the new model's agreement being measured on its own held-out val split.

  1. Quantization check on v2's OWN validation split (data/train/stage4_new_include_semeval_f1.csv,
     split=val, held out from v2's training): label agreement of the served file with v2 fp32,
     overall and per language. scripts/train/quant_check.py uses v1's validation split, most of
     which is in v2's training split, so its agreement can look better than on unseen text.
  2. Gold-dev and gold-test, both models through the server's code (backend/src/onnx_model.py,
     current cleaning, batch 1): primary macro-F1 with 95 % CI, per-language macro-F1 with CI,
     paired bootstrap v2 - v1 for the primary metric and for each language. Gold also gives
     agreement of v2's served file with v2 fp32 (reported, not used to choose anything).
  3. Speed and peak RAM: both served files benchmarked interleaved (2,000 training-val comments,
     fresh process, 2 threads, median of 3 rounds), as in eval/stage4_gold.py.

Decision rule, fixed before the gold numbers were read: switch to v2 only if hi_rom improves
(paired CI of v2 - v1 on hi_rom above 0 on gold-dev, or P(v2 better) >= 0.9 with gold-test
pointing the same way) and no other language clearly drops (no paired CI entirely below 0,
on dev or test).

v3 vs v2 (--rule v3), fixed on 2026-12-22 before the v3 gold numbers were read: switch to v3
only if (a) on gold-test P(v3 better on the primary metric) >= 0.9 and gold-dev points the same
way (diff > 0), (b) no language has a paired CI entirely below 0, on dev or test, and (c) the
served file agrees >= 97 % with v3 fp32 on v3's held-out val and is within 10 % of v2 on speed
and peak RAM. Otherwise keep v2.

Output (no comment text): reports/muril_<new>_vs_<old>_<date>.json
Predictions: data/gold/preds_s4_<model>_serve_*.csv (gitignored)
"""

import argparse
import csv
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np

from eval.evaluate import LATIN_GROUPS, PRIMARY_GROUPS, ROOT, evaluate, load_gold, macro_f1
from eval.onnx_predict import bench_sample, run_bench
from eval.paired import paired_diff
from eval.stage4_gold import lang_ci

sys.path.insert(0, str(ROOT / 'backend'))
from src.onnx_model import LABELS, OnnxSentimentModel

V2_DATA = ROOT / 'data' / 'train' / 'stage4_new_include_semeval_f1.csv'


def short(d):
    """Model folder -> short name: muril -> v1, muril_v4 -> v4."""
    return d.rsplit('_', 1)[1] if '_' in d else 'v1'


def serve_file(d):
    return json.loads((ROOT / 'models' / 'stage4' / d / 'onnx_meta.json').read_text())['serve_file']


def labels(d, f, texts):
    p = OnnxSentimentModel(ROOT / 'models' / 'stage4' / d, threads=4, model_file=f).proba(texts)
    return np.array(LABELS)[p.argmax(1)], p


def own_val_agreement(d, f, data=V2_DATA):
    rows = [r for r in csv.DictReader(open(data)) if r['split'] == 'val']
    texts = [r['text'] for r in rows]
    lang = np.array([r['lang'] for r in rows])
    y = np.array([r['label'] for r in rows])
    ref, _ = labels(d, 'model.onnx', texts)
    q, _ = labels(d, f, texts)
    groups = ['en', 'ne_rom', 'ne_en_mix', 'hi_rom']
    return {
        'data': f'{data.name}, split=val ({len(rows)} rows, held out from {d} training)',
        'file': f,
        'agreement': round(float((q == ref).mean()), 4),
        'agreement_per_lang': {g: round(float((q[lang == g] == ref[lang == g]).mean()), 4) for g in groups},
        'val_macro_f1_fp32': {
            'all': round(macro_f1(y, ref), 4),
            **{g: round(macro_f1(y[lang == g], ref[lang == g]), 4) for g in groups},
        },
        'val_macro_f1_served': {
            'all': round(macro_f1(y, q), 4),
            **{g: round(macro_f1(y[lang == g], q[lang == g]), 4) for g in groups},
        },
    }


def raw_preds(name, d, f, rows):
    path = ROOT / 'data' / 'gold' / f'preds_{name}_raw.csv'
    _, p = labels(d, f, [r['text'] for r in rows])
    with path.open('w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['item_id', 'p_negative', 'p_neutral', 'p_positive'])
        for r, x in zip(rows, p):
            w.writerow([r['item_id'], *[f'{v:.4f}' for v in x]])
    return path


def bench(files, rounds=3):
    sample = bench_sample()
    runs = {k: [] for k in files}
    for _ in range(rounds):
        for k, (d, f) in files.items():
            runs[k].append(run_bench(ROOT / 'models' / 'stage4' / d, f, sample, f'cmp_{k}', threads=(2,))[0])
            print(k, runs[k][-1], flush=True)
    return {
        k: {
            'file': f'{files[k][0]}/{files[k][1]}',
            'seconds_per_2000_runs': [r['seconds'] for r in rs],
            'seconds_per_2000': float(np.median([r['seconds'] for r in rs])),
            'peak_rss_mb': int(max(r['peak_rss_mb'] for r in rs)),
            'load_seconds': float(np.median([r['load_seconds'] for r in rs])),
        }
        for k, rs in runs.items()
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--boot', type=int, default=1000)
    ap.add_argument('--no-bench', action='store_true')
    ap.add_argument('--old', default='muril', help='baseline model folder under models/stage4')
    ap.add_argument('--new', default='muril_v2', help='candidate model folder under models/stage4')
    ap.add_argument('--rule', default='v2', choices=['v2', 'v3'], help='decision rule from this docstring')
    ap.add_argument('--new-val', default=str(V2_DATA), help="the candidate's trainset (its val split)")
    args = ap.parse_args()
    A, B = short(args.old), short(args.new)
    models = {A: args.old, B: args.new}
    serve = {k: serve_file(d) for k, d in models.items()}
    print('serve files:', serve, flush=True)

    out = {
        'date': dt.date.today().isoformat(),
        'serve_files': {k: f'{models[k]}/{f}' for k, f in serve.items()},
        'primary_definition': 'mean macro-F1 over ' + ', '.join(PRIMARY_GROUPS),
        'decision_rule': (
            __doc__.split('Decision rule, fixed before the gold numbers were read: ')[1].split(
                '\n\nv3 vs v2'
            )[0]
            if args.rule == 'v2'
            else __doc__.split('v3 vs v2 (--rule v3), ')[1].split('\n\nOutput')[0]
        ).replace('\n', ' '),
    }
    out[f'{B}_quant_on_own_val'] = own_val_agreement(args.new, serve[B], Path(args.new_val))
    print(f'{B} own-val agreement:', out[f'{B}_quant_on_own_val'], flush=True)

    all_rows = load_gold('all')
    na, nb, nf = f's4_{args.old}_serve', f's4_{args.new}_serve', f's4_{args.new}_fp32'
    configs = {
        na: raw_preds(na, args.old, serve[A], all_rows),
        nb: raw_preds(nb, args.new, serve[B], all_rows),
        nf: raw_preds(nf, args.new, 'model.onnx', all_rows),
    }

    for split in ('dev', 'test'):
        rows = load_gold(split)
        res, preds = {}, {}
        keep = np.array([x['sentiment'] != 'mixed' and x['lang'] in LATIN_GROUPS for x in rows])
        y = np.array([x['sentiment'] for x in rows])[keep]
        lang = np.array([x['lang'] for x in rows])[keep]
        for name, path in configs.items():
            r = evaluate(name, rows, {}, args.boot, str(path), f'_{split}')
            pr = {
                p['item_id']: p['pred']
                for p in csv.DictReader(open(ROOT / 'data' / 'gold' / f'preds_{name}_{split}.csv'))
            }
            preds[name] = np.array([pr[x['item_id']] for x in rows])[keep]
            res[name] = {
                'primary': r['primary_metric']['value'],
                'primary_ci': r['bootstrap_95ci']['primary_macro_f1'],
                'overall_latin_macro_f1': r['overall_latin']['macro_f1'],
                'accuracy': r['overall_latin']['accuracy'],
                'per_lang': {g: r['per_language'][g]['macro_f1'] for g in PRIMARY_GROUPS},
                'per_lang_ci': lang_ci(y, preds[name], lang, args.boot),
                'n_per_lang': {g: r['per_language'][g]['n'] for g in PRIMARY_GROUPS},
                'devanagari_macro_f1': r['devanagari']['macro_f1'],
                'pred_share': {lab: round(float((preds[name] == lab).mean()), 3) for lab in LABELS},
            }
        pa, pb = preds[na], preds[nb]
        paired = {'primary': paired_diff(y, lang, pa, pb, 2000)}
        for g in ('hi_rom', 'ne_rom', 'ne_en_mix', 'en'):

            def one(yy, pp, ll, g=g):
                return macro_f1(yy[ll == g], pp[ll == g])

            paired[g] = paired_diff(y, lang, pa, pb, 2000, metric=one)
        F = preds[nf]
        out[f'gold_{split}'] = {
            'n_latin_scored': int(len(y)),
            'configs': res,
            f'paired_{B}_minus_{A}': paired,
            f'changed_labels_{B}_vs_{A}': {
                g: int((pa[lang == g] != pb[lang == g]).sum()) for g in PRIMARY_GROUPS
            },
            f'{B}_served_agreement_with_{B}_fp32': round(float((pb == F).mean()), 4),
        }
        print(f'\n## gold-{split} (n={len(y)})')
        for n, r in res.items():
            pl = r['per_lang']
            print(
                f"{n:20s} {r['primary']:.3f} [{r['primary_ci'][0]:.3f}, {r['primary_ci'][1]:.3f}]  "
                + '  '.join(f'{g} {pl[g]:.3f}' for g in PRIMARY_GROUPS)
            )
        for k, v in paired.items():
            print(
                f"{B}-{A} {k:10s} {v['diff']:+.3f} [{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}] P={v['p_b_better']:.2f}"
            )

    if not args.no_bench:
        out['bench'] = bench({k: (models[k], serve[k]) for k in models})
        out['bench_note'] = (
            '2,000 training-val comments, batch 1, fresh process, 2 threads, Apple M2, '
            'median of 3 interleaved rounds'
        )
    path = ROOT / 'reports' / f'muril_{B}_vs_{A}_{out["date"]}.json'
    path.write_text(json.dumps(out, indent=2) + '\n')
    print(f'-> {path.relative_to(ROOT)}')


if __name__ == '__main__':
    main()
