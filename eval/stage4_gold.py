"""
stage4_gold.py: score the Stage 4 ONNX files on gold-dev and gold-test next to the
app's current default (v1 ensemble), with speed and memory from the same benchmark.

    venv/bin/python -m eval.stage4_gold [--boot 1000]

Which files: for each model in models/stage4/{minilm,xlmr,muril}, read
reports/stage4_quant_<model>.json (scripts/train/quant_check.py, training
validation split only) and take
  - model.onnx (fp32, the reference),
  - model.int8.onnx (the original export, to show what its quantization cost),
  - every file that passes the accuracy test there: agreement with fp32 >= 0.97
    and val macro-F1 no more than 0.005 below fp32 (budget not required, so that
    accurate files over the speed budget are still visible).
Gold is not used to choose among them; gold-dev is reported for choosing a
model, gold-test is the final number.

Inference: backend/src/onnx_model.py (the server's code: tokenizer's own pad
token, normalisation, truncation, batch 1). Speed and RAM: the 2-thread
benchmark from the quant report (2,000 training-val comments, fresh process,
Apple M2); for v1, eval/bench_v1.py on the same 2,000 comments. The per-model
picks (quant report `chosen`, else `best_over_speed_budget`) and v1 are then
re-measured together, interleaved, 3 rounds at 2 threads (median) and once at 4
threads, because one-off timings on the fanless M2 drifted by up to 20 % over a
long session; these are the headline speed numbers (`final_bench`).

Outputs (no comment text)
  reports/stage4_gold_<split>_<date>.json   all metrics, per-language CIs, paired tests
  data/gold/preds_s4_<model>_<variant>_raw.csv (gitignored)
"""

import argparse
import csv
import datetime as dt
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from eval.evaluate import (
    LATIN_GROUPS,
    PRIMARY_GROUPS,
    ROOT,
    evaluate,
    load_gold,
    macro_f1,
)
from eval.onnx_predict import bench_sample, run_bench
from eval.paired import paired_diff

sys.path.insert(0, str(ROOT / 'backend'))
from src.onnx_model import OnnxSentimentModel

MODELS = ['minilm', 'xlmr', 'muril']
MIN_AGREE, MAX_F1_DROP = 0.97, 0.005


def variant(f):
    return 'fp32' if f == 'model.onnx' else f[len('model.') : -len('.onnx')]


def files_for(m):
    q = json.loads((ROOT / 'reports' / f'stage4_quant_{m}.json').read_text())
    fp32 = q['files']['model.onnx']['val_macro_f1']
    out = ['model.onnx', 'model.int8.onnx']
    for f, r in q['files'].items():
        if (
            f not in out
            and 'error' not in r
            and r['agreement'] >= MIN_AGREE
            and r['val_macro_f1'] >= fp32 - MAX_F1_DROP
        ):
            out.append(f)
    return q, out


def gold_preds(m, f, rows):
    name = f's4_{m}_{variant(f)}'
    path = ROOT / 'data' / 'gold' / f'preds_{name}_raw.csv'
    if not path.exists():
        p = OnnxSentimentModel(ROOT / 'models' / 'stage4' / m, threads=4, model_file=f).proba(
            [r['text'] for r in rows]
        )
        with path.open('w', newline='') as fh:
            w = csv.writer(fh)
            w.writerow(['item_id', 'p_negative', 'p_neutral', 'p_positive'])
            for r, x in zip(rows, p):
                w.writerow([r['item_id'], *[f'{v:.4f}' for v in x]])
    return name, path


def lang_ci(y, yhat, lang, n_boot, seed=0):
    """95% bootstrap CI of macro-F1 within each primary language group."""
    rng = np.random.default_rng(seed)
    out = {}
    for g in PRIMARY_GROUPS:
        ix = np.where(lang == g)[0]
        vals = [macro_f1(y[s], yhat[s]) for s in (rng.choice(ix, len(ix)) for _ in range(n_boot))]
        out[g] = [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]
    return out


def bench_v1(threads):
    out = subprocess.run(
        [sys.executable, str(ROOT / 'eval' / 'bench_v1.py'), '--threads', str(threads)],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(out.stdout.strip().splitlines()[-1])


def final_bench(picks, rounds=3):
    """picks: {model: file}. Interleaved rounds at 2 threads (median), then one run at 4 threads."""
    sample = bench_sample()
    runs = {k: [] for k in [*picks, 'v1_ensemble']}
    for _ in range(rounds):
        for m, f in picks.items():
            runs[m].append(
                run_bench(ROOT / 'models' / 'stage4' / m, f, sample, f'final_{m}', threads=(2,))[0]
            )
        runs['v1_ensemble'].append(bench_v1(2))
    out = {}
    for k, rs in runs.items():
        four = (
            bench_v1(4)
            if k == 'v1_ensemble'
            else run_bench(ROOT / 'models' / 'stage4' / k, picks[k], sample, f'final_{k}', threads=(4,))[0]
        )
        out[k] = {
            'file': picks.get(k, 'backend/saved_*_models'),
            'seconds_per_2000_runs': [r['seconds'] for r in rs],
            'seconds_per_2000': float(np.median([r['seconds'] for r in rs])),
            'peak_rss_mb': int(max(r['peak_rss_mb'] for r in rs)),
            'load_seconds': float(np.median([r['load_seconds'] for r in rs])),
            'seconds_per_2000_4_threads': four['seconds'],
        }
        print(k, out[k], flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--boot', type=int, default=1000)
    args = ap.parse_args()
    date = dt.date.today().isoformat()

    picks = {}
    for m in MODELS:
        q = json.loads((ROOT / 'reports' / f'stage4_quant_{m}.json').read_text())
        picks[m] = q.get('chosen') or q.get('best_over_speed_budget') or 'model.onnx'
    final = final_bench(picks)
    v1_bench = final['v1_ensemble']
    all_rows = load_gold('all')
    configs = {}  # name -> (external csv or None, speed/ram info)
    for m in MODELS:
        q, files = files_for(m)
        for f in files:
            name, path = gold_preds(m, f, all_rows)
            r = q['files'][f]
            configs[name] = (
                path,
                {
                    'model': m,
                    'file': f,
                    'file_mb': r['file_mb'],
                    'seconds_per_2000': r.get('seconds_per_2000'),
                    'peak_rss_mb': r.get('peak_rss_mb'),
                    'val_agreement_with_fp32': r['agreement'],
                    'val_macro_f1': r['val_macro_f1'],
                    'quant_choice': (
                        'chosen'
                        if f == q.get('chosen')
                        else 'best_over_speed_budget' if f == q.get('best_over_speed_budget') else None
                    ),
                },
            )
            meta = {
                'latency_ms_per_1k': r.get('seconds_per_2000', 0) * 500,
                'latency_note': '2 threads, see stage4_quant report',
            }
            Path(str(path) + '.json').write_text(json.dumps(meta) + '\n')
    configs['v1_ensemble'] = (
        None,
        {
            'model': 'v1 ensemble (app default)',
            'file': 'backend/saved_*_models',
            'file_mb': None,
            'seconds_per_2000': v1_bench['seconds_per_2000'],
            'peak_rss_mb': v1_bench['peak_rss_mb'],
        },
    )

    for split in ('dev', 'test'):
        rows = load_gold(split)
        cache, res, preds = {}, {}, {}
        for name, (path, info) in configs.items():
            r = evaluate(name, rows, cache, args.boot, str(path) if path else None, f'_{split}')
            keep = np.array([x['sentiment'] != 'mixed' and x['lang'] in LATIN_GROUPS for x in rows])
            pr = {
                p['item_id']: p['pred']
                for p in csv.DictReader(open(ROOT / 'data' / 'gold' / f'preds_{name}_{split}.csv'))
            }
            y = np.array([x['sentiment'] for x in rows])[keep]
            lang = np.array([x['lang'] for x in rows])[keep]
            yhat = np.array([pr[x['item_id']] for x in rows])[keep]
            preds[name] = yhat
            res[name] = {
                **info,
                'primary': r['primary_metric']['value'],
                'primary_ci': r['bootstrap_95ci']['primary_macro_f1'],
                'overall_latin_macro_f1': r['overall_latin']['macro_f1'],
                'accuracy': r['overall_latin']['accuracy'],
                'ece': r['overall_latin']['ece'],
                'per_lang': {g: r['per_language'][g]['macro_f1'] for g in PRIMARY_GROUPS},
                'per_lang_ci': lang_ci(y, yhat, lang, args.boot),
                'n_per_lang': {g: r['per_language'][g]['n'] for g in PRIMARY_GROUPS},
                'devanagari_macro_f1': r['devanagari']['macro_f1'],
            }
        # Paired tests: every Stage 4 file vs v1, and the top files of each model against each other.
        paired = {}
        for name in configs:
            if name != 'v1_ensemble':
                paired[f'{name} - v1_ensemble'] = paired_diff(
                    y, lang, preds['v1_ensemble'], preds[name], 2000
                )
        pick_names = {m: f's4_{m}_{variant(f)}' for m, f in picks.items()}
        for a, b in [('xlmr', 'muril'), ('minilm', 'muril'), ('minilm', 'xlmr')]:
            A, B = pick_names[a], pick_names[b]
            paired[f'{B} - {A}'] = paired_diff(y, lang, preds[A], preds[B], 2000)
            for g in ('ne_rom', 'ne_en_mix', 'hi_rom', 'en'):

                def one(yy, pp, ll, g=g):
                    return macro_f1(yy[ll == g], pp[ll == g])

                paired[f'{B} - {A} [{g}]'] = paired_diff(y, lang, preds[A], preds[B], 2000, metric=one)
        out = {
            'split': split,
            'date': date,
            'n_latin_scored': len(y),
            'primary_definition': 'mean macro-F1 over ' + ', '.join(PRIMARY_GROUPS),
            'speed_note': '2,000 training-val comments, batch 1, fresh process, 2 threads, Apple M2. '
            'configs[*].seconds_per_2000 / peak_rss_mb: one run each from the quant report; '
            'final_bench: picks and v1 re-measured together (median of 3 interleaved runs), use these as headline',
            'picks': {m: f's4_{m}_{variant(f)}' for m, f in picks.items()},
            'final_bench': final,
            'configs': res,
            'paired': paired,
        }
        path = ROOT / 'reports' / f'stage4_gold_{split}_{date}.json'
        path.write_text(json.dumps(out, indent=2) + '\n')
        print(f'\n## gold-{split} (n={len(y)}) -> {path.relative_to(ROOT)}')
        print('| config | primary [95% CI] | ne_rom | ne_en_mix | hi_rom | en | s/2000 | RSS MB | file MB |')
        print('|---|---|---|---|---|---|---|---|---|')
        for n, r in res.items():
            pl = r['per_lang']
            print(
                f"| {n} | {r['primary']:.3f} [{r['primary_ci'][0]:.3f}, {r['primary_ci'][1]:.3f}] | "
                + ' | '.join(f'{pl[g]:.3f}' for g in ('ne_rom', 'ne_en_mix', 'hi_rom', 'en'))
                + f" | {r['seconds_per_2000']} | {r['peak_rss_mb']} | {r['file_mb']} |"
            )
        for k, v in paired.items():
            print(
                f"{k}: {v['diff']:+.3f} [{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}] P(better)={v['p_b_better']:.2f}"
            )


if __name__ == '__main__':
    main()
