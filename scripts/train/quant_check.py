"""
quant_check.py: compare every ONNX file of a Stage 4 model with its fp32 model.onnx
on the TRAINING validation split (never gold), and pick the file to serve.

    venv/bin/python scripts/train/quant_check.py models/stage4/muril [--no-bench]

For each model*.onnx in the folder (fp32, the original int8 export and the
variants from scripts/train/quantize.py):
  - labels on all validation rows, with the server's code (backend/src/onnx_model.py,
    batch 1, 4 threads): agreement with fp32 overall and per language, val
    macro-F1 overall and per language, mean/max change in probabilities;
  - speed and peak RAM on the fixed 2,000-comment benchmark sample, in a fresh
    process with 2 threads (eval/onnx_predict.py run_bench).

Selection rule, fixed before any variant was measured:
  usable  = agreement with fp32 >= 0.97 on validation labels,
            val macro-F1 no more than 0.005 below fp32,
            and within budget (<= 30 s per 2,000 comments at 2 threads, <= 2,048 MB peak RSS).
            fp32 itself is usable if it is within budget.
  chosen  = the usable file with the lowest 2-thread latency; files within 5 % of the
            fastest count as tied, and among them the highest agreement wins, then the smaller file.
  fallback (added after the first benchmarks showed that no accurate MuRIL/XLM-R file
            reaches 30 s at 2 threads): if no file is usable, `best_over_speed_budget` is the
            file chosen by the same rule with the speed limit lifted (accuracy and RAM still apply).

Output: reports/stage4_quant_<model>.json (no comment text). With --write-meta the pick
(`chosen`, else `best_over_speed_budget`) is stored as serve_file in the folder's
onnx_meta.json, so the server loads it instead of model.int8.onnx. Probabilities and benchmark results are
cached under the scratch folder given by --cache (default /private/tmp/stage4_quant_cache).
"""

import argparse
import csv
import datetime as dt
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'backend'))
from eval.onnx_predict import BENCH_TEXTS, bench_sample, run_bench
from src.onnx_model import LABELS, OnnxSentimentModel

MIN_AGREE, MAX_F1_DROP, LIMIT_S, LIMIT_MB, TIE = 0.97, 0.005, 30.0, 2048, 0.05
LANGS = ['en', 'ne_rom', 'ne_en_mix', 'hi_rom']


def files_in(d: Path):
    fs = sorted(p.name for p in d.glob('model*.onnx'))
    return ['model.onnx'] + [f for f in fs if f != 'model.onnx']


def predict(d, f, texts, cache: Path, threads):
    path = cache / f'{d.name}__{f}.npy'
    if path.exists():
        return np.load(path), None
    t0 = time.perf_counter()
    p = OnnxSentimentModel(d, threads=threads, model_file=f).proba(texts)
    np.save(path, p)
    return p, round(time.perf_counter() - t0, 1)


def mf1(y, yhat):
    return round(float(f1_score(y, yhat, labels=LABELS, average='macro', zero_division=0)), 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('model_dir')
    ap.add_argument('--threads', type=int, default=4, help='threads for the validation predictions')
    ap.add_argument('--no-bench', action='store_true')
    ap.add_argument(
        '--write-meta', action='store_true', help="record the pick as serve_file in onnx_meta.json"
    )
    ap.add_argument('--cache', default='/private/tmp/stage4_quant_cache')
    args = ap.parse_args()
    d = Path(args.model_dir).resolve()
    cache = Path(args.cache)
    cache.mkdir(parents=True, exist_ok=True)

    rows = [r for r in csv.DictReader(open(BENCH_TEXTS)) if r['split'] == 'val']
    texts = [r['text'] for r in rows]
    y = np.array([r['label'] for r in rows])
    lang = np.array([r['lang'] for r in rows])
    sample = bench_sample()

    results, ref = {}, None
    for f in files_in(d):
        res = {'file_mb': round((d / f).stat().st_size / 2**20, 1)}
        try:
            p, secs = predict(d, f, texts, cache, args.threads)
        except Exception as e:  # e.g. an op with no kernel for this dtype on CPU
            res['error'] = f'{type(e).__name__}: {str(e)[:300]}'
            results[f] = res
            print(f'{f}: FAILED {res["error"]}', flush=True)
            continue
        pred = np.array(LABELS)[p.argmax(1)]
        if ref is None:
            ref, ref_pred = p, pred
        res.update(
            {
                'val_seconds_4_threads': secs,
                'agreement': round(float((pred == ref_pred).mean()), 4),
                'agreement_per_lang': {
                    g: round(float((pred[lang == g] == ref_pred[lang == g]).mean()), 4) for g in LANGS
                },
                'prob_abs_diff_mean': round(float(np.abs(p - ref).mean()), 4),
                'prob_abs_diff_max': round(float(np.abs(p - ref).max()), 4),
                'val_macro_f1': mf1(y, pred),
                'val_macro_f1_per_lang': {g: mf1(y[lang == g], pred[lang == g]) for g in LANGS},
                'pred_share': {lab: round(float((pred == lab).mean()), 3) for lab in LABELS},
            }
        )
        if not args.no_bench:
            bpath = cache / f'{d.name}__{f}__{int((d / f).stat().st_mtime)}.bench.json'
            if bpath.exists():
                b = json.loads(bpath.read_text())
            else:
                b = run_bench(d, f, sample, f'{d.name}_{f}', threads=(2,))[0]
                bpath.write_text(json.dumps(b))
            res['bench_2_threads'] = b
            res['seconds_per_2000'] = round(b['ms_per_1k'] * 2 / 1000, 1)
            res['peak_rss_mb'] = b['peak_rss_mb']
        results[f] = res
        print(
            f"{f:24s} agree {res['agreement']:.3f}  val F1 {res['val_macro_f1']:.4f}  "
            f"ne_rom {res['val_macro_f1_per_lang']['ne_rom']:.4f}  "
            f"{res.get('seconds_per_2000', '-')} s/2k  {res.get('peak_rss_mb', '-')} MB  {res['file_mb']} MB file",
            flush=True,
        )

    fp32_f1 = results['model.onnx']['val_macro_f1']
    for r in results.values():
        if 'error' in r or 'seconds_per_2000' not in r:
            r['usable'] = r['accurate_and_fits_ram'] = False
            continue
        r['usable'] = bool(
            r['agreement'] >= MIN_AGREE
            and r['val_macro_f1'] >= fp32_f1 - MAX_F1_DROP
            and r['seconds_per_2000'] <= LIMIT_S
            and r['peak_rss_mb'] <= LIMIT_MB
        )
        r['accurate_and_fits_ram'] = bool(
            r['agreement'] >= MIN_AGREE
            and r['val_macro_f1'] >= fp32_f1 - MAX_F1_DROP
            and r['peak_rss_mb'] <= LIMIT_MB
        )

    def pick(cands):
        if not cands:
            return None
        fastest = min(r['seconds_per_2000'] for r in cands.values())
        tied = [f for f, r in cands.items() if r['seconds_per_2000'] <= fastest * (1 + TIE)]
        return sorted(tied, key=lambda f: (-cands[f]['agreement'], cands[f]['file_mb']))[0]

    usable = {f: r for f, r in results.items() if r['usable']}
    chosen = pick(usable)
    over = None if usable else pick({f: r for f, r in results.items() if r.get('accurate_and_fits_ram')})

    out = {
        'model': d.name,
        'date': dt.date.today().isoformat(),
        'data': f'{BENCH_TEXTS.name}, split=val ({len(rows)} rows); gold not used',
        'rule': {
            'min_agreement_with_fp32': MIN_AGREE,
            'max_val_macro_f1_drop': MAX_F1_DROP,
            'budget': f'<= {LIMIT_S:.0f} s per 2,000 comments at 2 threads, <= {LIMIT_MB} MB peak RSS',
            'choice': f'lowest 2-thread latency among usable; within {TIE:.0%} = tie -> highest agreement, then smaller file',
        },
        'machine': 'Apple M2, 16 GB; inference batch 1 as served',
        'files': results,
        'usable': list(usable),
        'chosen': chosen,
        'best_over_speed_budget': over,
    }
    serve = chosen or over
    if serve and args.write_meta:  # the server loads this file (backend/src/onnx_model.py)
        meta_path = d / 'onnx_meta.json'
        meta = json.loads(meta_path.read_text())
        meta['serve_file'] = serve
        meta_path.write_text(json.dumps(meta, indent=2) + '\n')
        out['serve_file_written'] = serve
    path = ROOT / 'reports' / f'stage4_quant_{d.name}.json'
    path.write_text(json.dumps(out, indent=2) + '\n')
    print(
        f'usable: {list(usable)}\nchosen: {chosen}  best over speed budget: {over}\n-> {path.relative_to(ROOT)}'
    )


if __name__ == '__main__':
    main()
