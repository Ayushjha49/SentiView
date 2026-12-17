"""
onnx_predict.py: score a Stage 4 ONNX model on gold and measure its speed and memory.
Needs only onnxruntime + tokenizers (no torch).

    venv/bin/python eval/onnx_predict.py models/stage4/<name> [--name <config>] [--file model.<variant>.onnx]
    venv/bin/python -m eval.evaluate --model none --split test --external <config>=data/gold/preds_<config>_raw.csv

Inference is backend/src/onnx_model.py, the same code the server uses (text
normalisation, tokenizer with its own pad token, truncation, batch size 1), so
gold scores match what users get. Text gets the same light normalisation as the
training rows (lowercase, single spaces); emoji and Devanagari are passed through
(the training text had neither: Stage 3.5 decides on augmentation vs a serving
normaliser).

Speed and memory are measured in a fresh child process that loads only the
model and tokenizer, on 2,000 comments from the training validation split (the
budget unit: <= 30 s per 2,000 comments, <= 2 GB RAM), one comment at a time as
on the server, after a warm-up of 32 comments, with 2 threads (the deployment target is a
2-CPU container) and 4 threads.

Outputs (no text)
  data/gold/preds_<config>_raw.csv        item_id, p_negative, p_neutral, p_positive
  data/gold/preds_<config>_raw.csv.json   latency_ms_per_1k, latency_note, bench details
"""

import argparse
import csv
import json
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
GOLD = ROOT / 'data' / 'gold' / 'gold_v1.jsonl'
LABELS = ['negative', 'neutral', 'positive']


sys.path.insert(0, str(ROOT / 'backend'))
from src.onnx_model import OnnxSentimentModel  # noqa: E402  (shared with the server)


def OnnxModel(model_dir, file, threads):
    """The server's model class (batch size 1); `file` picks model.int8.onnx or model.onnx."""
    return OnnxSentimentModel(Path(model_dir), threads=threads, model_file=file)


BENCH_TEXTS = ROOT / 'data/train/stage4_new_include_f1.csv'


def bench_sample(bench_texts=BENCH_TEXTS, n=2000):
    """The fixed sample of 2,000 training-validation comments used for every speed/RAM benchmark."""
    val = [r['text'] for r in csv.DictReader(open(bench_texts)) if r['split'] == 'val']
    rng = np.random.default_rng(0)
    return [val[i] for i in rng.choice(len(val), size=min(n, len(val)), replace=False)]


def run_bench(model_dir, file, sample, name, threads=(2, 4)):
    """bench_child in a fresh process for each thread count; returns its results."""
    tmp = Path('/tmp' if sys.platform != 'darwin' else '/private/tmp') / f'bench_{name}.json'
    tmp.write_text(json.dumps(sample))
    out = []
    try:
        for t in threads:
            res = subprocess.run(
                [sys.executable, __file__, str(model_dir), '--file', file, '--_child', str(t), str(tmp)],
                capture_output=True,
                text=True,
                check=True,
            )
            out.append(json.loads(res.stdout.strip().splitlines()[-1]))
    finally:
        tmp.unlink(missing_ok=True)
    return out


def bench_child(model_dir, file, threads, texts_path):
    """Runs in a fresh process: load, warm up, time 2,000 comments, report peak RSS."""
    texts = json.loads(Path(texts_path).read_text())
    t0 = time.perf_counter()
    m = OnnxModel(Path(model_dir), file, threads)
    load_s = time.perf_counter() - t0
    m.proba(texts[:32])
    t0 = time.perf_counter()
    m.proba(texts)
    secs = time.perf_counter() - t0
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_mb = rss / 2**20 if sys.platform == 'darwin' else rss / 2**10  # bytes on macOS, KiB on Linux
    print(
        json.dumps(
            {
                'threads': threads,
                'n': len(texts),
                'seconds': round(secs, 2),
                'ms_per_1k': round(secs / len(texts) * 1e6),
                'load_seconds': round(load_s, 2),
                'peak_rss_mb': round(rss_mb),
            }
        )
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('model_dir')
    ap.add_argument('--name', help='config name for the outputs (default: folder name)')
    ap.add_argument('--file', default=None, help="model file (default: the folder's serve_file, as served)")
    ap.add_argument('--bench-texts', default=str(BENCH_TEXTS))
    ap.add_argument('--_child', nargs=2, metavar=('THREADS', 'TEXTS_JSON'), help=argparse.SUPPRESS)
    args = ap.parse_args()
    model_dir = Path(args.model_dir)
    if args._child:
        return bench_child(model_dir, args.file, int(args._child[0]), args._child[1])

    name = args.name or model_dir.name
    rows = [json.loads(line) for line in GOLD.open()]
    m = OnnxModel(model_dir, args.file, threads=4)
    args.file = m.file  # the file actually loaded (serve_file when --file is not given)
    proba = m.proba([r['text'] for r in rows])
    out = ROOT / 'data' / 'gold' / f'preds_{name}_raw.csv'
    with out.open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['item_id', 'p_negative', 'p_neutral', 'p_positive'])
        for r, p in zip(rows, proba):
            w.writerow([r['item_id'], *[f'{x:.4f}' for x in p]])

    # 2,000 validation comments (training data, not gold) for the speed/RAM budget
    bench = run_bench(model_dir, args.file, bench_sample(args.bench_texts), name, threads=(2, 4))
    two = bench[0]
    meta = {
        'latency_ms_per_1k': two['ms_per_1k'],
        'latency_note': (
            f"onnxruntime {args.file}, {two['n']} training-val comments, batch 1 (as served), "
            f"after warm-up, 2 threads, Apple M2; 4 threads: {bench[1]['ms_per_1k']} ms/1k; "
            f"peak RSS {two['peak_rss_mb']} MB (fresh process)"
        ),
        'bench': bench,
        'budget': {
            'seconds_per_2000_at_2_threads': round(two['ms_per_1k'] * 2 / 1000, 1),
            'limit_s': 30,
            'peak_rss_mb': two['peak_rss_mb'],
            'limit_mb': 2048,
        },
        'model_file_mb': round((model_dir / args.file).stat().st_size / 2**20, 1),
    }
    Path(str(out) + '.json').write_text(json.dumps(meta, indent=2) + '\n')
    print(f'{out.relative_to(ROOT)}')
    print(json.dumps(meta['budget']), json.dumps(bench))


if __name__ == '__main__':
    main()
