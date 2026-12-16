"""
onnx_predict.py: score a Stage 4 ONNX model on gold and measure its speed and memory.
Needs only onnxruntime + tokenizers (no torch).

    venv/bin/python eval/onnx_predict.py models/stage4/<name> [--name <config>] [--file model.int8.onnx]
    venv/bin/python -m eval.evaluate --model none --split test --external <config>=data/gold/preds_<config>_raw.csv

Input text gets the same light normalisation as the training rows (lowercase,
single spaces); emoji and Devanagari are passed through (the training text had
neither: Stage 3.5 decides on augmentation vs a serving normaliser).

Speed and memory are measured in a fresh child process that loads only the
model and tokenizer, on 2,000 comments from the training validation split (the
budget unit: <= 30 s per 2,000 comments, <= 2 GB RAM), batches of 32 sorted by
length, after one warm-up batch, with 2 threads (the deployment target is a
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


def normalise(text):
    return ' '.join(str(text).lower().split())


class OnnxModel:
    def __init__(self, model_dir, file, threads):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        meta = json.loads((model_dir / 'onnx_meta.json').read_text())
        assert meta['labels'] == LABELS, meta
        self.max_len = meta['max_length']
        self.tok = Tokenizer.from_file(str(model_dir / 'tokenizer.json'))
        self.tok.enable_truncation(self.max_len)
        self.tok.enable_padding()
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(str(model_dir / file), so, providers=['CPUExecutionProvider'])

    def proba(self, texts, bs=32):
        texts = [normalise(t) for t in texts]
        order = np.argsort([len(t) for t in texts])
        out = np.zeros((len(texts), 3), dtype=np.float32)
        for i in range(0, len(texts), bs):
            idx = order[i : i + bs]
            enc = self.tok.encode_batch([texts[j] for j in idx])
            ids = np.array([e.ids for e in enc], dtype=np.int64)
            mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
            logits = self.sess.run(['logits'], {'input_ids': ids, 'attention_mask': mask})[0]
            e = np.exp(logits - logits.max(1, keepdims=True))
            out[idx] = e / e.sum(1, keepdims=True)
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
    ap.add_argument('--file', default='model.int8.onnx')
    ap.add_argument('--bench-texts', default=str(ROOT / 'data/train/stage4_new_include_f1.csv'))
    ap.add_argument('--_child', nargs=2, metavar=('THREADS', 'TEXTS_JSON'), help=argparse.SUPPRESS)
    args = ap.parse_args()
    model_dir = Path(args.model_dir)
    if args._child:
        return bench_child(model_dir, args.file, int(args._child[0]), args._child[1])

    name = args.name or model_dir.name
    rows = [json.loads(line) for line in GOLD.open()]
    m = OnnxModel(model_dir, args.file, threads=4)
    proba = m.proba([r['text'] for r in rows])
    out = ROOT / 'data' / 'gold' / f'preds_{name}_raw.csv'
    with out.open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['item_id', 'p_negative', 'p_neutral', 'p_positive'])
        for r, p in zip(rows, proba):
            w.writerow([r['item_id'], *[f'{x:.4f}' for x in p]])

    # 2,000 validation comments (training data, not gold) for the speed/RAM budget
    val = [r['text'] for r in csv.DictReader(open(args.bench_texts)) if r['split'] == 'val']
    rng = np.random.default_rng(0)
    sample = [val[i] for i in rng.choice(len(val), size=min(2000, len(val)), replace=False)]
    tmp = Path('/tmp' if sys.platform != 'darwin' else '/private/tmp') / f'bench_{name}.json'
    tmp.write_text(json.dumps(sample))
    bench = []
    for threads in (2, 4):
        res = subprocess.run(
            [
                sys.executable,
                __file__,
                str(model_dir),
                '--file',
                args.file,
                '--_child',
                str(threads),
                str(tmp),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        bench.append(json.loads(res.stdout.strip().splitlines()[-1]))
    tmp.unlink()
    two = bench[0]
    meta = {
        'latency_ms_per_1k': two['ms_per_1k'],
        'latency_note': (
            f"onnxruntime {args.file}, {two['n']} training-val comments, batch 32 length-sorted, "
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
