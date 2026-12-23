"""
bench_v1.py: speed and peak RAM of the old baseline (v1 ensemble: ML + BiLSTM, no longer served)
on the same 2,000 training-validation comments as eval/onnx_predict.py, in a fresh
process with 2 threads, so the Stage 4 models and the baseline are measured alike.

    venv/bin/python eval/bench_v1.py [--threads 2]

Prints one JSON line (no comment text).
"""

import argparse
import json
import os
import resource
import sys
import time
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--threads', type=int, default=2)
    args = ap.parse_args()
    t = str(args.threads)
    for var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
        os.environ[var] = t
    os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    sys.path.insert(0, str(root / 'backend'))
    import tensorflow as tf

    tf.config.threading.set_intra_op_parallelism_threads(args.threads)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    from legacy_predictor import LegacyPredictor

    from eval.onnx_predict import bench_sample

    texts = bench_sample()
    t0 = time.perf_counter()
    p = LegacyPredictor()
    p.load_ml()
    p.load_dl()
    load_s = time.perf_counter() - t0
    p.predict(texts[:32], mode='ensemble')
    t0 = time.perf_counter()
    p.predict(texts, mode='ensemble')
    secs = time.perf_counter() - t0
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_mb = rss / 2**20 if sys.platform == 'darwin' else rss / 2**10
    print(
        json.dumps(
            {
                'config': 'v1_ensemble',
                'threads': args.threads,
                'n': len(texts),
                'seconds': round(secs, 2),
                'ms_per_1k': round(secs / len(texts) * 1e6),
                'load_seconds': round(load_s, 2),
                'peak_rss_mb': round(rss_mb),
                'note': 'whole list in one predict() call (the app batches pages); ML and DL in parallel threads',
            }
        )
    )


if __name__ == '__main__':
    main()
