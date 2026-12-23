"""
evaluate.py: score model configurations on the gold set (Stage 2.2, EV-06).

    venv/bin/python -m eval.evaluate --model all
    venv/bin/python -m eval.evaluate --model v1_ensemble --boot 1000

Gold set: data/gold/gold_v1.jsonl (text, gitignored), built by scripts/gold/finalize.py.

Primary metric: macro-F1 (negative/neutral/positive) computed separately for
Romanized Nepali, Nepali-English mix, Romanized Hindi/Hinglish and English,
then averaged with equal weight. Also reported:
  - overall = every Latin-script row (the four groups plus "other")
  - Devanagari rows (ne_dev, hi_dev) separately, with the share the app
    actually classifies (most are skipped as 'devanagari')
  - accuracy, per-class P/R/F1, per-language metrics, confusion matrix,
    stratified bootstrap 95% CI, top-label ECE, latency per 1k comments.
Rows with gold sentiment "mixed" are excluded from all metrics and reported
separately (the models have no mixed class).

Outputs (no comment text):
  reports/eval_<config>_<date>.json            metrics per configuration
  reports/eval_baselines_<date>.md             summary table (when --model all)
  data/gold/preds_<config>.csv                 per-item predictions (gitignored)
"""

import argparse
import csv
import datetime as dt
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'backend'))
sys.path.insert(0, str(ROOT / 'backend' / 'src'))

LABELS = ['negative', 'neutral', 'positive']
PRIMARY_GROUPS = ['ne_rom', 'ne_en_mix', 'hi_rom', 'en']
LATIN_GROUPS = PRIMARY_GROUPS + ['other']
DEV_GROUPS = ['ne_dev', 'hi_dev']
GOLD = ROOT / 'data' / 'gold' / 'gold_v1.jsonl'

CONFIGS = {
    'v0_ml': 'v0 ML ensemble (LR+SVM+XGB, v0 cleaner)',
    'v0_dl': 'v0 BiLSTM (v0 spam rule)',
    'v0_ensemble': 'v0 ensemble 0.3 ML + 0.7 DL, both fed ML-cleaned text (bug MC-01)',
    'v1_ml': 'Stage-1b ML ensemble (v1 stopwords)',
    'v1_dl': 'Stage-1b BiLSTM (same weights as v0, current spam rule)',
    'v1_ensemble': 'Stage-1b ensemble 0.3 ML + 0.7 DL, each with its own cleaner',
}


# ── Model runners ────────────────────────────────────────────────────────────
def _predictor(version):
    """LegacyPredictor (the old ML + BiLSTM, no longer served) pointed at the v0 or v1 ML
    artifacts (DL is shared)."""
    from legacy_predictor import LegacyPredictor

    from src.config import InferenceConfig, ModelFiles

    class Files(ModelFiles):
        pass

    if version == 'v0':
        d = ROOT / 'backend' / 'saved_ml_models' / 'v0'
        for attr, name in [
            ('TFIDF_WORD', 'tfidf_word.pkl'),
            ('TFIDF_CHAR', 'tfidf_char.pkl'),
            ('LABEL_ENCODER', 'label_encoder.pkl'),
            ('ML_ENSEMBLE', 'ml_ensemble.pkl'),
        ]:
            setattr(Files, attr, str(d / name))
    p = LegacyPredictor({'inference': InferenceConfig, 'files': Files})
    p.load_ml()
    p.load_dl()
    if version == 'v0':
        from legacy_v0 import V0_SPAM_RE, v0_ml_cleaner

        p._ml_cleaner = v0_ml_cleaner()  # v0 stopwords + v0 spam patterns
        p._dl_cleaner.spam_re = V0_SPAM_RE  # v0 used the spam regex pickled at training
    return p


def _dl_on_cleaned(p, cleaned):
    """BiLSTM on already-cleaned text (reproduces the v0 ensemble bug)."""
    from tensorflow.keras.preprocessing.sequence import pad_sequences

    seqs = p._dl_tokenizer.texts_to_sequences(cleaned)
    padded = pad_sequences(seqs, maxlen=p._dl_model.input_shape[1], padding='post', truncating='post')
    return p._align_proba(p._dl_model.predict(padded, batch_size=256, verbose=0), p._dl_le.classes_)


def make_runner(config, cache):
    version, kind = config.split('_')
    if version not in cache:
        cache[version] = _predictor(version)
    p = cache[version]
    if kind == 'ml':
        return p.predict_ml
    if kind == 'dl':
        return p.predict_dl
    if version == 'v1':
        return lambda texts: p.predict(texts, mode='ensemble')[0]

    def v0_ensemble(texts):
        cleaned = p._ml_cleaner.batch_clean(texts)
        ml = p._ml_model.predict_proba(p._tfidf.transform(cleaned))
        ml = p._align_proba(ml, p._ml_le.classes_)
        return p.cfg.ML_WEIGHT * ml + p.cfg.DL_WEIGHT * _dl_on_cleaned(p, cleaned)

    return v0_ensemble


# ── Metrics ──────────────────────────────────────────────────────────────────
def macro_f1(y, yhat):
    """Macro-F1 over the classes present in the gold rows ("other" has no negatives)."""
    if len(y) == 0:
        return None
    present = [lab for lab in LABELS if lab in set(y)]
    return float(f1_score(y, yhat, labels=present, average='macro', zero_division=0))


def ece(y, proba, bins=10):
    """Top-label expected calibration error (equal-width confidence bins)."""
    conf = proba.max(1)
    pred = np.array(LABELS)[proba.argmax(1)]
    correct = (pred == np.array(y)).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(total)


def block(y, yhat, proba):
    """Full metric block for one subset."""
    y, yhat = np.asarray(y), np.asarray(yhat)
    if len(y) == 0:
        return {'n': 0}
    p, r, f, s = precision_recall_fscore_support(y, yhat, labels=LABELS, zero_division=0)
    return {
        'n': int(len(y)),
        'accuracy': float((y == yhat).mean()),
        'macro_f1': macro_f1(y, yhat),
        'per_class': {
            lab: {'precision': float(p[i]), 'recall': float(r[i]), 'f1': float(f[i]), 'support': int(s[i])}
            for i, lab in enumerate(LABELS)
        },
        'confusion_matrix': {
            'labels': LABELS,
            'rows_gold_cols_pred': confusion_matrix(y, yhat, labels=LABELS).tolist(),
        },
        'ece': ece(y, proba),
    }


def primary(y, yhat, lang):
    vals = [macro_f1(y[lang == g], yhat[lang == g]) for g in PRIMARY_GROUPS]
    return float(np.mean(vals))


def bootstrap(y, yhat, lang, n_boot, seed=0):
    """Resample within each language group (keeps group sizes fixed)."""
    rng = np.random.default_rng(seed)
    idx_by_group = {g: np.where(lang == g)[0] for g in LATIN_GROUPS}
    prim, overall, acc = [], [], []
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(ix, len(ix), replace=True) for ix in idx_by_group.values()])
        yy, pp, ll = y[idx], yhat[idx], lang[idx]
        prim.append(primary(yy, pp, ll))
        overall.append(macro_f1(yy, pp))
        acc.append(float((yy == pp).mean()))

    def ci(v):
        return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]

    return {
        'n_boot': n_boot,
        'seed': seed,
        'primary_macro_f1': ci(prim),
        'overall_macro_f1': ci(overall),
        'overall_accuracy': ci(acc),
    }


def latency_per_1k(run, texts, repeats=3):
    """Median wall time of inference (cleaning included, models already loaded), scaled to 1k comments."""
    run(texts[:50])  # warm-up
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        run(texts)
        times.append(time.perf_counter() - t0)
    return float(np.median(times) / len(texts) * 1000 * 1000)


# ── Main ─────────────────────────────────────────────────────────────────────
SPLIT = ROOT / 'data' / 'gold' / 'gold_v1_split.csv'


def load_gold(split='all'):
    """Gold rows; split = all | dev | test (scripts/gold/split_gold.py). Tune on dev only."""
    if not GOLD.exists():
        sys.exit(f'{GOLD} not found: run scripts/gold/finalize.py first')
    rows = [json.loads(line) for line in GOLD.open()]
    if split == 'all':
        return rows
    keep = {r['item_id'] for r in csv.DictReader(SPLIT.open()) if r['split'] == split}
    return [r for r in rows if r['item_id'] in keep]


def external_runner(path, rows):
    """Probabilities computed elsewhere (e.g. a transformer in another environment).

    CSV columns: item_id, p_negative, p_neutral, p_positive. Optional sidecar
    <path>.json with {"latency_ms_per_1k": ..., "latency_note": ...}.
    """
    probs = {r['item_id']: [float(r['p_' + lab]) for lab in LABELS] for r in csv.DictReader(open(path))}
    missing = [r['item_id'] for r in rows if r['item_id'] not in probs]
    if missing:
        sys.exit(f'{path}: {len(missing)} gold items missing, e.g. {missing[:3]}')
    side = Path(str(path) + '.json')
    meta = json.loads(side.read_text()) if side.exists() else {}
    arr = np.array([probs[r['item_id']] for r in rows])
    return (lambda texts: arr[: len(texts)]), meta


def evaluate(config, rows, cache, n_boot, external=None, tag=''):
    from src.preprocess import TextCleaner, skip_reason

    meta = None
    if external:
        run, meta = external_runner(external, rows)
    else:
        run = make_runner(config, cache)
    texts = [r['text'] for r in rows]
    proba = np.asarray(run(texts))
    pred = np.array(LABELS)[proba.argmax(1)]

    base = TextCleaner()
    skip = np.array([skip_reason(t, base) or '' for t in texts])
    gold = np.array([r['sentiment'] for r in rows])
    lang = np.array([r['lang'] for r in rows])
    scored = gold != 'mixed'

    lat = scored & np.isin(lang, LATIN_GROUPS)
    y, yhat, pr, lg = gold[lat], pred[lat], proba[lat], lang[lat]

    res = {
        'config': config,
        'description': CONFIGS.get(config, f'external predictions: {external}'),
        'split': tag,
        'gold_file': str(GOLD.relative_to(ROOT)),
        'gold_items': len(rows),
        'date': dt.date.today().isoformat(),
        'primary_metric': {
            'definition': 'mean macro-F1 over ' + ', '.join(PRIMARY_GROUPS) + ' (equal weight)',
            'value': primary(y, yhat, lg),
        },
        'overall_latin': block(y, yhat, pr),
        'per_language': {
            g: block(gold[scored & (lang == g)], pred[scored & (lang == g)], proba[scored & (lang == g)])
            for g in LATIN_GROUPS + DEV_GROUPS
        },
        'devanagari': {
            **block(
                gold[scored & np.isin(lang, DEV_GROUPS)],
                pred[scored & np.isin(lang, DEV_GROUPS)],
                proba[scored & np.isin(lang, DEV_GROUPS)],
            ),
            'share_skipped_by_app': float((skip[np.isin(lang, DEV_GROUPS)] != '').mean()),
            'note': 'metrics are on model output for all Devanagari rows; the app skips '
            'the share above and shows no prediction for them',
        },
        'latin_rows_skipped_by_app': {
            k: int(v) for k, v in zip(*np.unique(skip[lat][skip[lat] != ''], return_counts=True))
        },
        'mixed_rows': {
            'n': int((~scored).sum()),
            'predicted': {lab: int((pred[~scored] == lab).sum()) for lab in LABELS},
        },
        'bootstrap_95ci': bootstrap(y, yhat, lg, n_boot) if n_boot else None,
        'latency_ms_per_1k': (
            (meta or {}).get('latency_ms_per_1k') if meta is not None else latency_per_1k(run, texts)
        ),
        'latency_note': (
            (meta or {}).get('latency_note', 'not measured')
            if meta is not None
            else f'{len(texts)} gold comments, median of 3 runs after warm-up, '
            'models loaded, single process, Apple M2 CPU'
        ),
    }
    preds_path = ROOT / 'data' / 'gold' / f'preds_{config}{tag}.csv'
    with preds_path.open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(
            ['item_id', 'gold', 'lang', 'pred', 'p_negative', 'p_neutral', 'p_positive', 'skip_reason']
        )
        for r, pd, pb, sk in zip(rows, pred, proba, skip):
            w.writerow([r['item_id'], r['sentiment'], r['lang'], pd, *[f'{x:.4f}' for x in pb], sk])
    return res


def fmt_ci(v, ci):
    return f'{v:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]' if ci else f'{v:.3f}'


def summary_md(results):
    lines = [
        '| Config | Primary macro-F1 [95% CI] | Overall macro-F1 [95% CI] | Accuracy | '
        + ' | '.join(f'F1 {g}' for g in PRIMARY_GROUPS)
        + ' | F1 other | Devanagari F1 | ECE | ms / 1k |',
        '|' + '---|' * 12,
    ]
    for r in results:
        b = r['bootstrap_95ci'] or {}
        pl = r['per_language']
        lines.append(
            '| '
            + ' | '.join(
                [
                    r['config'],
                    fmt_ci(r['primary_metric']['value'], b.get('primary_macro_f1')),
                    fmt_ci(r['overall_latin']['macro_f1'], b.get('overall_macro_f1')),
                    f"{r['overall_latin']['accuracy']:.3f}",
                    *[f"{pl[g]['macro_f1']:.3f}" for g in PRIMARY_GROUPS],
                    f"{pl['other']['macro_f1']:.3f}",
                    f"{r['devanagari']['macro_f1']:.3f}",
                    f"{r['overall_latin']['ece']:.3f}",
                    f"{r['latency_ms_per_1k']:.0f}" if r['latency_ms_per_1k'] is not None else '—',
                ]
            )
            + ' |'
        )
    return '\n'.join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='all', help='all, or one of: ' + ', '.join(CONFIGS))
    ap.add_argument('--boot', type=int, default=1000, help='bootstrap resamples (0 = none)')
    ap.add_argument(
        '--split',
        default='all',
        choices=['all', 'dev', 'test'],
        help='gold split (tune on dev only; test is for final scores)',
    )
    ap.add_argument(
        '--external',
        action='append',
        default=[],
        metavar='NAME=CSV',
        help='score predictions computed elsewhere (repeatable)',
    )
    ap.add_argument('--tag', default='', help='suffix for output files, e.g. _pre_emoji_fix')
    args = ap.parse_args()
    configs = [] if args.model == 'none' else list(CONFIGS) if args.model == 'all' else args.model.split(',')
    for c in configs:
        if c not in CONFIGS:
            sys.exit(f'unknown config {c}')
    externals = dict(e.split('=', 1) for e in args.external)

    os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
    rows = load_gold(args.split)
    tag = ('' if args.split == 'all' else f'_{args.split}') + args.tag
    cache, results = {}, []
    date = dt.date.today().isoformat()
    for c in configs + list(externals):
        t0 = time.time()
        r = evaluate(c, rows, cache, args.boot, externals.get(c), tag)
        results.append(r)
        out = ROOT / 'reports' / f'eval_{c}{tag}_{date}.json'
        out.write_text(json.dumps(r, indent=2))
        b = r['bootstrap_95ci'] or {}
        print(
            f"{c:12s} primary {fmt_ci(r['primary_metric']['value'], b.get('primary_macro_f1'))}  "
            f"overall {fmt_ci(r['overall_latin']['macro_f1'], b.get('overall_macro_f1'))}  "
            f"({time.time() - t0:.0f}s) -> {out.relative_to(ROOT)}"
        )

    table = summary_md(results)
    print('\n' + table)
    if args.model == 'all' and not externals and not tag:
        n = results[0]['overall_latin']['n']
        md = (
            f'# Baselines on gold v1 ({date})\n\n'
            f'Generated by `python -m eval.evaluate --model all`. Latin-script rows scored: {n} '
            f"(mixed-sentiment rows excluded: {results[0]['mixed_rows']['n']}). "
            'Primary = mean macro-F1 over ne_rom, ne_en_mix, hi_rom, en. '
            'CI = stratified bootstrap, 1000 resamples.\n\n' + table + '\n'
        )
        (ROOT / 'reports' / f'eval_baselines_{date}.md').write_text(md)


if __name__ == '__main__':
    main()
