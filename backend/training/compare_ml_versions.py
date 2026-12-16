"""
compare_ml_versions.py — score two ML model versions on the SAME validation rows.

USAGE (from backend/):
    python training/compare_ml_versions.py --old saved_ml_models/v0 \
        --new saved_ml_models/v1_staging --out ../reports/ml_val_v0_vs_v1.json

Validation rows come from src/splits.py (v0's split, which no version trained
on). Each version cleans text with the cleaner recorded in its ml_meta.json.

CAVEAT: this is the 1% validation set, also used for ensemble-weight tuning,
drawn from the training data's distribution (mostly English, noisy labels;
see docs/AUDIT.md EV-01, DA-03). It is not the gold set (Stage 2).

The output JSON holds metrics only; no comment text from the dataset.
"""

import argparse
import json
import os
import pickle
import sys
import warnings
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
warnings.filterwarnings('ignore', category=UserWarning)  # sklearn pickle-version notice

from legacy_v0 import RESTORED_WORDS, v0_ml_cleaner  # noqa: E402
from preprocess import TextCleaner, TFIDFExtractor  # noqa: E402
from splits import load_labelled, v0_split  # noqa: E402

# Hand-written probes, only to illustrate behaviour (not a metric).
PROBES = [
    'yo video ramro xaina',
    'yo video ramro cha',
    'ekdam ramro video',
    'gaana ramro chaina yaar',
    'dherai naramro',
    'please stop making these videos',
]
N_BOOT = 2000


def load_version(d: Path) -> dict:
    meta = json.loads((d / 'ml_meta.json').read_text())
    if meta.get('cleaner') == 'legacy_v0':
        cleaner = v0_ml_cleaner()
    else:
        cleaner = TextCleaner(remove_stopwords=True, stopwords=set(meta['stopwords']))
    tf = TFIDFExtractor.load(
        str(d / 'tfidf_word.pkl'),
        str(d / 'tfidf_char.pkl'),
        meta['tfidf']['word_weight'],
        meta['tfidf']['char_weight'],
    )
    with open(d / 'label_encoder.pkl', 'rb') as f:
        le = pickle.load(f)
    models = {}
    for name in ('lr', 'svm', 'xgb', 'ensemble'):
        with open(d / f'ml_{name}.pkl', 'rb') as f:
            models[name] = pickle.load(f)
    return {'meta': meta, 'cleaner': cleaner, 'tfidf': tf, 'le': le, 'models': models}


def metrics(y, p, labels) -> dict:
    per_class = f1_score(y, p, average=None, labels=range(len(labels)))
    return {
        'accuracy': round(accuracy_score(y, p), 4),
        'macro_f1': round(f1_score(y, p, average='macro'), 4),
        'weighted_f1': round(f1_score(y, p, average='weighted'), 4),
        'f1_per_class': {lab: round(float(v), 4) for lab, v in zip(labels, per_class)},
    }


def bootstrap(y, p_old, p_new, rng) -> dict:
    n = len(y)
    acc_o, acc_n, mf_o, mf_n = [], [], [], []
    for _ in range(N_BOOT):
        i = rng.integers(0, n, n)
        acc_o.append(accuracy_score(y[i], p_old[i]))
        acc_n.append(accuracy_score(y[i], p_new[i]))
        mf_o.append(f1_score(y[i], p_old[i], average='macro'))
        mf_n.append(f1_score(y[i], p_new[i], average='macro'))
    ci = lambda a: [round(float(np.percentile(a, 2.5)), 4), round(float(np.percentile(a, 97.5)), 4)]
    acc_o, acc_n, mf_o, mf_n = map(np.array, (acc_o, acc_n, mf_o, mf_n))
    return {
        'old_accuracy_ci95': ci(acc_o),
        'new_accuracy_ci95': ci(acc_n),
        'old_macro_f1_ci95': ci(mf_o),
        'new_macro_f1_ci95': ci(mf_n),
        'diff_accuracy_ci95': ci(acc_n - acc_o),
        'diff_macro_f1_ci95': ci(mf_n - mf_o),
        'n_boot': N_BOOT,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='../data/processed/comments_cleaned.csv')
    ap.add_argument('--old', required=True)
    ap.add_argument('--new', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    df = load_labelled(args.data)
    _, val_idx = v0_split(df)
    val = df.iloc[val_idx]
    texts = val['comment_text'].tolist()

    old, new = load_version(Path(args.old)), load_version(Path(args.new))
    assert list(old['le'].classes_) == list(new['le'].classes_)
    labels = list(new['le'].classes_)
    y = new['le'].transform(val['sentiment'])

    preds = {}
    report = {
        'caveat': __doc__.split('CAVEAT: ')[1].split('\n\n')[0].replace('\n', ' '),
        'n_val': len(val),
        'old': args.old,
        'new': args.new,
        'models': {},
    }
    for tag, v in (('old', old), ('new', new)):
        X = v['tfidf'].transform(v['cleaner'].batch_clean(texts))
        for name, m in v['models'].items():
            p = m.predict(X)
            preds[(tag, name)] = p
            report['models'].setdefault(name, {})[tag] = metrics(y, p, labels)
        report[f'{tag}_ensemble_weights'] = v['meta'].get('ensemble_weights')

    rng = np.random.default_rng(0)
    report['ensemble_bootstrap'] = bootstrap(y, preds[('old', 'ensemble')], preds[('new', 'ensemble')], rng)

    # Val rows containing a word that v0 deleted and v1 keeps (MC-02).
    has_restored = np.array([bool(RESTORED_WORDS & set(t.lower().split())) for t in texts])
    sub = {'n': int(has_restored.sum())}
    for tag in ('old', 'new'):
        p = preds[(tag, 'ensemble')][has_restored]
        sub[f'{tag}_accuracy'] = round(accuracy_score(y[has_restored], p), 4) if sub['n'] else None
    report['subset_rows_with_restored_words'] = sub

    probes = {}
    for tag, v in (('old', old), ('new', new)):
        X = v['tfidf'].transform(v['cleaner'].batch_clean(PROBES))
        pr = v['models']['ensemble'].predict_proba(X)
        for t, row in zip(PROBES, pr):
            probes.setdefault(t, {})[tag] = {lab: round(float(x), 2) for lab, x in zip(labels, row)}
    report['illustrative_probes'] = probes

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))

    print(f"Validation rows: {report['n_val']} (same rows for both versions)\n")
    print('| Model | old acc | new acc | old macro-F1 | new macro-F1 |')
    print('|---|---|---|---|---|')
    for name, r in report['models'].items():
        print(
            f"| {name} | {r['old']['accuracy']:.4f} | {r['new']['accuracy']:.4f} "
            f"| {r['old']['macro_f1']:.4f} | {r['new']['macro_f1']:.4f} |"
        )
    b = report['ensemble_bootstrap']
    print(
        f"\nEnsemble 95% bootstrap CI: old acc {b['old_accuracy_ci95']}, new acc {b['new_accuracy_ci95']}; "
        f"paired diff acc {b['diff_accuracy_ci95']}, macro-F1 {b['diff_macro_f1_ci95']}"
    )
    print(f"Rows containing restored words: {sub}")
    print(f"Ensemble weights: old {report['old_ensemble_weights']}, new {report['new_ensemble_weights']}")
    print('\nIllustrative probes (ensemble P(neg/neu/pos)):')
    for t, r in probes.items():
        f = lambda d: '/'.join(f"{d[k]:.2f}" for k in labels)
        print(f"  {t!r:40} old {f(r['old'])}  new {f(r['new'])}")
    print(f'\nsaved → {out}')


if __name__ == '__main__':
    main()
