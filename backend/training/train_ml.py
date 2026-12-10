"""
=============================================================================
train_ml.py — ML Ensemble Training: LR + SVM + XGBoost
=============================================================================

USAGE:
    cd backend
    python training/train_ml.py

    # Custom data path:
    python training/train_ml.py --data ../data/processed/comments_cleaned.csv

WHAT THIS SCRIPT DOES:
    1. Loads the dataset and rebuilds the fixed v0 train/val split (src/splits.py)
    2. Cleans text with the same TextCleaner used in production
    3. Fits TF-IDF vectorizers (word + char) on the training rows
    4. Trains LR, SVM, and XGBoost individually
    5. Tunes ensemble weights (27 combinations) on the val set
    6. Builds a PrefitSoftVoter from the fitted models (no refit)
    7. Saves models, vectorizers and ml_meta.json to --save-dir
    8. Saves val charts to logs/charts_ml/

SPLIT STRATEGY:
    99% train / 1% val / 0% test. The val set is also used for weight
    tuning, so val numbers are optimistic; the Stage 2 gold set is the
    real evaluation (audit EV-01).

OUTPUT FILES (saved_ml_models/):
    tfidf_word.pkl      — word-level TF-IDF vectorizer
    tfidf_char.pkl      — character-level TF-IDF vectorizer
    label_encoder.pkl   — label encoder (negative/neutral/positive → 0/1/2)
    ml_lr.pkl           — Logistic Regression
    ml_svm.pkl          — Linear SVM (calibrated)
    ml_xgb.pkl          — XGBoost
    ml_ensemble.pkl     — VotingEnsemble (LR + SVM + XGB, auto-tuned weights)
=============================================================================
"""

import os
import sys
import json
import hashlib
import argparse
import logging
import pickle
import time
from datetime import datetime, timezone
from pathlib import Path
from logging.handlers import RotatingFileHandler

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, accuracy_score, f1_score

# ── Path setup ─────────────────────────────────────────────────────────────
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from preprocess import TextCleaner, TFIDFExtractor
from ml_models import MLModelTrainer
from splits import load_labelled, v0_split
from config import MLConfig, TFIDFConfig, ModelFiles, SAVE_DIR, LOG_DIR, ROOT_DIR


# ── Logging ────────────────────────────────────────────────────────────────
def setup_logging() -> logging.Logger:
    log_file = str(LOG_DIR / 'train_ml.log')
    handlers = [
        RotatingFileHandler(log_file, maxBytes=5 * 1024 * 1024, backupCount=3),
        logging.StreamHandler(sys.stdout),
    ]
    logging.basicConfig(
        level   = logging.INFO,
        format  = '%(asctime)s [%(levelname)s] %(message)s',
        handlers= handlers,
    )
    return logging.getLogger(__name__)


logger = setup_logging()


# =============================================================================
# DATA
# =============================================================================

def load_and_prepare(data_path: str, save_dir: Path):
    """
    Load the dataset, rebuild the fixed v0 train/val split (src/splits.py),
    clean with the current ML cleaner, encode labels, fit TF-IDF, and save
    the vectorizers + label encoder to `save_dir`.

    Validation rows are exactly v0's, so v0 and new models can be compared
    on the same rows that neither trained on. Rows v0's cleaner dropped
    (e.g. its over-broad spam filter) but the current cleaner keeps go to
    the training side.
    """
    logger.info(f'Loading dataset: {data_path}')
    df = load_labelled(data_path)
    logger.info(f'Samples: {len(df):,}')
    logger.info(f'Distribution:\n{df["sentiment"].value_counts()}')

    logger.info('Rebuilding v0 train/val split...')
    _, val_idx = v0_split(df, val_size=MLConfig.VAL_SIZE, seed=MLConfig.RANDOM_SEED)
    is_val = np.zeros(len(df), dtype=bool)
    is_val[val_idx] = True

    # remove_stopwords=True: TF-IDF benefits from a cleaner, denser vocabulary
    cleaner = TextCleaner(remove_stopwords=True)
    logger.info('Cleaning text...')
    t0 = time.time()
    df['cleaned_text'] = cleaner.batch_clean(df['comment_text'].tolist(), show_progress=True)
    empty = df['cleaned_text'].str.strip() == ''
    logger.info(f'Cleaned in {time.time()-t0:.1f}s; empty after cleaning: '
                f'{int((empty & ~is_val).sum())} train rows (dropped), '
                f'{int((empty & is_val).sum())} val rows (kept, so val stays identical)')

    train_df = df[~is_val & ~empty]
    val_df   = df[is_val]

    le = LabelEncoder()
    le.fit(df['sentiment'])
    y_train = le.transform(train_df['sentiment'])
    y_val   = le.transform(val_df['sentiment'])
    logger.info(f'Label map: {dict(zip(le.classes_, le.transform(le.classes_)))}')
    logger.info(f'Train: {len(train_df):,} | Val: {len(val_df):,}')

    logger.info('Fitting TF-IDF vectorizers...')
    t0    = time.time()
    tfidf = TFIDFExtractor(TFIDFConfig)
    X_train_tfidf = tfidf.fit_transform(train_df['cleaned_text'].tolist())
    X_val_tfidf   = tfidf.transform(val_df['cleaned_text'].tolist())
    logger.info(f'TF-IDF done in {time.time()-t0:.1f}s — shape: {X_train_tfidf.shape}')

    save_dir.mkdir(parents=True, exist_ok=True)
    tfidf.save(str(save_dir / 'tfidf_word.pkl'), str(save_dir / 'tfidf_char.pkl'))
    with open(save_dir / 'label_encoder.pkl', 'wb') as f:
        pickle.dump(le, f)
    logger.info(f'Saved tfidf_word.pkl, tfidf_char.pkl, label_encoder.pkl → {save_dir}')

    split_info = {'method': 'src/splits.py v0_split (v0 cleaner, 1% stratified, seed 42)',
                  'n_train': len(train_df), 'n_val': len(val_df),
                  'val_rows_empty_after_cleaning': int((empty & is_val).sum())}
    return X_train_tfidf, X_val_tfidf, y_train, y_val, le, split_info


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def write_meta(save_dir: Path, data_path: str, split_info: dict, trainer, results: dict, seconds: float):
    """Training-time facts the server and later stages rely on (audit MC-07, MC-09)."""
    import sklearn, xgboost
    from preprocess import NEPALI_ROMAN_STOPWORDS
    meta = {
        'version'         : 'v1',
        'created_utc'     : datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'cleaner'         : 'TextCleaner(remove_stopwords=True)',
        'stopwords'       : sorted(NEPALI_ROMAN_STOPWORDS),
        'tfidf'           : {'word_weight': TFIDFConfig.WORD_WEIGHT, 'char_weight': TFIDFConfig.CHAR_WEIGHT,
                             'word_max_features': TFIDFConfig.WORD_MAX_FEATURES,
                             'char_max_features': TFIDFConfig.CHAR_MAX_FEATURES},
        'ensemble'        : 'PrefitSoftVoter',
        'ensemble_weights': trainer.ensemble_weights,
        'data_sha256'     : _sha256(data_path),
        'split'           : split_info,
        'val_metrics'     : {k: {m: round(float(v), 4) for m, v in r.items()} for k, r in results.items()},
        'val_caveat'      : 'Validation set (1%, also used for ensemble-weight tuning). Not a test set; see the Stage 2 gold set.',
        'train_seconds'   : round(seconds, 1),
        'libraries'       : {'scikit-learn': sklearn.__version__, 'xgboost': xgboost.__version__,
                             'numpy': np.__version__, 'python': sys.version.split()[0]},
    }
    with open(save_dir / 'ml_meta.json', 'w') as f:
        json.dump(meta, f, indent=2)
    logger.info(f'Saved ml_meta.json → {save_dir}')


# =============================================================================
# PLOTS
# =============================================================================

def _charts_dir() -> str:
    """Charts go to logs/ (gitignored); the tracked v0 charts are left alone (FE-15)."""
    charts = str(LOG_DIR / 'charts_ml')
    os.makedirs(charts, exist_ok=True)
    return charts


def plot_confusion_matrix(y_true, y_pred, class_names: list, save_path: str):
    cm = __import__('sklearn.metrics', fromlist=['confusion_matrix']).confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm, annot=True, fmt='d', cmap='Blues',
        xticklabels=class_names, yticklabels=class_names,
    )
    plt.title('Ensemble — Confusion Matrix (Val Set)', fontweight='bold')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    logger.info(f'Saved → {save_path}')


def plot_model_comparison(results: dict, save_path: str):
    names = list(results.keys())
    accs  = [results[n]['val_accuracy'] for n in names]
    f1s   = [results[n]['val_f1']       for n in names]
    x     = np.arange(len(names))

    fig, ax = plt.subplots(figsize=(10, 6))
    b1 = ax.bar(x - 0.175, accs, 0.35, label='Accuracy', color='steelblue',  alpha=0.85)
    b2 = ax.bar(x + 0.175, f1s,  0.35, label='F1 Score',  color='darkorange', alpha=0.85)
    ax.set_title('ML Model Comparison (Val Set)', fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([n.upper() for n in names])
    ax.set_ylim(0.5, 1.0)
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    for bar in list(b1) + list(b2):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.004,
                f'{bar.get_height():.3f}', ha='center', va='bottom', fontsize=8)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    logger.info(f'Saved → {save_path}')


# =============================================================================
# MAIN
# =============================================================================

def main(data_path: str, save_dir: Path):
    start = time.time()

    logger.info('=' * 70)
    logger.info('YouTube Sentiment — ML Training (LR + SVM + XGBoost)')
    logger.info('=' * 70)
    logger.info(f'Data path : {data_path}')
    logger.info(f'Save dir  : {save_dir}')
    logger.info(f'Split     : fixed v0 split, 99% train / 1% val / 0% test')

    # ── Data + TF-IDF ─────────────────────────────────────────────────────
    X_train, X_val, y_train, y_val, le, split_info = load_and_prepare(data_path, save_dir)

    # ── Train models + auto-tune ensemble ─────────────────────────────────
    trainer = MLModelTrainer(MLConfig)
    trainer.label_encoder = le
    results = trainer.train_all(X_train, y_train, X_val, y_val)

    # ── Save models ────────────────────────────────────────────────────────
    trainer.save_all(str(save_dir))

    # ── Classification report on val set ──────────────────────────────────
    ens_preds = trainer.models['ensemble'].predict(X_val)
    logger.info('\nClassification Report (Ensemble, Val Set):')
    logger.info('\n' + classification_report(y_val, ens_preds, target_names=le.classes_, digits=4))

    # ── Plots ──────────────────────────────────────────────────────────────
    charts = _charts_dir()
    plot_model_comparison(results, os.path.join(charts, 'ml_model_comparison.png'))
    plot_confusion_matrix(
        y_val, ens_preds, list(le.classes_),
        os.path.join(charts, 'ml_confusion_matrix.png'),
    )

    elapsed = time.time() - start
    write_meta(save_dir, data_path, split_info, trainer, results, elapsed)
    logger.info(f'\n[DONE] Training complete in {elapsed:.1f}s ({elapsed/60:.1f} min)')
    logger.info(f'[DONE] Models saved → {save_dir}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train ML sentiment models')
    parser.add_argument(
        '--data',
        default='../data/processed/comments_cleaned.csv',
        help='Path to labeled dataset CSV',
    )
    parser.add_argument('--save-dir', default=str(SAVE_DIR), help='where to write models + ml_meta.json')
    args = parser.parse_args()
    main(args.data, Path(args.save_dir))
