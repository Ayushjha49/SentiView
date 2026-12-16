"""
splits.py — the train/val split shared by ML training and model comparison.

The split reproduces v0's exactly: v0 dropped rows that its cleaner emptied,
then split 99/1 stratified with seed 42. Rebuilding it with the frozen v0
cleaner gives the same validation rows regardless of later cleaner changes,
so every model version is scored on identical rows that none trained on.
(This is still a validation set used during development, not a test set:
see audit EV-01; real evaluation is the Stage 2 gold set.)
"""

from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


def load_labelled(data_path: str) -> pd.DataFrame:
    """Load and filter the dataset exactly as train_ml.py v0 did."""
    df = pd.read_csv(data_path)
    df = df.dropna(subset=['comment_text', 'sentiment'])
    df = df.drop_duplicates(subset=['comment_text'])
    df['sentiment'] = df['sentiment'].str.strip().str.lower()
    return df[df['sentiment'].isin(['positive', 'negative', 'neutral'])].reset_index(drop=True)


def v0_split(df: pd.DataFrame, val_size: float = 0.01, seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    """Return (train_index, val_index) into `df`, identical to v0's split."""
    from legacy_v0 import v0_ml_cleaner

    cleaned = v0_ml_cleaner().batch_clean(df['comment_text'].tolist())
    keep = np.array([c.strip() != '' for c in cleaned])
    idx = np.flatnonzero(keep)
    y = df['sentiment'].to_numpy()[idx]
    train_idx, val_idx = train_test_split(idx, test_size=val_size, random_state=seed, stratify=y)
    return np.sort(train_idx), np.sort(val_idx)
