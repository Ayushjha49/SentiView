"""
Stage 3.3 (audit DA-03): flag suspect training labels with confident learning.

Method (Northcutt et al., "Confident Learning", implemented directly; no cleanlab install):
1. 5-fold out-of-fold predicted probabilities from TF-IDF (word 1-2 + char 2-5) +
   LogisticRegression, on the training file after the same filtering as train_ml.py.
2. Per-class threshold t_j = mean OOF probability of class j over rows labelled j.
3. A row labelled i is a suspect if p_i < t_i and at least one other class k has p_k >= t_k;
   the suggested label is the argmax of p among those classes.
4. Rank suspects by margin = p_suggested - p_given.

Output (gitignored, NO comment text):
  data/processed/label_noise_v1.csv   row (0-based index into comments_cleaned.csv), given,
                                      suggested, p_given, p_suggested, margin
  reports/label_noise_v1.json         counts only
The original training file is never modified or copied.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'backend'))
from src.preprocess import TextCleaner  # noqa: E402

LABELS = ['negative', 'neutral', 'positive']
SEED = 42


def main():
    t0 = time.time()
    df = pd.read_csv(ROOT / 'data/processed/comments_cleaned.csv')   # original 0-based row index kept
    df = df.dropna(subset=['comment_text', 'sentiment'])
    df = df[~df['comment_text'].duplicated()]
    df['sentiment'] = df['sentiment'].str.strip().str.lower()
    df = df[df['sentiment'].isin(LABELS)]

    cleaned = TextCleaner(remove_stopwords=True).batch_clean(df['comment_text'].astype(str).tolist())
    keep = np.array([c.strip() != '' for c in cleaned])
    df = df[keep]
    texts = [c for c, k in zip(cleaned, keep) if k]
    y = df['sentiment'].map({l: i for i, l in enumerate(LABELS)}).to_numpy()
    print(f'rows {len(df)}')

    oof = np.zeros((len(df), 3))
    for fold, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED).split(texts, y)):
        wv = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=100_000, sublinear_tf=True)
        cv = TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 5), min_df=3, max_features=100_000,
                             sublinear_tf=True)
        tr_t = [texts[i] for i in tr]
        te_t = [texts[i] for i in te]
        Xtr = hstack([wv.fit_transform(tr_t), cv.fit_transform(tr_t)]).tocsr()
        Xte = hstack([wv.transform(te_t), cv.transform(te_t)]).tocsr()
        clf = LogisticRegression(C=2.0, max_iter=2000)
        clf.fit(Xtr, y[tr])
        oof[te] = clf.predict_proba(Xte)
        print(f'fold {fold + 1}/5 done ({time.time() - t0:.0f}s)')

    acc = float((oof.argmax(1) == y).mean())
    thr = np.array([oof[y == j, j].mean() for j in range(3)])
    rows = []
    for i in range(len(y)):
        g = y[i]
        if oof[i, g] >= thr[g]:
            continue
        cand = [k for k in range(3) if k != g and oof[i, k] >= thr[k]]
        if not cand:
            continue
        s = max(cand, key=lambda k: oof[i, k])
        rows.append((int(df.index[i]), LABELS[g], LABELS[s], round(float(oof[i, g]), 4),
                     round(float(oof[i, s]), 4), round(float(oof[i, s] - oof[i, g]), 4)))

    out = pd.DataFrame(rows, columns=['row', 'given', 'suggested', 'p_given', 'p_suggested', 'margin'])
    out = out.sort_values('margin', ascending=False)
    out.to_csv(ROOT / 'data/processed/label_noise_v1.csv', index=False)

    pairs = out.groupby(['given', 'suggested']).size()
    report = {
        'rows_scored': int(len(y)), 'oof_accuracy': round(acc, 4),
        'thresholds': {l: round(float(t), 4) for l, t in zip(LABELS, thr)},
        'suspects': int(len(out)), 'suspect_share': round(len(out) / len(y), 4),
        'suspects_margin_ge_0.5': int((out['margin'] >= 0.5).sum()),
        'by_given_to_suggested': {f'{g}->{s}': int(n) for (g, s), n in pairs.items()},
        'seconds': round(time.time() - t0, 1),
    }
    (ROOT / 'reports').mkdir(exist_ok=True)
    (ROOT / 'reports/label_noise_v1.json').write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
