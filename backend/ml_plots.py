"""
ml_plots.py — Generate confusion matrices + model comparison for saved ML models.
Run from backend/ directory: python3 ml_plots.py
"""

import os
import pickle
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp
import seaborn as sns
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))
from config import PROCESSED_DATA, ModelFiles
from preprocess import TextCleaner

# ── Load data ─────────────────────────────────────────────────────────────
print('Loading data...')
df = pd.read_csv(PROCESSED_DATA)
df = df.dropna(subset=['comment_text', 'sentiment'])
df = df.drop_duplicates(subset=['comment_text'])
df['sentiment'] = df['sentiment'].str.strip().str.lower()
df = df[df['sentiment'].isin(['positive', 'negative', 'neutral'])]

# ── Clean text ────────────────────────────────────────────────────────────
print('Cleaning text...')
cleaner = TextCleaner(remove_stopwords=True)
cleaned = cleaner.batch_clean(df['comment_text'].tolist(), show_progress=True)
pairs = [(c, s) for c, s in zip(cleaned, df['sentiment']) if c.strip()]
texts = [p[0] for p in pairs]
labels = [p[1] for p in pairs]
print(f'Samples after cleaning: {len(texts):,}')

# ── Load saved artifacts ──────────────────────────────────────────────────
print('Loading saved models...')
with open(ModelFiles.TFIDF_WORD, 'rb') as f:
    word_vec = pickle.load(f)
with open(ModelFiles.TFIDF_CHAR, 'rb') as f:
    char_vec = pickle.load(f)
with open(ModelFiles.LABEL_ENCODER, 'rb') as f:
    le = pickle.load(f)
with open(ModelFiles.ML_LR, 'rb') as f:
    lr = pickle.load(f)
with open(ModelFiles.ML_SVM, 'rb') as f:
    svm = pickle.load(f)
with open(ModelFiles.ML_XGB, 'rb') as f:
    xgb = pickle.load(f)
with open(ModelFiles.ML_ENSEMBLE, 'rb') as f:
    ensemble = pickle.load(f)

# ── Recreate val set with same split used in training ─────────────────────
from sklearn.model_selection import train_test_split

y = le.transform(labels)
_, X_val_texts, _, y_val = train_test_split(
    texts,
    y,
    test_size=0.01,  # VAL_SIZE from config
    random_state=42,
    stratify=y,
)
print(f'Val set: {len(X_val_texts):,} samples')

# ── TF-IDF transform ──────────────────────────────────────────────────────
from config import TFIDFConfig

X_val_w = word_vec.transform(X_val_texts)
X_val_c = char_vec.transform(X_val_texts)
X_val = sp.hstack(
    [
        X_val_w * TFIDFConfig.WORD_WEIGHT,
        X_val_c * TFIDFConfig.CHAR_WEIGHT,
    ]
)

# ── Predict ───────────────────────────────────────────────────────────────
models = {
    'Logistic Regression': lr,
    'Linear SVM': svm,
    'XGBoost': xgb,
    'Ensemble': ensemble,
}

names = list(le.classes_)
results = {}
print('\n=== Val Set Results ===')
for name, model in models.items():
    preds = model.predict(X_val)
    acc = accuracy_score(y_val, preds)
    f1 = f1_score(y_val, preds, average='weighted')
    results[name] = {'preds': preds, 'acc': acc, 'f1': f1}
    print(f'{name:<22}: Acc={acc:.4f}  F1={f1:.4f}')

# ── Plot 1: Confusion matrices for all 4 models ───────────────────────────
print('\nGenerating confusion matrices...')
fig, axes = plt.subplots(2, 4, figsize=(22, 10))
fig.suptitle('ML Models — Confusion Matrices (Validation Set)', fontsize=15, fontweight='bold', y=1.01)

for col, (name, res) in enumerate(results.items()):
    cm = confusion_matrix(y_val, res['preds'])
    cm_pct = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100

    # Top row: counts
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=names,
        yticklabels=names,
        ax=axes[0][col],
        cbar=False,
    )
    axes[0][col].set_title(
        f'{name}\nAcc={res["acc"]:.4f}  F1={res["f1"]:.4f}', fontsize=10, fontweight='bold'
    )
    axes[0][col].set_ylabel('True' if col == 0 else '')
    axes[0][col].set_xlabel('Predicted')

    # Bottom row: row % (recall per class)
    sns.heatmap(
        cm_pct,
        annot=True,
        fmt='.1f',
        cmap='Blues',
        xticklabels=names,
        yticklabels=names,
        ax=axes[1][col],
        cbar=False,
    )
    axes[1][col].set_title('Row % (recall per class)', fontsize=9)
    axes[1][col].set_ylabel('True' if col == 0 else '')
    axes[1][col].set_xlabel('Predicted')

plt.tight_layout()
out1 = str(Path(__file__).parent.parent / 'frontend' / 'public' / 'charts' / 'ml_confusion_matrices.png')
os.makedirs(os.path.dirname(out1), exist_ok=True)
plt.savefig(out1, dpi=150, bbox_inches='tight')
plt.savefig('/tmp/ml_confusion_matrices.png', dpi=150, bbox_inches='tight')
plt.show()
print(f'Saved → {out1}')

# ── Plot 2: Model comparison bar chart ────────────────────────────────────
print('Generating model comparison chart...')
model_names = list(results.keys())
accs = [results[m]['acc'] for m in model_names]
f1s = [results[m]['f1'] for m in model_names]

x = np.arange(len(model_names))
w = 0.35
colors_acc = ['#4472C4', '#4472C4', '#4472C4', '#2E75B6']
colors_f1 = ['#ED7D31', '#ED7D31', '#ED7D31', '#C55A11']

fig, ax = plt.subplots(figsize=(11, 6))
bars1 = ax.bar(x - w / 2, accs, w, label='Accuracy', color=colors_acc, alpha=0.85, edgecolor='white')
bars2 = ax.bar(x + w / 2, f1s, w, label='F1 (weighted)', color=colors_f1, alpha=0.85, edgecolor='white')

for bar in bars1:
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.002,
        f'{bar.get_height():.4f}',
        ha='center',
        va='bottom',
        fontsize=9,
        fontweight='bold',
    )
for bar in bars2:
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.002,
        f'{bar.get_height():.4f}',
        ha='center',
        va='bottom',
        fontsize=9,
        fontweight='bold',
    )

ax.set_title('ML Model Comparison — Validation Set', fontsize=13, fontweight='bold')
ax.set_ylabel('Score')
ax.set_xticks(x)
ax.set_xticklabels(model_names, fontsize=11)
ax.set_ylim(0.70, min(1.0, max(accs + f1s) + 0.05))
ax.legend(fontsize=11)
ax.grid(axis='y', alpha=0.3)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.tight_layout()

out2 = str(Path(__file__).parent.parent / 'frontend' / 'public' / 'charts' / 'ml_model_comparison.png')
plt.savefig(out2, dpi=150, bbox_inches='tight')
plt.savefig('/tmp/ml_model_comparison.png', dpi=150, bbox_inches='tight')
plt.show()
print(f'Saved → {out2}')

# ── Plot 3: Per-class F1 heatmap ──────────────────────────────────────────
print('Generating per-class F1 heatmap...')
per_class_f1 = {}
for name, res in results.items():
    report = classification_report(y_val, res['preds'], target_names=names, output_dict=True)
    per_class_f1[name] = {cls: report[cls]['f1-score'] for cls in names}

heat_df = pd.DataFrame(per_class_f1).T
fig, ax = plt.subplots(figsize=(8, 4))
sns.heatmap(
    heat_df,
    annot=True,
    fmt='.4f',
    cmap='RdYlGn',
    vmin=0.70,
    vmax=1.0,
    linewidths=0.5,
    ax=ax,
    annot_kws={'size': 11, 'weight': 'bold'},
)
ax.set_title('Per-class F1 Score by Model', fontsize=12, fontweight='bold')
ax.set_xlabel('Sentiment Class')
ax.set_ylabel('Model')
plt.tight_layout()

out3 = str(Path(__file__).parent.parent / 'frontend' / 'public' / 'charts' / 'ml_perclass_f1.png')
plt.savefig(out3, dpi=150, bbox_inches='tight')
plt.savefig('/tmp/ml_perclass_f1.png', dpi=150, bbox_inches='tight')
plt.show()
print(f'Saved → {out3}')

print('\n=== All plots generated ===')
print('1. ml_confusion_matrices.png')
print('2. ml_model_comparison.png')
print('3. ml_perclass_f1.png')
print('\nSaved to frontend/public/charts/ and /tmp/')
