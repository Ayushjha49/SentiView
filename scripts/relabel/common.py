"""
Shared helpers for Stage 2b relabelling (scripts/relabel/*).

Texts are read on demand from their sources (training CSV by row index, fetched
comments by comment_id, gold by item_id) and never written to new files except
the short-lived batch files that the in-session annotator reads, which live in
gitignored data/relabel/.
"""

import csv
import json
import re
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RELABEL = ROOT / 'data' / 'relabel'
SCOPE = RELABEL / 'scope_v1.csv'
GUIDE = ROOT / 'docs' / 'LABELING_GUIDE.md'
SENTIMENTS = ['positive', 'negative', 'neutral', 'mixed', 'skip']
LANGS = ['en', 'ne_rom', 'ne_en_mix', 'hi_rom', 'ne_dev', 'hi_dev', 'other']


@lru_cache(maxsize=1)
def train_texts():
    import pandas as pd

    return pd.read_csv(ROOT / 'data/processed/comments_cleaned.csv').comment_text.astype(str).tolist()


@lru_cache(maxsize=1)
def pool_texts():
    out = {}
    for f in sorted((ROOT / 'data/gold').glob('pool_*.jsonl')):
        for line in f.open():
            c = json.loads(line)
            out[c['comment_id']] = c['text']
    return out


@lru_cache(maxsize=1)
def gold_rows():
    return {r['item_id']: r for r in map(json.loads, (ROOT / 'data/gold/gold_v1.jsonl').open())}


def gold_split():
    return {r['item_id']: r['split'] for r in csv.DictReader((ROOT / 'data/gold/gold_v1_split.csv').open())}


def text_of(source, ref):
    if source == 'train':
        return train_texts()[int(ref)]
    if source == 'pool':
        return pool_texts()[ref]
    if source == 'gold':
        return gold_rows()[ref]['text']
    raise ValueError(source)


def scope_rows(route):
    return [r for r in csv.DictReader(SCOPE.open()) if r['route'] == route and r['in_sample'] == '1']


def guide_body():
    """The labelling guide from 'The question' up to (not including) the change log."""
    text = GUIDE.read_text()
    start = text.index('## The question')
    end = text.index('## Change log')
    return text[start:end].strip()


def guide_contaminated_gold_ids():
    """Gold items whose text is quoted in the guide (their answer is visible)."""
    guide = GUIDE.read_text().lower()
    norm = lambda s: ' '.join(re.sub(r'\s+', ' ', s.lower()).split())  # noqa: E731
    out = set()
    for iid, r in gold_rows().items():
        t = norm(r['text'])
        if len(t) >= 12 and t in norm(guide):
            out.add(iid)
    return out


def read_jsonl(path):
    path = Path(path)
    return [json.loads(l) for l in path.open()] if path.exists() else []


def append_jsonl(path, recs):
    with Path(path).open('a') as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')


def kappa(a, b):
    """Cohen's kappa for two equal-length label lists."""
    from sklearn.metrics import cohen_kappa_score

    return float(cohen_kappa_score(a, b)) if len(set(a) | set(b)) > 1 else 1.0
