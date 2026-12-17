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


# v3 pool (scripts/data/pool_v3.py): first-pass labels, guide v0.6 revisions, owner spot-checks
V3_LABELS = RELABEL / 'v3_labels.jsonl'
V3_REVISIONS = RELABEL / 'v3_labels_v06.jsonl'
V3_SPOT_ROUNDS = [  # (items, owner answers) per spot-check round
    (RELABEL / 'v3_spotcheck_items.jsonl', RELABEL / 'v3_spotcheck_owner.jsonl'),
    (RELABEL / 'v3_spotcheck2_items.jsonl', RELABEL / 'v3_spotcheck2_owner.jsonl'),
]
# spot-check items where the owner later kept the annotator's label (decision 2026-12-18)
V3_OWNER_KEPT_ANNOTATOR = {'UgxpCifK1EPT6srO3XF4AaABAg', 'UgyoxlDGiCIM-UDj8cR4AaABAg'}


def v3_final_labels():
    """({ref: label record}, counts). Precedence: first pass < guide v0.6 revision < owner's "wrong" verdict."""
    labels = {r['ref']: r for r in read_jsonl(V3_LABELS)}
    revised = {r['ref']: r for r in read_jsonl(V3_REVISIONS)} if V3_REVISIONS.exists() else {}
    owner = {}
    for _, answers in V3_SPOT_ROUNDS:
        if answers.exists():
            for r in read_jsonl(answers):
                ref = r['item_id'][2:]
                if r['verdict'] == 'wrong' and ref not in V3_OWNER_KEPT_ANNOTATOR:
                    owner[ref] = {**labels[ref], 'sentiment': r['sentiment'], 'lang': r['lang']}
                elif ref in owner and r['verdict'] != 'wrong':
                    del owner[ref]
    final = {ref: owner.get(ref) or revised.get(ref) or r for ref, r in labels.items()}
    counts = {
        'revised_to_guide_v0.6': len(revised),
        'owner_spotcheck_corrected': len(owner),
        'owner_kept_annotator_label': len(V3_OWNER_KEPT_ANNOTATOR),
    }
    return final, counts
