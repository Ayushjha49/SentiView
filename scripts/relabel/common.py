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


# v5 round-2 pool (scripts/data/pool_v5.py): first-pass labels (guide v0.6), owner spot-check
V5_SELECT = RELABEL / 'v5_select.csv'
V5_LABELS = RELABEL / 'v5_labels.jsonl'
V5_CHECK_LABELS = RELABEL / 'v5_check_labels.jsonl'
V5_SPOT_ITEMS = RELABEL / 'v5_spotcheck_items.jsonl'
V5_SPOT_OWNER = RELABEL / 'v5_spotcheck_owner.jsonl'
V5_SPOT_ROUNDS = [  # (items, owner answers) per spot-check round
    (V5_SPOT_ITEMS, V5_SPOT_OWNER),
    (RELABEL / 'v5_spotcheck2_items.jsonl', RELABEL / 'v5_spotcheck2_owner.jsonl'),  # after guide v0.7
]
V5_POOLS = [  # (pool file, video list) the v5 comments come from
    (RELABEL / 'pool_v3.jsonl', ROOT / 'scripts' / 'data' / 'videos_v3.json'),
    (ROOT / 'data' / 'dapt' / 'pool_dapt.jsonl', ROOT / 'scripts' / 'data' / 'videos_dapt.json'),
    (ROOT / 'data' / 'dapt' / 'pool_dapt_r2.jsonl', ROOT / 'scripts' / 'data' / 'videos_dapt.json'),
]


def v5_comments():
    """{comment_id: comment} over the v5 source pools (first occurrence wins), with 'title'."""
    out = {}
    for pool, videos in V5_POOLS:
        titles = {v['id']: v.get('title', '') for v in json.loads(videos.read_text())['videos']}
        for line in pool.open():
            c = json.loads(line)
            if c['comment_id'] not in out:
                out[c['comment_id']] = {**c, 'title': titles.get(c['video_id'], ''), 'pool': pool.name}
    return out


def v5_final_labels(guide_v07=False):
    """({ref: label record}, counts). Precedence: first pass < guide v0.7 revision (when asked;
    scripts/relabel/guide_v07.py) < owner's spot-check verdict "wrong" (all rounds, in order)."""
    labels = {r['ref']: r for r in read_jsonl(V5_LABELS)}
    counts = {}
    if guide_v07:
        ch = {ref: new for (src, ref), new in v07_changes().items() if src == 'v5pool' and ref in labels}
        labels = {ref: ({**r, 'sentiment': ch[ref]} if ref in ch else r) for ref, r in labels.items()}
    owner = {}
    for _, answers in V5_SPOT_ROUNDS:
        if answers.exists():
            for r in read_jsonl(answers):
                ref = r['item_id'][2:]
                if r['verdict'] == 'wrong' and ref in labels:
                    owner[ref] = {**labels[ref], 'sentiment': r['sentiment'], 'lang': r['lang']}
                elif ref in owner and r['verdict'] != 'wrong':
                    del owner[ref]
    final = {ref: owner.get(ref) or r for ref, r in labels.items()}
    counts['owner_spotcheck_corrected'] = len(owner)
    if guide_v07:
        counts['revised_to_guide_v0.7'] = sum(1 for ref in ch if ref not in owner)
    return final, counts


# old training rows revised to guide v0.6 (scripts/relabel/old_v06.py)
OLD_REVISIONS = RELABEL / 'old_labels_v06.jsonl'


def old_v06_changes():
    """{(source, ref): new label} for the old rows whose label the v0.6 revision changed."""
    if not OLD_REVISIONS.exists():
        return {}
    return {(r['source'], str(r['ref'])): r['new'] for r in read_jsonl(OLD_REVISIONS) if r['new'] != r['old']}


# all training rows revised to guide v0.7 (scripts/relabel/guide_v07.py): old, v3 and v5 rows
GUIDE_V07 = RELABEL / 'labels_v07.jsonl'


def v07_changes():
    """{(source, ref): new label} for the rows whose label the v0.7 revision changed (later records win)."""
    if not GUIDE_V07.exists():
        return {}
    out = {}
    for r in read_jsonl(GUIDE_V07):
        out[(r['source'], str(r['ref']))] = r['new'] if r['new'] != r['old'] else None
    return {k: v for k, v in out.items() if v is not None}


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
