"""
build_scope.py: decide which rows are relabelled and by whom (Stage 2b).

    venv/bin/python scripts/relabel/build_scope.py [--english-sample 40000]

Sources
  - training data: data/processed/comments_cleaned.csv (read only; rows are
    referred to by their 0-based row index, the text is never copied)
  - already-fetched real comments (data/gold/pool_*.jsonl) from videos that
    are NOT in the gold set (referred to by comment_id)

Steps
  1. Dedupe on normalised text (lowercase, letters/digits only, single spaces):
     keep the first row of each group. Drop rows whose normalised text equals
     a gold comment's, and empty rows.
  2. Route by a word-list language guess:
       self  rows with Romanized Nepali or Hindi evidence (one strong marker
             or two common particles) -> labelled in-session by the LLM
             annotator working through scripts/relabel/self_label.py
       api   everything else (English and unclear) -> the API LLM annotator,
             which also returns a language tag, so misrouted rows are found.
  3. Stratified sample of the api rows (by old label, fixed seed) down to
     --english-sample. Fetched comments are always kept in full.

Output (gitignored, no text): data/relabel/scope_v1.csv
  source (train|pool), ref (row index or comment_id), route (self|api),
  lang_guess, old_label, in_sample (1/0)
"""

import argparse
import csv
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'backend'))
from src.lang_markers import _TOKEN_RE, NEPALI  # noqa: E402

TRAIN = ROOT / 'data/processed/comments_cleaned.csv'
OUT = ROOT / 'data/relabel/scope_v1.csv'
SEED = 20261213

STRONG_NE = NEPALI - {'nepal', 'nepali', 'hola', 'aba', 'gayo', 'kati', 'maya'}
STRONG_HI = frozenset('''nahi nahin kya bahut bohot bhot accha acha achha kuch mera meri tera teri
tum yeh woh kaise kyun kyu raha rahi rahe gaya gayi tha thi hoga hogi sabse bilkul abhi aur lekin
mein hoon dekho dekha karo karna jaisa apne liye hota sirf'''.split())
# Common particles: one alone is weak evidence ("yo bro", "ma'am"), two are enough.
PARTICLES = frozenset(
    'ko ma ni lai le ta ho ra yo xu chu dai vako bhako hai hain bhi toh bhai yaar ka ki'.split()
)


def norm(text):
    return ' '.join(re.sub(r'[^\w]+', ' ', str(text).lower()).split())


def lang_guess(text):
    toks = [t.replace("'", '') for t in _TOKEN_RE.findall(str(text).lower())]
    ne = sum(t in STRONG_NE for t in toks)
    hi = sum(t in STRONG_HI for t in toks)
    pa = sum(t in PARTICLES for t in toks)
    if ne or hi or pa >= 2:
        if ne > hi:
            return 'ne'
        if hi > ne:
            return 'hi'
        return 'ne_or_hi'
    return 'en_or_unclear'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--english-sample', type=int, default=40000)
    args = ap.parse_args()

    gold = [json.loads(l) for l in (ROOT / 'data/gold/gold_v1.jsonl').open()]
    gold_norm = {norm(g['text']) for g in gold}
    gold_videos = {g['video_id'] for g in gold}

    df = pd.read_csv(TRAIN)
    stats = Counter(train_rows=len(df))
    seen, rows = set(), []
    for i, (text, label) in enumerate(zip(df.comment_text, df.sentiment)):
        n = norm(text)
        if not n:
            stats['train_empty'] += 1
            continue
        if n in gold_norm:
            stats['train_gold_match'] += 1
            continue
        if n in seen:
            stats['train_duplicate'] += 1
            continue
        seen.add(n)
        g = lang_guess(text)
        rows.append(
            {
                'source': 'train',
                'ref': i,
                'route': 'api' if g == 'en_or_unclear' else 'self',
                'lang_guess': g,
                'old_label': label,
            }
        )

    gold_ids = {g['comment_id'] for g in gold}
    for f in sorted((ROOT / 'data/gold').glob('pool_*.jsonl')):
        for line in f.open():
            c = json.loads(line)
            if c['video_id'] in gold_videos or c['comment_id'] in gold_ids:
                continue
            n = norm(c['text'])
            if not n or n in seen or n in gold_norm:
                stats['pool_dup_or_empty'] += 1
                continue
            seen.add(n)
            g = lang_guess(c['text'])
            rows.append(
                {
                    'source': 'pool',
                    'ref': c['comment_id'],
                    'route': 'api' if g == 'en_or_unclear' else 'self',
                    'lang_guess': g,
                    'old_label': '',
                }
            )

    # Stratified sample of API rows from the training data (by old label).
    rng = random.Random(SEED)
    api_train = [r for r in rows if r['route'] == 'api' and r['source'] == 'train']
    by_label = {}
    for r in api_train:
        by_label.setdefault(r['old_label'], []).append(r)
    keep = set()
    for _lab, rs in sorted(by_label.items()):
        k = round(args.english_sample * len(rs) / len(api_train))
        keep.update(id(r) for r in rng.sample(rs, min(k, len(rs))))
    for r in rows:
        r['in_sample'] = int(r['route'] == 'self' or r['source'] == 'pool' or id(r) in keep)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['source', 'ref', 'route', 'lang_guess', 'old_label', 'in_sample'])
        w.writeheader()
        w.writerows(rows)

    print(dict(stats))
    c = Counter((r['source'], r['route'], r['lang_guess']) for r in rows)
    for k in sorted(c):
        print(k, c[k])
    s = Counter((r['source'], r['route']) for r in rows if r['in_sample'])
    print('in scope:', dict(s))
    return rows


if __name__ == '__main__':
    main()
