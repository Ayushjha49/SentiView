"""
Build the gold-set sample (~500 comments) from the fetched pool.

Input : data/gold/pool_v1.jsonl (from fetch_pool.py)
Output (all gitignored):
  data/gold/items_v1.jsonl        item_id, comment_id, video_id, video_title, text
                                  -> the ONLY file labellers see (no language guess, no prediction)
  data/gold/sample_meta_v1.json   per-item stratum guess and the negative-oversampling flag;
                                  for reporting only, never shown to labellers

Steps
1. Drop empty, spam, no-usable-text comments (preprocess.skip_reason), comments longer than
   600 characters, duplicates (normalized text), and any comment whose normalized text exactly
   matches a training row (checked in memory; the training file is never copied).
2. Guess a language stratum with script + word lists (backend/src/lang_markers.py plus a few
   Devanagari markers). This only drives stratification; labellers assign the real tag.
3. Sample per stratum with caps: <= 25 comments per video, <= 40 per channel.
4. Negative oversampling: within each Latin-script stratum, up to NEG_SHARE of the target is
   drawn from comments the v1 ML ensemble predicts as negative; the rest is drawn at random.
   Model predictions are stored only in sample_meta_v1.json and never shown to labellers.
"""

import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'backend'))
sys.path.insert(0, str(ROOT / 'backend' / 'src'))

from src.lang_markers import _TOKEN_RE, ENGLISH, HINDI, NEPALI  # noqa: E402
from src.preprocess import TextCleaner, skip_reason  # noqa: E402

SEED = 20261211
TARGETS = {'hi_dev': 25, 'ne_dev': 50, 'hi_rom': 100, 'ne_en_mix': 75, 'ne_rom': 100, 'en': 100, 'other': 50}
PER_VIDEO, PER_CHANNEL = 25, 40
NEG_SHARE = 0.35
MAX_CHARS = 600

DEV_NE = set(
    'छ छन् छैन छु हो भयो राम्रो मेरो तपाई तपाईं हजुर गर्न गर्नु हुन्छ थियो पनि नि त्यो यो हाम्रो दाइ दिदी रहेछ लाग्यो'.split()
)
DEV_HI = set(
    'है हैं नहीं क्या बहुत अच्छा मेरा मेरी तुम आप भाई यह वह और लेकिन था थी हूं हूँ रहा रही बहुत'.split()
)
_DEV_RE = re.compile(r'[ऀ-ॿ]')
_DEV_TOKEN_RE = re.compile(r'[ऀ-ॿ]+')


def norm(text: str) -> str:
    t = re.sub(r'[^a-z0-9ऀ-ॿ ]+', ' ', text.lower())
    return re.sub(r'\s+', ' ', t).strip()


def guess_stratum(text: str, reason) -> str:
    letters = [c for c in text if c.isalpha()]
    n_dev = len(_DEV_RE.findall(text))
    if letters and n_dev / len(letters) > 0.5:
        toks = _DEV_TOKEN_RE.findall(text)
        ne, hi = sum(t in DEV_NE for t in toks), sum(t in DEV_HI for t in toks)
        if ne > hi:
            return 'ne_dev'
        if hi > ne:
            return 'hi_dev'
        return 'other'
    if reason is not None:  # other_script etc.
        return 'other'
    toks = [t.replace("'", '') for t in _TOKEN_RE.findall(text.lower())]
    if not toks:
        return 'other'
    ne = sum(t in NEPALI for t in toks)
    hi = sum(t in HINDI for t in toks)
    en = sum(t in ENGLISH and t not in NEPALI and t not in HINDI for t in toks)
    if ne >= 1 and ne > hi:
        return 'ne_en_mix' if en >= 2 and en / len(toks) >= 0.3 else 'ne_rom'
    if hi >= 1 and hi > ne:
        return 'hi_rom'
    if en / len(toks) >= 0.3:
        return 'en'
    return 'other'


def main():
    pool = [
        json.loads(l)
        for l in (ROOT / 'data/gold/pool_v1.jsonl').read_text(encoding='utf-8').splitlines()
        if l
    ]
    titles = {
        v['id']: v['title'] for v in json.loads((ROOT / 'scripts/gold/videos_v1.json').read_text())['videos']
    }
    cleaner = TextCleaner(remove_stopwords=False)

    # Training texts, normalized, in memory only.
    import pandas as pd

    train_norm = set(
        norm(t)
        for t in pd.read_csv(ROOT / 'data/processed/comments_cleaned.csv', usecols=['comment_text'])[
            'comment_text'
        ].astype(str)
    )

    drop, seen, cands = Counter(), set(), []
    for c in pool:
        text = c['text'] or ''
        reason = skip_reason(text, cleaner)
        if reason in ('empty_from_api', 'spam', 'no_usable_text'):
            drop[reason] += 1
            continue
        if len(text) > MAX_CHARS:
            drop['too_long'] += 1
            continue
        n = norm(text)
        if n in seen:
            drop['duplicate'] += 1
            continue
        seen.add(n)
        if n in train_norm:
            drop['in_training_data'] += 1
            continue
        c['stratum'] = guess_stratum(text, None if reason == 'devanagari' else reason)
        cands.append(c)

    # v1 ML predictions for Latin-script candidates (used only to oversample negatives).
    from legacy_predictor import LegacyPredictor  # the old v1 ML ensemble (not served)

    pred = LegacyPredictor()
    latin = [c for c in cands if c['stratum'] not in ('ne_dev', 'hi_dev')]
    proba = pred.predict_ml([c['text'] for c in latin])
    neg_col = list(pred.LABELS).index('negative') if hasattr(pred, 'LABELS') else 0
    for c, p in zip(latin, proba):
        c['pred_neg'] = bool(p.argmax() == neg_col)

    rng = random.Random(SEED)
    rng.shuffle(cands)
    per_video, per_channel = Counter(), Counter()
    chosen = []

    def take(pool_list, k):
        """Round-robin across videos, respecting caps; returns number taken."""
        by_vid = defaultdict(list)
        for c in pool_list:
            by_vid[c['video_id']].append(c)
        vids = list(by_vid)
        rng.shuffle(vids)
        got = 0
        while got < k and vids:
            nxt = []
            for v in vids:
                if got >= k:
                    break
                lst = by_vid[v]
                while lst:
                    c = lst.pop()
                    if c.get('_chosen'):
                        continue
                    if per_video[v] >= PER_VIDEO or per_channel[c['channel']] >= PER_CHANNEL:
                        lst.clear()
                        break
                    c['_chosen'] = True
                    per_video[v] += 1
                    per_channel[c['channel']] += 1
                    chosen.append(c)
                    got += 1
                    break
                if lst:
                    nxt.append(v)
            vids = nxt
        return got

    for stratum, target in TARGETS.items():
        group = [c for c in cands if c['stratum'] == stratum]
        n_neg = 0
        if stratum not in ('ne_dev', 'hi_dev'):
            negs = [c for c in group if c.get('pred_neg')]
            n_neg = take(negs, int(round(target * NEG_SHARE)))
            for c in chosen[-n_neg:] if n_neg else []:
                c['neg_oversampled'] = True
        rest = take([c for c in group if not c.get('_chosen')], target - n_neg)
        print(
            f'{stratum:<10} available {len(group):>5}  chosen {n_neg + rest:>4} '
            f'(via negative oversampling {n_neg})'
        )

    rng.shuffle(chosen)
    items, meta = [], {}
    for i, c in enumerate(chosen, 1):
        iid = f'g{i:03d}'
        items.append(
            {
                'item_id': iid,
                'comment_id': c['comment_id'],
                'video_id': c['video_id'],
                'video_title': titles.get(c['video_id'], ''),
                'text': c['text'],
            }
        )
        meta[iid] = {
            'comment_id': c['comment_id'],
            'video_id': c['video_id'],
            'cat': c['cat'],
            'channel': c['channel'],
            'stratum_guess': c['stratum'],
            'pred_neg': c.get('pred_neg'),
            'neg_oversampled': bool(c.get('neg_oversampled')),
        }

    out = ROOT / 'data/gold'
    with (out / 'items_v1.jsonl').open('w', encoding='utf-8') as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + '\n')
    (out / 'sample_meta_v1.json').write_text(
        json.dumps(
            {
                'seed': SEED,
                'targets': TARGETS,
                'per_video_cap': PER_VIDEO,
                'per_channel_cap': PER_CHANNEL,
                'neg_share': NEG_SHARE,
                'dropped': drop,
                'items': meta,
            },
            indent=1,
        )
    )
    print(f'\npool {len(pool)}  dropped {dict(drop)}  candidates {len(cands)}  sampled {len(items)}')
    print(f'max per video {max(per_video.values())}  max per channel {max(per_channel.values())}')


if __name__ == '__main__':
    main()
