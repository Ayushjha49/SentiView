"""
Gold-set v1 top-up (Stage 2.1): add comments for the language groups that fell short of target,
using only the already-fetched pool (no new API quota).

Shortfall after labelling v1 (final language tags): hi_rom 55/100, ne_en_mix 29/75, hi_dev 18/25,
other 11/50. The v1 pre-tagger confused Romanized Nepali with Hindi (shared words such as ko, ka,
hai, bhai) and English with NE-EN mix, so this tagger is stricter and also uses the video's
language category. Selection counts overshoot the gap a little because labellers assign the
final tag.

Same rules as build_sample.py: drop empty/spam/no-usable-text, >600 chars, duplicates, rows that
match the training data, and anything already in items_v1; <=25 per video and <=40 per channel
INCLUDING the v1 picks; up to 35% of each Latin-script group drawn from comments the v1 ML
ensemble predicts as negative (stored only in topup_meta_v1.json, never shown to labellers).

Output (gitignored): data/gold/items_v1_topup.jsonl, data/gold/topup_meta_v1.json
"""
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'backend'))
sys.path.insert(0, str(ROOT / 'scripts' / 'gold'))

from build_sample import DEV_HI, DEV_NE, MAX_CHARS, NEG_SHARE, PER_CHANNEL, PER_VIDEO, norm  # noqa: E402
from src.lang_markers import ENGLISH, NEPALI, _TOKEN_RE  # noqa: E402
from src.preprocess import TextCleaner, skip_reason  # noqa: E402

SEED = 20261212
PICK = {'hi_dev': 10, 'hi_rom': 55, 'ne_en_mix': 60, 'other': 45}
HINDI_VIDEO_CATS = {'hi_song', 'hi_tech', 'hi_comedy', 'neg_hi'}
NEPALI_VIDEO_CATS = {'ne_song', 'ne_trailer', 'ne_tech', 'ne_cricket', 'neg_ne', 'ne_vlog', 'ne_podcast'}
# Hindi words that are not also common Romanized-Nepali words (unlike ko, ka, ki, hai, bhai, yaar).
HINDI_ONLY = frozenset('''
nahi nahin kya bahut bohot bhot accha acha achha kuch mera meri tera teri aap tum hum yeh woh kaise
kyun kyu raha rahi rahe gaya gayi tha thi hoga hogi sabse bilkul abhi aur lekin mein hoon hu toh
bhi sirf wala wali dekh dekho dekha karo karna kar sach jaisa apne liye pe ho gaya diya hota hai hain
'''.split())
FOREIGN = frozenset('''
que de la el los las es y por para con una muy pero esta este eu voce você muito uma não nao isso
sao são como mais tudo lindas amo te quiero gracias hermosa canción cancion mejor nunca
ang ng sa ko mga yang dan ini itu tidak saya sangat bagus aku kamu
'''.split()) - ENGLISH
# For the NE-EN check: Hindi words that never occur in Romanized Nepali (ho, hai, bhi, pe... do).
HINDI_STRONG = HINDI_ONLY - frozenset('ho hu hai hain kar pe bhi toh wala wali sach diya'.split())
_DEV_TOKEN_RE = re.compile(r'[ऀ-ॿ]+')
_DEV_RE = re.compile(r'[ऀ-ॿ]')


def tag(c, reason):
    text, cat = c['text'], c['cat']
    letters = [ch for ch in text if ch.isalpha()]
    if letters and len(_DEV_RE.findall(text)) / len(letters) > 0.5:
        toks = _DEV_TOKEN_RE.findall(text)
        hi, ne = sum(t in DEV_HI for t in toks), sum(t in DEV_NE for t in toks)
        return 'hi_dev' if cat in HINDI_VIDEO_CATS and hi >= 1 and ne == 0 else None
    if reason == 'other_script':
        return 'other'
    toks = [t.replace("'", '') for t in _TOKEN_RE.findall(text.lower())]
    if not toks:
        return None
    hi = sum(t in HINDI_ONLY for t in toks)
    ne = sum(t in NEPALI for t in toks)
    en = sum(t in ENGLISH and t not in NEPALI and t not in HINDI_ONLY for t in toks)
    fo = sum(t in FOREIGN for t in toks)
    if cat in HINDI_VIDEO_CATS and hi >= 2 and ne == 0:
        return 'hi_rom'
    hi_strong = sum(t in HINDI_STRONG for t in toks)
    if cat in NEPALI_VIDEO_CATS and ne >= 2 and hi_strong == 0 and en >= 2 and en / len(toks) >= 0.35:
        return 'ne_en_mix'
    if fo >= 2 and fo / len(toks) >= 0.2 and ne == 0 and hi == 0:
        return 'other'
    return None


def main():
    G = ROOT / 'data' / 'gold'
    pool = [json.loads(l) for l in (G / 'pool_v1.jsonl').read_text(encoding='utf-8').splitlines() if l]
    v1_items = [json.loads(l) for l in (G / 'items_v1.jsonl').read_text(encoding='utf-8').splitlines() if l]
    v1_meta = json.loads((G / 'sample_meta_v1.json').read_text())['items']
    titles = {v['id']: v['title'] for v in json.loads((ROOT / 'scripts/gold/videos_v1.json').read_text())['videos']}
    cleaner = TextCleaner(remove_stopwords=False)

    import pandas as pd
    train_norm = set(norm(t) for t in pd.read_csv(ROOT / 'data/processed/comments_cleaned.csv',
                                                  usecols=['comment_text'])['comment_text'].astype(str))
    seen = {norm(it['text']) for it in v1_items}
    taken = {it['comment_id'] for it in v1_items}
    per_video = Counter(m['video_id'] for m in v1_meta.values())
    per_channel = Counter(m['channel'] for m in v1_meta.values())

    cands = defaultdict(list)
    for c in pool:
        text = c['text'] or ''
        reason = skip_reason(text, cleaner)
        if c['comment_id'] in taken or reason in ('empty_from_api', 'spam', 'no_usable_text') or len(text) > MAX_CHARS:
            continue
        n = norm(text)
        if n in seen or n in train_norm:
            continue
        seen.add(n)
        g = tag(c, None if reason == 'devanagari' else reason)
        if g:
            cands[g].append(c)

    from predictor import SentimentPredictor
    pred = SentimentPredictor()
    latin = [c for g in ('hi_rom', 'ne_en_mix', 'other') for c in cands[g]]
    if latin:
        proba = pred.predict_ml([c['text'] for c in latin])
        neg = pred.LABELS.index('negative')
        for c, p in zip(latin, proba):
            c['pred_neg'] = bool(p.argmax() == neg)

    rng = random.Random(SEED)
    chosen = []

    def take(lst, k):
        lst = lst[:]
        rng.shuffle(lst)
        by_vid = defaultdict(list)
        for c in lst:
            by_vid[c['video_id']].append(c)
        vids, got = list(by_vid), 0
        while got < k and vids:
            nxt = []
            for v in vids:
                if got >= k:
                    break
                while by_vid[v]:
                    c = by_vid[v].pop()
                    if c.get('_chosen'):
                        continue
                    if per_video[v] >= PER_VIDEO or per_channel[c['channel']] >= PER_CHANNEL:
                        by_vid[v].clear()
                        break
                    c['_chosen'] = True
                    per_video[v] += 1
                    per_channel[c['channel']] += 1
                    chosen.append(c)
                    got += 1
                    break
                if by_vid[v]:
                    nxt.append(v)
            vids = nxt
        return got

    for g, k in PICK.items():
        n_neg = 0
        if g != 'hi_dev':
            n_neg = take([c for c in cands[g] if c.get('pred_neg')], int(round(k * NEG_SHARE)))
            for c in chosen[len(chosen) - n_neg:]:
                c['neg_oversampled'] = True
        rest = take([c for c in cands[g] if not c.get('_chosen')], k - n_neg)
        print(f'{g:<10} candidates {len(cands[g]):>4}  chosen {n_neg + rest:>3} (negative oversampling {n_neg})')

    rng.shuffle(chosen)
    items, meta = [], {}
    for i, c in enumerate(chosen, 501):
        iid = f'g{i:03d}'
        items.append({'item_id': iid, 'comment_id': c['comment_id'], 'video_id': c['video_id'],
                      'video_title': titles.get(c['video_id'], ''), 'text': c['text']})
        meta[iid] = {'comment_id': c['comment_id'], 'video_id': c['video_id'], 'cat': c['cat'],
                     'channel': c['channel'], 'stratum_guess': next(g for g in PICK if c in cands[g]),
                     'pred_neg': c.get('pred_neg'), 'neg_oversampled': bool(c.get('neg_oversampled'))}
    with (G / 'items_v1_topup.jsonl').open('w', encoding='utf-8') as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + '\n')
    (G / 'topup_meta_v1.json').write_text(json.dumps({'seed': SEED, 'pick': PICK, 'items': meta}, indent=1))
    print(f'top-up items: {len(items)}  max per video {max(per_video.values())}  '
          f'max per channel {max(per_channel.values())}')


if __name__ == '__main__':
    main()
