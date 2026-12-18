"""
dapt_corpus.py: unlabelled YouTube comments for domain-adaptive pre-training (DAPT) of MuRIL
(masked-LM, scripts/train/dapt.py), from videos and channels that have no gold comments.

    venv/bin/python scripts/data/dapt_corpus.py discover   # search -> scripts/data/videos_dapt.json
    venv/bin/python scripts/gold/fetch_pool.py --videos scripts/data/videos_dapt.json \
        --out data/dapt/pool_dapt.jsonl --per-video 1000 --max-units 1500
    (fetch_pool.py rewrites its --out file: fetch videos added by a later discover round into
    another data/dapt/pool_dapt_<round>.jsonl; build reads every data/dapt/pool_dapt*.jsonl.
    Round 2 of 2026-12-18 went to pool_dapt_r2.jsonl.)
    venv/bin/python scripts/data/dapt_corpus.py build      # -> data/dapt/dapt_corpus.txt

discover: fixed search queries (YouTube search.list, 100 quota units each), weighted to Hindi
  and Nepali videos, then videos.list for statistics. Rules, fixed before searching: at least
  MIN_COMMENTS comments (300 for the round-2 Nepali queries), published since 2022, not a live stream, not a gold video, no channel
  that has any gold comment, not a v3 video (already fetched), one video per channel.
build: the v3 pool (data/relabel/pool_v3.jsonl) minus the 2,000 labelled v3 comments, plus the
  DAPT pools (data/dapt/pool_dapt*.jsonl). Same filters as the v3 selection: comments the app skips (Devanagari-only, spam,
  ...), exact or near duplicates of a gold comment (normalised text equal, or token-set
  Jaccard >= 0.8 with 4+ tokens), comments equal to a row of the training set (train or val)
  and repeats. Then the language mix (word-list guess): every non-English comment is kept
  (hi_rom, ne_rom, ne_en_mix, and unknown, which is mostly short or emoji-heavy Hinglish/Nepali);
  English is capped at EN_SHARE (40 %) of the corpus; over MAX_LINES, English is trimmed
  first, then unknown/other. The weighting also comes from the search queries (all Hindi or
  Nepali). Text is cleaned with
  backend/src/onnx_model.normalise (what the model sees at serving), one comment per line,
  shuffled.

Text stays in gitignored files (data/dapt/). Committed: scripts/data/videos_dapt.json (video ids
and public titles) and reports/dapt_corpus.json (counts only).
"""

import argparse
import json
import os
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'backend'))
sys.path.insert(0, str(ROOT / 'scripts' / 'data'))
from pool_v3 import API, LABELS, POOL, gold_channels_and_videos, is_near_gold, near_gold_index, norm  # noqa: E402

VIDEOS = ROOT / 'scripts' / 'data' / 'videos_dapt.json'
VIDEOS_V3 = ROOT / 'scripts' / 'data' / 'videos_v3.json'
DAPT = ROOT / 'data' / 'dapt'
CORPUS = DAPT / 'dapt_corpus.txt'
TRAINSET = ROOT / 'data' / 'train' / 'stage4_new_include_semeval_v3_f1.csv'
REPORT = ROOT / 'reports' / 'dapt_corpus.json'
MIN_COMMENTS, MAX_LINES, EN_SHARE, SEED = 1000, 100_000, 0.40, 20261219
TARGET_LANGS = ('hi_rom', 'ne_rom', 'ne_en_mix')

# (query, regionCode, relevanceLanguage, videos to take[, minimum comments, default MIN_COMMENTS])
QUERIES = [
    ('hindi podcast', 'IN', 'hi', 5),
    ('hindi web series', 'IN', 'hi', 5),
    ('bollywood song', 'IN', 'hi', 5),
    ('hindi reaction video', 'IN', 'hi', 5),
    ('hindi gaming', 'IN', 'hi', 5),
    ('hindi motivational video', 'IN', 'hi', 5),
    ('hindi cooking recipe', 'IN', 'hi', 4),
    ('hindi travel vlog', 'IN', 'hi', 5),
    ('hindi stand up comedy', 'IN', 'hi', 5),
    ('hindi movie review', 'IN', 'hi', 5),
    ('hindi roast video', 'IN', 'hi', 5),
    ('indian family vlog', 'IN', 'hi', 5),
    ('ipl highlights', 'IN', 'hi', 4),
    ('nepali lok dohori', 'NP', 'ne', 5),
    ('nepali comedy serial', 'NP', 'ne', 5),
    ('nepali podcast interview', 'NP', 'ne', 5),
    ('nepali vlogger', 'NP', 'ne', 5),
    ('nepali rap song', 'NP', 'ne', 5),
    ('nepali teej song', 'NP', 'ne', 4),
    ('nepali full movie', 'NP', 'ne', 5),
    ('nepali news today', 'NP', 'ne', 5),
    ('nepal travel', 'NP', 'ne', 5),
    ('nepali gaming', 'NP', 'ne', 5),
    ('nepali motivational speech', 'NP', 'ne', 4),
    ('nepali reality show', 'NP', 'ne', 5),
    ('nepali love song', 'NP', 'ne', 5),
    ('nepali prank video', 'NP', 'ne', 4),
    # Round 2 (round 1 found only 28 Nepali videos with 1,000+ comments outside gold channels):
    # Nepali only, at least MIN_COMMENTS_NE comments.
    ('nepali comedy video', 'NP', 'ne', 6, 300),
    ('nepali song new', 'NP', 'ne', 6, 300),
    ('nepali daily vlog', 'NP', 'ne', 6, 300),
    ('nepali movie trailer new', 'NP', 'ne', 6, 300),
    ('nepali dohori live', 'NP', 'ne', 6, 300),
    ('nepali interview podcast', 'NP', 'ne', 6, 300),
    ('nepali short movie', 'NP', 'ne', 6, 300),
    ('nepali cover song', 'NP', 'ne', 6, 300),
    ('nepali reaction', 'NP', 'ne', 6, 300),
    ('nepali village life', 'NP', 'ne', 6, 300),
]


def cmd_discover(_):
    import requests
    from dotenv import load_dotenv

    load_dotenv(ROOT / 'backend' / '.env')
    s = requests.Session()
    s.headers['X-Goog-Api-Key'] = os.environ['YOUTUBE_API_KEY']
    units = 0

    def get(path, **params):
        nonlocal units
        units += 100 if path == 'search' else 1
        r = s.get(f'{API}/{path}', params=params, timeout=20)
        if not r.ok:
            return None, f'HTTP {r.status_code} {r.text[:160]}'
        return r.json(), None

    gold_ch, gold_vid = gold_channels_and_videos()
    v3 = {v['id'] for v in json.loads(VIDEOS_V3.read_text())['videos']}
    old = json.loads(VIDEOS.read_text()) if VIDEOS.exists() else {'videos': [], 'search_quota_units': 0}
    done_q = set(old.get('queries_run', []))
    picked = old['videos']
    used_ch = set(gold_ch) | {v['channel'] for v in picked}
    skip_vid = gold_vid | v3 | {v['id'] for v in picked}
    stopped = None
    for q, region, lang, n, *min_c in QUERIES:
        min_c = min_c[0] if min_c else MIN_COMMENTS
        if q in done_q:  # discover only adds: queries already run are skipped
            continue
        res, err = get(
            'search',
            part='snippet',
            q=q,
            type='video',
            regionCode=region,
            relevanceLanguage=lang,
            order='relevance',
            maxResults=50,
            publishedAfter='2022-01-01T00:00:00Z',
        )
        if err:  # quota used up (or another error): keep what was found, rerun later to continue
            stopped = f'{q!r}: {err}'
            break
        done_q.add(q)
        ids = [it['id']['videoId'] for it in res.get('items', []) if it['id']['videoId'] not in skip_vid]
        stats = (get('videos', part='snippet,statistics,liveStreamingDetails', id=','.join(ids))[0] or {}) if ids else {}
        cands = []
        for it in stats.get('items', []):
            c = int(it['statistics'].get('commentCount', 0) or 0)
            if c < min_c or 'liveStreamingDetails' in it:
                continue
            cands.append((c, it['id'], it['snippet']['channelId'], it['snippet']['title']))
        took = 0
        for c, vid, ch, title in sorted(cands, reverse=True):
            if took == n:
                break
            if ch in used_ch:
                continue
            used_ch.add(ch)
            skip_vid.add(vid)
            picked.append({'id': vid, 'cat': f'dapt_{lang}', 'title': title, 'comments': c, 'query': q, 'channel': ch})
            took += 1
        print(f'{q!r}: {len(cands)} eligible, took {took}', flush=True)
    VIDEOS.write_text(
        json.dumps(
            {
                'approved': True,
                'note': 'Unlabelled comments for MuRIL DAPT (masked-LM). Owner asked (2026-12-18) for up to ~100k '
                'comments weighted to Hinglish and Roman Nepali, only from videos/channels not in gold; picked by '
                'scripts/data/dapt_corpus.py discover with the rules in its docstring.',
                'search_quota_units': old['search_quota_units'] + units,
                'queries_run': sorted(done_q),
                'videos': picked,
            },
            ensure_ascii=False,
            indent=1,
        )
        + '\n'
    )
    print(f'{len(picked)} videos, {units} quota units -> {VIDEOS.relative_to(ROOT)}')
    if stopped:
        print(f'stopped early at {stopped}; rerun discover after the quota resets to add the rest')


def read_jsonl(p):
    return [json.loads(line) for line in p.open()] if p.exists() else []


def mix(by_lang, rng):
    """Keep every non-English comment; cap English at EN_SHARE of the corpus, then the total."""
    target = [t for lang in TARGET_LANGS for t in by_lang.get(lang, [])]
    en = list(by_lang.get('en', []))
    other = [t for lang, ts in by_lang.items() if lang not in TARGET_LANGS + ('en',) for t in ts]
    for group in (target, en, other):
        rng.shuffle(group)
    n_en = min(len(en), int(EN_SHARE / (1 - EN_SHARE) * (len(target) + len(other))))
    keep = {'target': target[:MAX_LINES], 'en': en[:n_en], 'other': other}
    for g in ('en', 'other'):  # over MAX_LINES: trim English first, then unknown/other
        over = sum(map(len, keep.values())) - MAX_LINES
        if over > 0:
            keep[g] = keep[g][: max(0, len(keep[g]) - over)]
    return keep


def cmd_build(_):
    import csv

    from src.lang_markers import guess_language
    from src.onnx_model import normalise
    from src.preprocess import TextCleaner, skip_reason

    labelled = {json.loads(line)['ref'] for line in LABELS.open()}
    v3 = [dict(c, src='v3_pool_unlabelled') for c in read_jsonl(POOL) if c['comment_id'] not in labelled]
    extra = [dict(c, src='dapt_pool') for p in sorted(DAPT.glob('pool_dapt*.jsonl')) for c in read_jsonl(p)]
    gold_ch, gold_vid = gold_channels_and_videos()
    pool = v3 + extra
    assert not any(c['video_id'] in gold_vid or c['channel'] in gold_ch for c in pool), 'gold video/channel in pool'
    train = {norm(r['text']) for r in csv.DictReader(TRAINSET.open())}
    exact, sets, by_tok = near_gold_index()
    cleaner, drops, seen = TextCleaner(), Counter(), set()
    by_lang, src_of = {}, Counter()
    for c in pool:
        why = skip_reason(c['text'], cleaner)
        n = normalise(c['text'])
        if why:
            drops[f'app_skips_{why}'] += 1
        elif is_near_gold(c['text'], exact, sets, by_tok):
            drops['gold_duplicate_or_near'] += 1
        elif norm(c['text']) and norm(c['text']) in train:
            drops['equals_training_row'] += 1
        elif not n or n in seen:
            drops['repeat'] += 1
        else:
            seen.add(n)
            line = ' '.join(n.split())  # one comment per line
            by_lang.setdefault(guess_language(c['text']), []).append(line)
            src_of[c['src']] += 1
    rng = random.Random(SEED)
    keep = mix(by_lang, rng)
    lines = [t for g in keep.values() for t in g]
    rng.shuffle(lines)
    DAPT.mkdir(parents=True, exist_ok=True)
    CORPUS.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    words = sum(len(t.split()) for t in lines)
    report = {
        'input_comments': {'v3_pool_unlabelled': len(v3), 'dapt_pool': len(extra)},
        'videos_dapt': len(json.loads(VIDEOS.read_text())['videos']) if VIDEOS.exists() else 0,
        'dropped': dict(drops.most_common()),
        'eligible': sum(src_of.values()),
        'eligible_by_source': dict(src_of),
        'eligible_by_lang_guess': {k: len(v) for k, v in sorted(by_lang.items())},
        'rules': {'max_lines': MAX_LINES, 'en_share_cap': EN_SHARE},
        'corpus_lines': len(lines),
        'corpus_by_group': {k: len(v) for k, v in keep.items()},
        'corpus_share': {k: round(len(v) / max(1, len(lines)), 3) for k, v in keep.items()},
        'corpus_words': words,
        'mean_words_per_line': round(words / max(1, len(lines)), 1),
    }
    REPORT.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))
    print(f'-> {CORPUS.relative_to(ROOT)} (gitignored)')


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('discover').set_defaults(f=cmd_discover)
    sub.add_parser('build').set_defaults(f=cmd_build)
    args = ap.parse_args()
    args.f(args)


if __name__ == '__main__':
    main()
