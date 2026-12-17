"""
pool_v3.py: new YouTube comments for MuRIL v3 training, from channels that have no gold
comments (the old gold pool shares videos with gold-test, so training on it would inflate
gold-test scores).

    venv/bin/python scripts/data/pool_v3.py discover     # search -> scripts/data/videos_v3.json
    venv/bin/python scripts/gold/fetch_pool.py --videos scripts/data/videos_v3.json \
        --out data/relabel/pool_v3.jsonl --per-video 300 --max-units 200
    venv/bin/python scripts/data/pool_v3.py select       # 2,000 to label -> data/relabel/v3_select.csv
    (label: scripts/relabel/self_label.py next --pool v3 / --pool v3check; save)
    venv/bin/python scripts/data/pool_v3.py report       # kappa, counts -> reports/pool_v3.json
    venv/bin/python scripts/data/pool_v3.py spotcheck    # 30 items for the owner (label_server spotcheck)

discover: fixed search queries per category (YouTube search.list, 100 quota units each), then
  videos.list for statistics. Rules, fixed before searching: at least MIN_COMMENTS comments,
  published since 2022, not a live stream, not a gold video, no channel that has any gold
  comment, at most one video per channel. Per query the videos with the most comments win.
  Target mix: Hindi/Hinglish 15, Nepali 17, English 8 videos.
select: from the fetched comments, drop comments the app skips (Devanagari-only, spam, ...),
  exact or near duplicates of a gold comment (normalised text equal, or token-set Jaccard >= 0.8
  with 4+ tokens), comments equal to an existing training row and repeats within the pool.
  v1 and v2 (serve files, server code) label every comment; candidates are v2-unsure (top
  probability < 0.6) or v1 != v2. Quotas by the word-list language guess (hi_rom 700, ne_rom
  500, ne_en_mix 300, en 350, unknown 150; a short group's remainder goes to hi_rom, then
  ne_rom); within a group candidates are drawn at random, then topped up with the least
  confident other comments; at most PER_VIDEO_CAP per video. The output order is shuffled,
  so any prefix is a random sample.

Text stays in gitignored files (data/relabel/). Committed: scripts/data/videos_v3.json
(video ids and public titles) and reports/pool_v3.json (counts only).
"""

import argparse
import csv
import json
import os
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'backend'))
sys.path.insert(0, str(ROOT / 'scripts' / 'relabel'))
sys.path.insert(0, str(ROOT))
from common import V3_SPOT_ROUNDS, v3_final_labels  # noqa: E402

API = 'https://www.googleapis.com/youtube/v3'
VIDEOS = ROOT / 'scripts' / 'data' / 'videos_v3.json'
RELABEL = ROOT / 'data' / 'relabel'
POOL = RELABEL / 'pool_v3.jsonl'
SELECT = RELABEL / 'v3_select.csv'
LABELS = RELABEL / 'v3_labels.jsonl'
CHECK_LABELS = RELABEL / 'v3_check_labels.jsonl'
REPORT = ROOT / 'reports' / 'pool_v3.json'
MIN_COMMENTS, PER_VIDEO_CAP, UNSURE = 300, 90, 0.6
QUOTA = {'hi_rom': 700, 'ne_rom': 500, 'ne_en_mix': 300, 'en': 350, 'unknown': 150}
N_SELECT, N_CHECK, N_SPOT, SEED = 2000, 200, 30, 20261218

# (query, regionCode, relevanceLanguage, category, videos to take)
QUERIES = [
    ('smartphone review hindi', 'IN', 'hi', 'hi_tech', 3),
    ('hindi song official video', 'IN', 'hi', 'hi_song', 3),
    ('hindi comedy video', 'IN', 'hi', 'hi_comedy', 2),
    ('hindi vlog', 'IN', 'hi', 'hi_vlog', 2),
    ('hindi movie trailer', 'IN', 'hi', 'hi_trailer', 2),
    ('hindi news debate', 'IN', 'hi', 'hi_news', 2),
    ('cricket match highlights hindi', 'IN', 'hi', 'hi_cricket', 1),
    ('nepali song', 'NP', 'ne', 'ne_song', 3),
    ('nepali movie trailer', 'NP', 'ne', 'ne_trailer', 3),
    ('nepali vlog', 'NP', 'ne', 'ne_vlog', 3),
    ('nepali podcast', 'NP', 'ne', 'ne_podcast', 2),
    ('nepali comedy', 'NP', 'ne', 'ne_comedy', 2),
    ('mobile review nepali', 'NP', 'ne', 'ne_tech', 2),
    ('nepal news', 'NP', 'ne', 'ne_news', 2),
    ('smartphone review', 'US', 'en', 'en_tech', 2),
    ('official music video', 'US', 'en', 'en_music', 2),
    ('gaming video', 'US', 'en', 'en_gaming', 2),
    ('stand up comedy', 'US', 'en', 'en_comedy', 2),
    # Round 2 (added after round 1 gave only 515 eligible Nepali comments: the big Nepali
    # trailer and tech channels all have gold comments). Same rules.
    ('nepali dohori song', 'NP', 'ne', 'ne_song', 3),
    ('nepali short film', 'NP', 'ne', 'ne_film', 3),
    ('nepali reaction video', 'NP', 'ne', 'ne_vlog', 2),
    ('nepali interview', 'NP', 'ne', 'ne_podcast', 2),
    ('nepali cooking', 'NP', 'ne', 'ne_vlog', 2),
    ('nepali travel vlog', 'NP', 'ne', 'ne_vlog', 2),
    ('nepal cricket', 'NP', 'ne', 'ne_cricket', 2),
]


def gold_channels_and_videos():
    pool = [json.loads(line) for p in sorted((ROOT / 'data/gold').glob('pool_*.jsonl')) for line in p.open()]
    gold = [json.loads(line) for line in (ROOT / 'data/gold/gold_v1.jsonl').open()]
    videos = {p['video_id'] for p in pool} | {g['video_id'] for g in gold}
    return {p['channel'] for p in pool if p.get('channel')}, videos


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
            sys.exit(f'{path}: HTTP {r.status_code} {r.text[:200]}')
        return r.json()

    gold_ch, gold_vid = gold_channels_and_videos()
    old = json.loads(VIDEOS.read_text()) if VIDEOS.exists() else {'videos': [], 'search_quota_units': 0}
    done_q = {v['query'] for v in old['videos']} | set(old.get('queries_run', []))
    picked = old['videos']
    used_ch = set(gold_ch) | {v['channel'] for v in picked if v.get('channel')}
    gold_vid |= {v['id'] for v in picked}
    for q, region, lang, cat, n in QUERIES:
        if q in done_q:  # discover only adds: queries already run are skipped
            continue
        done_q.add(q)
        res = get(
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
        ids = [it['id']['videoId'] for it in res.get('items', []) if it['id']['videoId'] not in gold_vid]
        stats = get('videos', part='snippet,statistics,liveStreamingDetails', id=','.join(ids)) if ids else {}
        cands = []
        for it in stats.get('items', []):
            c = int(it['statistics'].get('commentCount', 0) or 0)
            if c < MIN_COMMENTS or 'liveStreamingDetails' in it:
                continue
            cands.append((c, it['id'], it['snippet']['channelId'], it['snippet']['title']))
        took = 0
        for c, vid, ch, title in sorted(cands, reverse=True):
            if took == n:
                break
            if ch in used_ch:
                continue
            used_ch.add(ch)
            picked.append({'id': vid, 'cat': cat, 'title': title, 'comments': c, 'query': q, 'channel': ch})
            took += 1
        print(f'{cat:12s} {q!r}: {len(cands)} eligible, took {took}', flush=True)
    VIDEOS.write_text(
        json.dumps(
            {
                'approved': True,
                'note': 'MuRIL v3 training comments. Owner chose (2026-12-18) to fetch new videos instead of '
                'the gold pool; picked by scripts/data/pool_v3.py discover with the rules in its docstring '
                '(no channel with gold comments, one video per channel).',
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


def norm(t):
    import re

    return ' '.join(re.sub(r'[^\w]+', ' ', str(t).lower()).split())


def near_gold_index():
    gold = [json.loads(line) for line in (ROOT / 'data/gold/gold_v1.jsonl').open()]
    exact = {norm(g['text']) for g in gold}
    sets = [set(norm(g['text']).split()) for g in gold]
    by_tok = defaultdict(list)
    for i, s in enumerate(sets):
        for w in s:
            by_tok[w].append(i)
    return exact, sets, by_tok


def is_near_gold(text, exact, sets, by_tok):
    n = norm(text)
    if n in exact:
        return True
    s = set(n.split())
    if len(s) < 4:
        return False
    seen = Counter(i for w in s for i in by_tok.get(w, ()))
    return any(k / len(s | sets[i]) >= 0.8 for i, k in seen.items() if k >= 0.8 * len(s) * 0.8)


def cmd_select(_):
    import numpy as np

    from src.lang_markers import guess_language
    from src.onnx_model import LABELS as L
    from src.onnx_model import OnnxSentimentModel, normalise
    from src.preprocess import TextCleaner, skip_reason

    pool = [json.loads(line) for line in POOL.open()]
    gold_ch, gold_vid = gold_channels_and_videos()
    assert not any(
        c['video_id'] in gold_vid or c['channel'] in gold_ch for c in pool
    ), 'gold video/channel in pool'
    train = {
        norm(r['text']) for r in csv.DictReader(open(ROOT / 'data/train/stage4_new_include_semeval_f1.csv'))
    }
    exact, sets, by_tok = near_gold_index()
    cleaner, drops, keep, seen = TextCleaner(), Counter(), [], set()
    for c in pool:
        n = normalise(c['text'])  # dedup key keeps emoji, so emoji-only comments are not all "repeats"
        why = skip_reason(c['text'], cleaner)
        if why:
            drops[f'app_skips_{why}'] += 1
        elif is_near_gold(c['text'], exact, sets, by_tok):
            drops['gold_duplicate_or_near'] += 1
        elif norm(c['text']) in train:
            drops['equals_training_row'] += 1
        elif n in seen or not n:
            drops['repeat_within_pool'] += 1
        else:
            seen.add(n)
            keep.append(c)
    texts = [c['text'] for c in keep]
    p = {}
    for k, d in (('v1', 'muril'), ('v2', 'muril_v2')):
        p[k] = OnnxSentimentModel(ROOT / 'models' / 'stage4' / d, threads=4).proba(texts)
    v1, v2 = np.array(L)[p['v1'].argmax(1)], np.array(L)[p['v2'].argmax(1)]
    conf = p['v2'].max(1)
    rows = []
    for i, c in enumerate(keep):
        unsure, disagree = bool(conf[i] < UNSURE), bool(v1[i] != v2[i])
        rows.append(
            {
                'comment_id': c['comment_id'],
                'video_id': c['video_id'],
                'lang_guess': guess_language(c['text']),
                'v2_conf': round(float(conf[i]), 4),
                'reason': (
                    'disagree+unsure'
                    if unsure and disagree
                    else 'disagree' if disagree else 'unsure' if unsure else ''
                ),
            }
        )
    rng = random.Random(SEED)
    by_lang = defaultdict(list)
    for r in rows:
        by_lang[r['lang_guess'] if r['lang_guess'] in QUOTA else 'unknown'].append(r)
    per_video, chosen = Counter(), []

    def take(cands, n):
        got = 0
        for r in cands:
            if got == n:
                break
            if per_video[r['video_id']] >= PER_VIDEO_CAP or r in chosen:
                continue
            per_video[r['video_id']] += 1
            chosen.append(r)
            got += 1
        return got

    short = 0
    for g, q in QUOTA.items():
        cands = [r for r in by_lang[g] if r['reason']]
        rng.shuffle(cands)
        got = take(cands, q)
        rest = sorted((r for r in by_lang[g] if not r['reason']), key=lambda r: r['v2_conf'])
        for r in rest:
            r['reason'] = r['reason'] or 'least_confident_fill'
        got += take(rest, q - got)
        short += q - got
    for g in ('hi_rom', 'ne_rom', 'ne_en_mix', 'en', 'unknown'):
        if short <= 0:
            break
        rest = sorted((r for r in by_lang[g] if r not in chosen), key=lambda r: r['v2_conf'])
        for r in rest:
            r['reason'] = r['reason'] or 'least_confident_fill'
        short -= take(rest, short)
    rng.shuffle(chosen)
    with SELECT.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(chosen[0]) + ['check'])
        w.writeheader()
        check = set(rng.sample(range(len(chosen)), N_CHECK))
        for i, r in enumerate(chosen):
            w.writerow({**r, 'check': int(i in check)})
    out = {
        'pool_comments': len(pool),
        'videos': len({c['video_id'] for c in pool}),
        'dropped': dict(drops),
        'eligible': len(rows),
        'eligible_by_lang_guess': dict(Counter(r['lang_guess'] for r in rows)),
        'candidates_by_reason': dict(
            Counter(r['reason'] for r in rows if r['reason'] != 'least_confident_fill')
        ),
        'selected': len(chosen),
        'selected_by_lang_guess': dict(Counter(r['lang_guess'] for r in chosen)),
        'selected_by_reason': dict(Counter(r['reason'] for r in chosen)),
        'max_per_video': max(per_video.values()),
        'second_pass_sample': N_CHECK,
    }
    REPORT.write_text(json.dumps({'select': out}, indent=2) + '\n')
    print(json.dumps(out, indent=2))


def read_jsonl(p):
    return [json.loads(line) for line in p.open()] if p.exists() else []


def cmd_report(_):
    from common import kappa

    sel = {r['comment_id']: r for r in csv.DictReader(SELECT.open())}
    mine = {str(r['ref']): r for r in read_jsonl(LABELS)}
    other = {str(r['ref']): r for r in read_jsonl(CHECK_LABELS)}
    both = [k for k in other if k in mine]
    out = json.loads(REPORT.read_text()) if REPORT.exists() else {}
    out['labels'] = {
        'labelled': len(mine),
        'sentiment': dict(Counter(r['sentiment'] for r in mine.values())),
        'lang': dict(Counter(r['lang'] for r in mine.values())),
        'lang_x_sentiment': {
            f'{a}/{b}': n
            for (a, b), n in sorted(Counter((r['lang'], r['sentiment']) for r in mine.values()).items())
        },
        'flags': dict(Counter(f for r in mine.values() for f in r['flags'])),
        'guess_vs_label_lang_agreement': round(
            sum(sel[k]['lang_guess'] == mine[k]['lang'] for k in mine) / max(1, len(mine)), 3
        ),
    }
    if both:
        a = [mine[k]['sentiment'] for k in both]
        b = [other[k]['sentiment'] for k in both]
        by_lang = defaultdict(list)
        for k in both:
            by_lang[mine[k]['lang']].append(k)
        out['second_pass'] = {
            'n': len(both),
            'sentiment_kappa': round(kappa(a, b), 3),
            'sentiment_agreement': round(sum(x == y for x, y in zip(a, b)) / len(both), 3),
            'lang_kappa': round(kappa([mine[k]['lang'] for k in both], [other[k]['lang'] for k in both]), 3),
            'sentiment_kappa_by_lang': {
                g: {
                    'n': len(ks),
                    'kappa': round(
                        kappa([mine[k]['sentiment'] for k in ks], [other[k]['sentiment'] for k in ks]), 3
                    ),
                }
                for g, ks in sorted(by_lang.items())
                if len(ks) >= 10
            },
            'confusion_first_x_second': {
                f'{x}->{y}': n for (x, y), n in sorted(Counter(zip(a, b)).items()) if x != y
            },
        }
    final, changes = v3_final_labels()
    out['final_labels'] = {
        'changes': changes,
        'sentiment': dict(Counter(r['sentiment'] for r in final.values())),
        'changed_vs_first_pass': sum(
            (r['sentiment'], r['lang']) != (mine[k]['sentiment'], mine[k]['lang']) for k, r in final.items()
        ),
    }
    for n, (_, answers) in enumerate(V3_SPOT_ROUNDS, 1):
        if answers.exists():
            last = {r['item_id']: r for r in read_jsonl(answers)}
            out[f'owner_spotcheck_round{n}'] = {
                'checked': len(last),
                'wrong': sum(r['verdict'] == 'wrong' for r in last.values()),
                'wrong_sentiment': sum(
                    r['verdict'] == 'wrong' and r['sentiment'] != mine[k[2:]]['sentiment'] for k, r in last.items()
                ),
            }
    REPORT.write_text(json.dumps(out, indent=2) + '\n')
    print(json.dumps({k: v for k, v in out.items() if k != 'select'}, indent=2))


def cmd_spotcheck(args):
    """30 labels for the owner, weighted to hi_rom and ne_rom like the gold spot-check.

    Round 1 used the first-pass labels. Round 2 uses the current labels (after the guide v0.6
    revision and round-1 corrections) and skips every item the owner has already seen.
    """
    items_path, answers_path = V3_SPOT_ROUNDS[args.round - 1]
    text = {c['comment_id']: c['text'] for c in map(json.loads, POOL.open())}
    if args.round == 1:
        labels = {r['ref']: r for r in read_jsonl(LABELS)}
        seen = set()
    else:
        labels, _ = v3_final_labels()
        seen = {r['item_id'][2:] for items, _ in V3_SPOT_ROUNDS[: args.round - 1] for r in read_jsonl(items)}
    mine = [r for ref, r in sorted(labels.items()) if r['sentiment'] != 'skip' and ref not in seen]
    rng = random.Random(SEED + args.round)
    rng.shuffle(mine)
    want = {'hi_rom': 10, 'ne_rom': 8, 'ne_en_mix': 6, 'en': 6}
    picked = []
    for g, n in want.items():
        picked += [r for r in mine if r['lang'] == g][:n]
    rng.shuffle(picked)
    with items_path.open('w', encoding='utf-8') as f:
        for r in picked:
            item = {
                'item_id': f"v3{r['ref']}",
                'text': text[r['ref']],
                'agreed': {'sentiment': r['sentiment'], 'lang': r['lang'], 'flags': r['flags']},
            }
            f.write(json.dumps(item, ensure_ascii=False) + '\n')
    print(
        f'{len(picked)} items -> {items_path.relative_to(ROOT)}\n'
        f'venv/bin/python labeling/label_server.py --mode spotcheck --items {items_path.relative_to(ROOT)} '
        f'--out {answers_path.relative_to(ROOT)}'
    )


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    for c in ('discover', 'select', 'report', 'spotcheck'):
        sp = sub.add_parser(c)
        if c == 'spotcheck':
            sp.add_argument('--round', type=int, choices=[1, 2], default=2)
    args = ap.parse_args()
    {'discover': cmd_discover, 'select': cmd_select, 'report': cmd_report, 'spotcheck': cmd_spotcheck}[
        args.cmd
    ](args)


if __name__ == '__main__':
    main()
