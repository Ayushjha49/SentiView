"""
pool_v5.py: round-2 labelling for MuRIL v5, from comments already fetched and never labelled.

    venv/bin/python scripts/data/pool_v5.py select      # 1,800 to label -> data/relabel/v5_select.csv
    (label: scripts/relabel/self_label.py next --pool v5 / --pool v5check; save)
    venv/bin/python scripts/data/pool_v5.py report      # kappa, counts -> reports/pool_v5.json
    venv/bin/python scripts/data/pool_v5.py spotcheck   # 30 items for the owner (label_server spotcheck)
    venv/bin/python scripts/data/pool_v5.py spotcheck --round 2   # 30 new items, labels after guide v0.7

Source: the unused comments of the v3 pool (data/relabel/pool_v3.jsonl, 50 videos) and the two
DAPT pools (data/dapt/pool_dapt*.jsonl, 108 videos). None of these videos or channels has a gold
comment. The 2,000 v3 comments are excluded. The DAPT comments were used, unlabelled, for the
masked-LM step; that is no leak, since none is a gold comment.

Filters, as for v3 (scripts/data/pool_v3.py): comments the app skips (Devanagari-only, spam,
empty), exact or near duplicates of a gold comment, comments equal to a training row of the
current trainset (stage4_new_include_semeval_v3_f1.csv) and repeats (normalised text; emojis
kept in the key, so emoji-only comments are not all repeats).

Groups, fixed before labelling:
  ne_rom (1,500): the word-list language guess says Roman Nepali. MuRIL v4 and v2 (serve files,
      server code) label each; candidates are v4-unsure (top probability < 0.6) or v4 != v2.
      Drawn at random, at most PER_VIDEO_CAP per video; if candidates run out, the least
      confident other comments fill the quota.
  emoji (300): emoji-only comments (no letter or digit after clean(), at least one emoji).
      A random sample, so common emojis appear about as often as in real comments, with at most
      EMOJI_PER_SIG comments with the same set of emojis, at most EMOJI_HEART_SHARE of the group
      made only of hearts and at most EMOJI_PER_VIDEO per video.
      The lexicon (backend/src/onnx_model.emoji_only_label) is not used to pick them; its
      agreement with the labels is reported.
The output order is shuffled; N_CHECK random rows get a second, blind pass (check=1).

Text stays in gitignored files (data/relabel/, data/dapt/). Committed: reports/pool_v5.json
(counts only).
"""

import argparse
import csv
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'backend'))
sys.path.insert(0, str(ROOT / 'scripts' / 'relabel'))
sys.path.insert(0, str(ROOT / 'scripts' / 'data'))
sys.path.insert(0, str(ROOT))
from common import (  # noqa: E402
    V5_CHECK_LABELS,
    V5_LABELS,
    V5_SELECT,
    V5_SPOT_ROUNDS,
    kappa,
    read_jsonl,
    v5_comments,
    v5_final_labels,
)
from pool_v3 import SELECT as V3_SELECT  # noqa: E402
from pool_v3 import gold_channels_and_videos, is_near_gold, near_gold_index, norm  # noqa: E402

REPORT = ROOT / 'reports' / 'pool_v5.json'
TRAINSET = ROOT / 'data' / 'train' / 'stage4_new_include_semeval_v3_f1.csv'
N_NE, N_EMOJI, N_CHECK, N_SPOT, SEED = 1500, 300, 150, 30, 20261223
UNSURE, PER_VIDEO_CAP = 0.6, 60
EMOJI_PER_SIG, EMOJI_HEART_SHARE, EMOJI_PER_VIDEO = 3, 0.25, 15
HEARTS = set('❤♥❣💕💖💗💓💞💘💝💜💙💚💛🧡🤍🖤🤎🩷🩵🩶💔🫶')


def emoji_set(text):
    from src.onnx_model import _EMOJI, clean

    return frozenset(_EMOJI.findall(clean(text)))


def is_emoji_only(text):
    from src.onnx_model import clean

    s = clean(text)
    return bool(s) and not any(ch.isalnum() for ch in s) and bool(emoji_set(text))


def cmd_select(_):
    import numpy as np

    from src.lang_markers import guess_language
    from src.onnx_model import LABELS as L
    from src.onnx_model import OnnxSentimentModel, normalise
    from src.preprocess import TextCleaner, skip_reason

    comments = v5_comments()
    v3_done = {r['comment_id'] for r in csv.DictReader(V3_SELECT.open())}
    gold_ch, gold_vid = gold_channels_and_videos()
    assert not any(c['video_id'] in gold_vid or c['channel'] in gold_ch for c in comments.values())
    train = {norm(r['text']) for r in csv.DictReader(TRAINSET.open())}
    exact, sets, by_tok = near_gold_index()
    cleaner, drops, seen, ne, emo = TextCleaner(), Counter(), set(), [], []
    for cid, c in sorted(comments.items()):
        n = normalise(c['text'])
        if cid in v3_done:
            drops['labelled_for_v3'] += 1
        elif skip_reason(c['text'], cleaner):
            drops[f"app_skips_{skip_reason(c['text'], cleaner)}"] += 1
        elif is_near_gold(c['text'], exact, sets, by_tok):
            drops['gold_duplicate_or_near'] += 1
        elif norm(c['text']) and norm(c['text']) in train:
            drops['equals_training_row'] += 1
        elif n in seen or not n:
            drops['repeat_within_pool'] += 1
        else:
            seen.add(n)
            if is_emoji_only(c['text']):
                emo.append(c)
            elif guess_language(c['text']) == 'ne_rom':
                ne.append(c)
    print(f'eligible: ne_rom guess {len(ne)}, emoji-only {len(emo)}', flush=True)

    texts = [c['text'] for c in ne]
    p = {
        k: OnnxSentimentModel(ROOT / 'models' / 'stage4' / d, threads=4).proba(texts)
        for k, d in (('v2', 'muril_v2'), ('v4', 'muril_v4'))
    }
    v2, v4 = np.array(L)[p['v2'].argmax(1)], np.array(L)[p['v4'].argmax(1)]
    conf = p['v4'].max(1)
    rows = []
    for i, c in enumerate(ne):
        unsure, disagree = bool(conf[i] < UNSURE), bool(v2[i] != v4[i])
        rows.append(
            {
                'comment_id': c['comment_id'],
                'video_id': c['video_id'],
                'pool': c['pool'],
                'group': 'ne_rom',
                'v4_conf': round(float(conf[i]), 4),
                'reason': (
                    'disagree+unsure'
                    if unsure and disagree
                    else 'disagree' if disagree else 'unsure' if unsure else ''
                ),
            }
        )
    rng = random.Random(SEED)
    per_video, chosen = Counter(), []
    cands = [r for r in rows if r['reason']]
    rng.shuffle(cands)
    for r in cands + sorted((r for r in rows if not r['reason']), key=lambda r: r['v4_conf']):
        if len(chosen) == N_NE:
            break
        if per_video[r['video_id']] < PER_VIDEO_CAP:
            r['reason'] = r['reason'] or 'least_confident_fill'
            per_video[r['video_id']] += 1
            chosen.append(r)

    # emoji-only: a random sample (so common emojis appear as often as in real comments), with
    # at most EMOJI_PER_SIG per set of emojis, heart-only comments capped, at most EMOJI_PER_VIDEO per video
    by_sig = Counter(emoji_set(c['text']) for c in emo)
    order = sorted(emo, key=lambda c: c['comment_id'])
    rng.shuffle(order)
    emo_chosen, ev, hearts, per_sig = [], Counter(), 0, Counter()
    for c in order:
        if len(emo_chosen) == N_EMOJI:
            break
        s = emoji_set(c['text'])
        heart_only = s <= HEARTS
        if (
            per_sig[s] >= EMOJI_PER_SIG
            or (heart_only and hearts >= EMOJI_HEART_SHARE * N_EMOJI)
            or ev[c['video_id']] >= EMOJI_PER_VIDEO
        ):
            continue
        per_sig[s] += 1
        hearts += heart_only
        ev[c['video_id']] += 1
        emo_chosen.append(
            {
                'comment_id': c['comment_id'],
                'video_id': c['video_id'],
                'pool': c['pool'],
                'group': 'emoji',
                'v4_conf': '',
                'reason': 'heart_only' if heart_only else 'emoji_mix',
            }
        )
    allc = chosen + emo_chosen
    rng.shuffle(allc)
    check = set(rng.sample(range(len(allc)), N_CHECK))
    with V5_SELECT.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(allc[0]) + ['check'])
        w.writeheader()
        for i, r in enumerate(allc):
            w.writerow({**r, 'check': int(i in check)})

    from src.onnx_model import emoji_only_label

    lex = Counter(emoji_only_label(comments[r['comment_id']]['text']) or 'model' for r in emo_chosen)
    out = {
        'pool_comments': len(comments),
        'videos': len({c['video_id'] for c in comments.values()}),
        'dropped': dict(drops),
        'eligible': {'ne_rom_guess': len(ne), 'emoji_only': len(emo)},
        'ne_rom': {
            'candidates_by_reason': dict(Counter(r['reason'] for r in rows if r['reason'])),
            'selected': len(chosen),
            'selected_by_reason': dict(Counter(r['reason'] for r in chosen)),
            'selected_by_pool': dict(Counter(r['pool'] for r in chosen)),
            'videos': len(per_video),
            'max_per_video': max(per_video.values()),
        },
        'emoji': {
            'distinct_emoji_sets_eligible': len(by_sig),
            'selected': len(emo_chosen),
            'heart_only': hearts,
            'distinct_emoji_sets_selected': len(
                {emoji_set(comments[r['comment_id']]['text']) for r in emo_chosen}
            ),
            'lexicon_would_label': dict(lex),
            'max_per_video': max(ev.values()),
        },
        'second_pass_sample': N_CHECK,
    }
    REPORT.write_text(json.dumps({'select': out}, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps(out, indent=2, ensure_ascii=False))


def cmd_report(_):
    from src.onnx_model import emoji_only_label

    sel = {r['comment_id']: r for r in csv.DictReader(V5_SELECT.open())}
    comments = v5_comments()
    mine = {str(r['ref']): r for r in read_jsonl(V5_LABELS)}
    other = {str(r['ref']): r for r in read_jsonl(V5_CHECK_LABELS)}
    both = [k for k in other if k in mine]
    out = json.loads(REPORT.read_text()) if REPORT.exists() else {}

    def counts(keys):
        rs = [mine[k] for k in keys]
        return {
            'n': len(rs),
            'sentiment': dict(Counter(r['sentiment'] for r in rs)),
            'lang': dict(Counter(r['lang'] for r in rs)),
            'flags': dict(Counter(f for r in rs for f in r['flags'])),
        }

    out['labels'] = {
        'labelled': len(mine),
        'ne_rom_group': counts([k for k in mine if sel[k]['group'] == 'ne_rom']),
        'emoji_group': counts([k for k in mine if sel[k]['group'] == 'emoji']),
    }
    emo = [k for k in mine if sel[k]['group'] == 'emoji']
    lex = {k: emoji_only_label(comments[k]['text']) for k in emo}
    covered = [k for k in emo if lex[k]]
    out['emoji_lexicon_vs_labels'] = {
        'emoji_only_labelled': len(emo),
        'lexicon_labels': len(covered),
        'agree': sum(lex[k] == mine[k]['sentiment'] for k in covered),
        'disagree': dict(
            Counter(f"{lex[k]}->{mine[k]['sentiment']}" for k in covered if lex[k] != mine[k]['sentiment'])
        ),
        'left_to_model_labelled_as': dict(Counter(mine[k]['sentiment'] for k in emo if not lex[k])),
    }
    if both:
        a = [mine[k]['sentiment'] for k in both]
        b = [other[k]['sentiment'] for k in both]
        by_group = defaultdict(list)
        for k in both:
            by_group[sel[k]['group']].append(k)
        out['second_pass'] = {
            'n': len(both),
            'note': 'same annotator, new order, first-pass labels hidden: a self-consistency check',
            'sentiment_kappa': round(kappa(a, b), 3),
            'sentiment_agreement': round(sum(x == y for x, y in zip(a, b)) / len(both), 3),
            'lang_kappa': round(kappa([mine[k]['lang'] for k in both], [other[k]['lang'] for k in both]), 3),
            'by_group': {
                g: {
                    'n': len(ks),
                    'kappa': round(
                        kappa([mine[k]['sentiment'] for k in ks], [other[k]['sentiment'] for k in ks]), 3
                    ),
                    'agreement': round(
                        sum(mine[k]['sentiment'] == other[k]['sentiment'] for k in ks) / len(ks), 3
                    ),
                }
                for g, ks in sorted(by_group.items())
            },
            'confusion_first_x_second': {
                f'{x}->{y}': n for (x, y), n in sorted(Counter(zip(a, b)).items()) if x != y
            },
        }
    final, changes = v5_final_labels(guide_v07=True)
    out['final_labels'] = {
        'changes': changes,
        'sentiment': dict(Counter(r['sentiment'] for r in final.values())),
    }
    for i, (_, answers) in enumerate(V5_SPOT_ROUNDS, 1):
        if answers.exists():
            last = {r['item_id']: r for r in read_jsonl(answers)}
            out['owner_spotcheck' if i == 1 else f'owner_spotcheck{i}'] = {
                'checked': len(last),
                'wrong': sum(r['verdict'] == 'wrong' for r in last.values()),
            }
    REPORT.write_text(json.dumps(out, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps({k: v for k, v in out.items() if k != 'select'}, indent=2, ensure_ascii=False))


def cmd_spotcheck(args):
    """30 labels for the owner: 20 ne_rom group, 10 emoji group, none from the second-pass sample.
    Round 2: none from round 1 either, and the labels shown are those after guide v0.7."""
    items_path, answers_path = V5_SPOT_ROUNDS[args.round - 1]
    if answers_path.exists():
        sys.exit(f'{answers_path.relative_to(ROOT)} has answers already: not overwriting its items')
    sel = {r['comment_id']: r for r in csv.DictReader(V5_SELECT.open())}
    comments = v5_comments()
    if args.round == 1:
        labels = read_jsonl(V5_LABELS)
    else:
        labels = v5_final_labels(guide_v07=True)[0].values()
    seen = set()
    for items, _ in V5_SPOT_ROUNDS[: args.round - 1]:
        seen |= {r['item_id'][2:] for r in read_jsonl(items)}
    mine = [r for r in sorted(labels, key=lambda r: r['ref']) if r['sentiment'] != 'skip']
    mine = [r for r in mine if sel[r['ref']]['check'] != '1' and r['ref'] not in seen]
    rng = random.Random(SEED + args.round)
    rng.shuffle(mine)
    picked = [r for r in mine if sel[r['ref']]['group'] == 'ne_rom'][:20]
    picked += [r for r in mine if sel[r['ref']]['group'] == 'emoji'][:10]
    rng.shuffle(picked)
    with items_path.open('w', encoding='utf-8') as f:
        for r in picked:
            c = comments[r['ref']]
            item = {
                'item_id': f"v5{r['ref']}",
                'text': c['text'],
                'video_title': c['title'],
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
    for c in ('select', 'report', 'spotcheck'):
        sp = sub.add_parser(c)
        if c == 'spotcheck':
            sp.add_argument('--round', type=int, choices=[1, 2], default=1)
    args = ap.parse_args()
    {'select': cmd_select, 'report': cmd_report, 'spotcheck': cmd_spotcheck}[args.cmd](args)


if __name__ == '__main__':
    main()
