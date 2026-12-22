"""
build_trainset.py: the Stage 4 fine-tuning set from the Stage 2b relabels.

    venv/bin/python scripts/train/build_trainset.py [--labels new|old]
        [--synthetic include|exclude] [--semeval] [--v3pool [--v3-repeat 2]] [--v5pool] [--old-v06]
        [--guide-v07]
        [--frac 1.0] [--seed 42]

Rows (all from the relabelling scope, data/relabel/scope_v1.csv)
  - in-session labels (Romanized Nepali / NE-EN mix / Hinglish), self_labels.jsonl
  - API labels at confidence >= 0.9 (English and unclear rows), api_labels.jsonl
  - the hard-English sample (low-confidence API rows relabelled in-session),
    hard_en_labels.jsonl; these replace the API label for the same row
  - with --semeval: SemEval-2020 SentiMix Hinglish tweets (data/external/semeval2020/,
    scripts/data/semeval_hinglish.py): the "keep" group (SemEval and MuRIL both negative)
    and the in-session relabels of the rest, with the owner's spot-check corrections
  - with --v3pool: 2,000 YouTube comments from 50 new videos (no gold video or channel),
    chosen where MuRIL v1/v2 were unsure or disagreed, labelled in-session with guide
    v0.5, emojis kept (scripts/data/pool_v3.py; data/relabel/v3_labels.jsonl), then revised
    to guide v0.6 (v3_labels_v06.jsonl), then the owner's spot-check corrections
    (v3_spotcheck_owner.jsonl, verdict "wrong") except where the owner kept the annotator's label
  - with --v5pool: round 2 (scripts/data/pool_v5.py; data/relabel/v5_labels.jsonl), labelled
    in-session with guide v0.6: 1,500 Roman Nepali comments where v4 was unsure or v2/v4
    disagreed, 300 emoji-only comments; then the owner's spot-check corrections
    (v5_spotcheck_owner.jsonl, verdict "wrong") when they exist. Written once.
  - with --old-v06: the old rows (API, in-session, hard-English, SemEval) whose labels were
    revised to guide v0.6 (scripts/relabel/old_v06.py; data/relabel/old_labels_v06.jsonl)
  - with --guide-v07: every row source (old rows after v0.6, SemEval, v3, v5) revised to guide
    v0.7 (scripts/relabel/guide_v07.py; data/relabel/labels_v07.jsonl): emoji-only lexicon,
    mockery only with an insult, pleas for a person, milestone/like calls neutral. Owner
    spot-checked items were left out of the revision, so their answers still win.
  - --v3-repeat N (with --v3pool): the v3 rows of the TRAIN split are written N times
    (oversampling the real YouTube comments). The split is drawn first, on unique rows,
    so val is unchanged and never has copies.
Labels "mixed" and "skip" are dropped (three classes; a mixed class is decided
in Stage 4.5). --labels old keeps the same rows but uses the original CSV label,
for the old-vs-new comparison.

Language per row: the in-session annotator's tag for in-session and
hard-English rows; "en" for API rows (the router sent only English or unclear
rows there; the API annotator's own tag is unreliable, see RELABEL_PLAN.md).

Text: every row goes through backend/src/onnx_model.normalise, the cleaning the
server applies to YouTube comments (URLs, @mentions, "#", leading RT, trailing "…"
removed; lowercase), so the CSV is exactly what the model sees at inference. Rows
left empty are dropped. Tweets also get a SemEval-only repair first (handles split by
the dataset's tokeniser are rejoined so they are removed whole; broken URL stubs such
as "https // t. c …" removed), then tweets under 3 words are dropped and tweets are
de-duplicated (normalised text; groups with conflicting labels dropped; tweets
matching an existing training row dropped).

Hinglish balance (with --semeval): the hi_rom negative share is capped at
HI_NEG_CAP by dropping random SemEval negatives, the "keep" group first, so the
model does not learn "Hinglish = negative". YouTube rows are never dropped.

Validation split (for early stopping and thresholds): 10 % of the rows,
stratified by language x label, seeded. It comes from training data only;
gold comments were removed from the scope and this script re-checks that no
row's normalised text equals a gold comment's.

Outputs
  data/train/stage4_<labels>_<synthetic>[_semeval][_r06|_r07][_v3[xN]][_v5]_f<frac>.csv  (gitignored: has text)
      text, label, lang, split, source, ref, origin
  reports/trainset_<same name>.json                    (committed: counts only)
"""

import argparse
import csv
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts' / 'relabel'))
sys.path.insert(0, str(ROOT / 'backend'))
from api_annotate import KEEP_CONFIDENCE, production_labels  # noqa: E402
from common import (
    RELABEL,
    gold_rows,
    old_v06_changes,
    read_jsonl,
    scope_rows,
    text_of,
    v07_changes,
    v3_final_labels,
    v5_comments,
    v5_final_labels,
)  # noqa: E402

from src.onnx_model import normalise as model_text  # noqa: E402  (same cleaning as the server)

OUT_DIR = ROOT / 'data' / 'train'
SYNTH = ROOT / 'reports' / 'synthetic_flags_v1.csv'
CLASSES = ['negative', 'neutral', 'positive']
VAL_SHARE = 0.10
SEMEVAL = ROOT / 'data' / 'external' / 'semeval2020'  # third-party text: gitignored
MIN_TWEET_WORDS = 3
HI_NEG_CAP = 0.45
V3_POOL = RELABEL / 'pool_v3.jsonl'


def norm(text):
    return ' '.join(re.sub(r'[^\w]+', ' ', str(text).lower()).split())


def apply_old_v06(rows):
    """Labels revised to guide v0.6 (scripts/relabel/old_v06.py); returns the number changed."""
    n = 0
    for k, new in old_v06_changes().items():
        if k in rows:
            rows[k]['label'] = new
            n += 1
    return n


def apply_v07(rows):
    """Labels revised to guide v0.7 (scripts/relabel/guide_v07.py); returns the number changed."""
    n = 0
    for k, new in v07_changes().items():
        if k in rows:
            rows[k]['label'] = new
            n += 1
    return n


def collect(old_v06=False, guide_v07=False):
    """{(source, ref): {label, lang, origin}}; later origins override earlier ones.
    old_v06: apply the guide v0.6 revisions of the old rows; guide_v07: then the v0.7 ones."""
    rows = {}
    for k, v in production_labels().items():
        if v['confidence'] >= KEEP_CONFIDENCE:
            rows[k] = {'label': v['sentiment'], 'lang': 'en', 'origin': 'api'}
    for r in read_jsonl(RELABEL / 'self_labels.jsonl'):
        rows[(r['source'], str(r['ref']))] = {'label': r['sentiment'], 'lang': r['lang'], 'origin': 'self'}
    for r in read_jsonl(RELABEL / 'hard_en_labels.jsonl'):
        rows[(r['source'], str(r['ref']))] = {'label': r['sentiment'], 'lang': r['lang'], 'origin': 'hard_en'}
    if old_v06:
        apply_old_v06(rows)
    if guide_v07:
        apply_v07(rows)
    return rows


def semeval_repair(text):
    """SemEval-only: undo the dataset tokeniser's damage before the shared cleaning."""
    s, prev = text, None
    while s != prev:  # '@_ name', '@name __ x', '@__ r _____ k' -> one handle
        prev = s
        s = re.sub(r'(@\w*_)\s+(\w)', r'\1\2', s)
        s = re.sub(r'(@\w+)\s+(_+)(?=[\s\w]|$)', r'\1\2', s)
    s = re.sub(r'\bhttps?\s*/[\s/\w.]*?…?\s*$', ' ', s)  # truncated URL stub at the end
    s = re.sub(r'\b(?:you)?tu\.?\s*be\s*/\s*\S+', ' ', s)  # 'u. be / id'
    return s


def n_words(text):
    return sum(1 for w in text.split() if re.search(r'\w', w))


def collect_semeval(old_v06=False, keep_all_labels=False, guide_v07=False):
    """({('semeval', uid): row}, Counter of drops, input counts). Text already cleaned.
    old_v06: apply the guide v0.6 revisions; keep_all_labels: keep mixed/skip rows (for old_v06.py)."""
    tweets = {r['uid']: r['text'] for r in read_jsonl(SEMEVAL / 'tweets.jsonl')}
    owner = {
        r['item_id'][2:]: r['sentiment']
        for r in read_jsonl(SEMEVAL / 'spotcheck_owner.jsonl')
        if r['verdict'] != 'correct'
    }
    rows = {}
    for r in csv.DictReader((SEMEVAL / 'keep.csv').open()):
        rows[('semeval', r['uid'])] = {'label': 'negative', 'lang': 'hi_rom', 'origin': 'semeval_keep'}
    for r in read_jsonl(SEMEVAL / 'self_labels.jsonl'):
        rows[('semeval', str(r['ref']))] = {
            'label': owner.get(str(r['ref']), r['sentiment']),
            'lang': r['lang'],
            'origin': 'semeval_self',
        }
    n_in = Counter(v['origin'] for v in rows.values())
    dropped = Counter()
    dropped['owner_spotcheck_corrected'] = sum(1 for u in owner if ('semeval', u) in rows)
    if old_v06:
        dropped['revised_to_guide_v0.6'] = apply_old_v06(rows)
    if guide_v07:
        dropped['revised_to_guide_v0.7'] = apply_v07(rows)
    for k in list(rows):
        if rows[k]['label'] not in CLASSES and not keep_all_labels:
            dropped[f"label_{rows[k]['label']}"] += 1
            del rows[k]
            continue
        rows[k]['text'] = model_text(semeval_repair(tweets[k[1]]))
        if n_words(rows[k]['text']) < MIN_TWEET_WORDS:
            dropped['under_3_words_after_cleaning'] += 1
            del rows[k]
    groups = defaultdict(list)
    for k in sorted(rows, key=lambda k: int(k[1])):
        groups[norm(rows[k]['text'])].append(k)
    for ks in groups.values():
        if len(ks) == 1:
            continue
        if len({rows[k]['label'] for k in ks}) > 1:
            dropped['duplicate_conflicting_labels'] += len(ks)
            drop = ks
        else:
            dropped['duplicate'] += len(ks) - 1
            drop = ks[1:]
        for k in drop:
            del rows[k]
    return rows, dropped, n_in


def collect_v3(existing, guide_v07=False):
    """({('v3pool', comment_id): row}, Counter of drops, label changes). Text already cleaned."""
    texts = {r['comment_id']: r['text'] for r in read_jsonl(V3_POOL)}
    labels, changes = v3_final_labels()
    if guide_v07:
        labels, changes = revise_v07('v3pool', labels, changes)
    rows, dropped = {}, Counter()
    for r in labels.values():
        if r['sentiment'] not in CLASSES:
            dropped[f"label_{r['sentiment']}"] += 1
            continue
        text = model_text(texts[r['ref']])
        if not text:
            dropped['empty_after_cleaning'] += 1
        elif norm(text) and norm(text) in existing:
            dropped['duplicate_of_existing_training_row'] += 1
        else:
            rows[('v3pool', r['ref'])] = {
                'label': r['sentiment'],
                'lang': r['lang'],
                'origin': 'v3pool',
                'text': text,
            }
    return rows, dropped, changes


def collect_v5(existing, guide_v07=False):
    """({('v5pool', comment_id): row}, Counter of drops, label changes). Text already cleaned."""
    texts = {cid: c['text'] for cid, c in v5_comments().items()}
    labels, changes = v5_final_labels(guide_v07)  # owner answers win over the v0.7 revision
    rows, dropped = {}, Counter()
    for r in labels.values():
        if r['sentiment'] not in CLASSES:
            dropped[f"label_{r['sentiment']}"] += 1
            continue
        text = model_text(texts[r['ref']])
        if not text:
            dropped['empty_after_cleaning'] += 1
        elif norm(text) and norm(text) in existing:
            dropped['duplicate_of_existing_training_row'] += 1
        else:
            rows[('v5pool', r['ref'])] = {
                'label': r['sentiment'],
                'lang': r['lang'],
                'origin': 'v5pool',
                'text': text,
            }
    return rows, dropped, changes


def revise_v07(source, labels, changes):
    """Final v3 labels with the guide v0.7 revisions (v3 owner-checked items were not revised)."""
    ch = {ref: new for (src, ref), new in v07_changes().items() if src == source}
    labels = {ref: ({**r, 'sentiment': ch[ref]} if ref in ch else r) for ref, r in labels.items()}
    return labels, {**changes, 'revised_to_guide_v0.7': sum(ref in labels for ref in ch)}


def cap_hinglish_negatives(rows, rng):
    """Drop random SemEval hi_rom negatives (keep group first) until hi_rom negatives <= HI_NEG_CAP."""
    hi = [k for k in rows if rows[k]['lang'] == 'hi_rom']
    neg = [k for k in hi if rows[k]['label'] == 'negative']
    other = len(hi) - len(neg)
    allowed = int(HI_NEG_CAP / (1 - HI_NEG_CAP) * other)
    excess = max(0, len(neg) - allowed)
    dropped = Counter()
    for origin in ('semeval_keep', 'semeval_self'):
        pool = sorted(k for k in neg if k in rows and rows[k]['origin'] == origin)
        rng.shuffle(pool)
        for k in pool[:excess]:
            del rows[k]
            dropped[f'hinglish_balance_{origin}'] += 1
        excess -= min(excess, len(pool))
    return dropped


def stratified_take(keys, strata_of, share, rng):
    """Pick round(share * n) keys per stratum (at least 1 when the stratum has 2+ rows)."""
    groups = defaultdict(list)
    for k in keys:
        groups[strata_of(k)].append(k)
    out = set()
    for s in sorted(groups):
        g = sorted(groups[s])
        rng.shuffle(g)
        n = round(share * len(g))
        if n == 0 and len(g) >= 2 and share < 1:
            n = 1
        out.update(g[:n])
    return out


def label_mix(rows):
    by_lang = defaultdict(Counter)
    for v in rows.values():
        by_lang[v['lang']][v['label']] += 1
        by_lang['ALL'][v['label']] += 1
    return {
        lang: {'n': sum(c.values()), **{lab: f'{c[lab]} ({c[lab] / sum(c.values()):.0%})' for lab in CLASSES}}
        for lang, c in sorted(by_lang.items())
    }


def n_in_total(c):
    return {**c, 'total': sum(c.values())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--labels', choices=['new', 'old'], default='new')
    ap.add_argument('--synthetic', choices=['include', 'exclude'], default='include')
    ap.add_argument(
        '--frac', type=float, default=1.0, help='stratified share of the training part (learning curve)'
    )
    ap.add_argument('--semeval', action='store_true', help='add the SemEval-2020 Hinglish tweets')
    ap.add_argument('--v3pool', action='store_true', help='add the 2,000 labelled v3 YouTube comments')
    ap.add_argument(
        '--v3-repeat',
        type=int,
        default=1,
        help='write the v3 train rows N times (oversampling; val unchanged)',
    )
    ap.add_argument('--v5pool', action='store_true', help='add the round-2 (v5) labelled YouTube comments')
    ap.add_argument('--old-v06', action='store_true', help='apply the guide v0.6 revisions of the old rows')
    ap.add_argument('--guide-v07', action='store_true', help='apply the guide v0.7 revisions (all sources)')
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()
    if args.v3_repeat < 1 or (args.v3_repeat > 1 and not args.v3pool):
        ap.error('--v3-repeat needs --v3pool and N >= 1')
    if args.guide_v07 and not args.old_v06:
        ap.error('--guide-v07 revises the v0.6 labels: use it with --old-v06')

    scope = {(r['source'], r['ref']): r for r in scope_rows('self') + scope_rows('api')}
    rows = collect(old_v06=args.old_v06, guide_v07=args.guide_v07)
    dropped = Counter()
    for k in list(rows):
        if rows[k]['label'] not in CLASSES:
            dropped[f"label_{rows[k]['label']}"] += 1
            del rows[k]
    if args.labels == 'old':
        for k in list(rows):
            old = scope.get(k, {}).get('old_label', '')
            if old in CLASSES:
                rows[k]['label'] = old
            else:  # fetched comments have no old label
                dropped['no_old_label'] += 1
                del rows[k]
    synthetic = {r['row'] for r in csv.DictReader(SYNTH.open())}
    n_synth = sum(1 for (src, ref) in rows if src == 'train' and ref in synthetic)
    if args.synthetic == 'exclude':
        for k in [k for k in rows if k[0] == 'train' and k[1] in synthetic]:
            del rows[k]
        dropped['synthetic'] = n_synth

    texts = {}
    for k in list(rows):
        texts[k] = model_text(text_of(*k))
        if not texts[k]:
            dropped['empty_after_cleaning'] += 1
            del rows[k]
    texts = {k: texts[k] for k in rows}
    mix_without_semeval = label_mix(rows)
    semeval_info = None
    if args.semeval:
        sv, sv_dropped, sv_in = collect_semeval(old_v06=args.old_v06, guide_v07=args.guide_v07)
        existing = {norm(t) for t in texts.values()}
        for k in [k for k in sv if norm(sv[k]['text']) in existing]:
            del sv[k]
            sv_dropped['duplicate_of_existing_training_row'] += 1
        before_balance = dict(rows)
        before_balance.update(sv)
        mix_before = label_mix(before_balance)
        rows.update(sv)
        texts.update({k: v.pop('text') for k, v in sv.items()})
        sv_dropped.update(cap_hinglish_negatives(rows, random.Random(args.seed + 2)))
        texts = {k: texts[k] for k in rows}
        semeval_info = {
            'input': dict(n_in_total(sv_in)),
            'dropped': dict(sv_dropped),
            'kept': dict(Counter(rows[k]['origin'] for k in rows if k[0] == 'semeval')),
            'label_by_lang_without_semeval': mix_without_semeval,
            'label_by_lang_before_balance': mix_before,
            'label_by_lang_after_balance': label_mix(rows),
        }
    v3_info = None
    if args.v3pool:
        v3, v3_dropped, v3_changes = collect_v3({norm(t) for t in texts.values()}, args.guide_v07)
        rows.update(v3)
        texts.update({k: v.pop('text') for k, v in v3.items()})
        v3_info = {
            'kept': len(v3),
            'label_changes': v3_changes,
            'dropped': dict(v3_dropped),
            'label_by_lang': label_mix(v3),
        }
    v5_info = None
    if args.v5pool:
        v5, v5_dropped, v5_changes = collect_v5({norm(t) for t in texts.values()}, args.guide_v07)
        rows.update(v5)
        texts.update({k: v.pop('text') for k, v in v5.items()})
        v5_info = {
            'kept': len(v5),
            'label_changes': v5_changes,
            'dropped': dict(v5_dropped),
            'label_by_lang': label_mix(v5),
        }
    old_v06_info = None
    if args.old_v06:
        ch = old_v06_changes()
        old_v06_info = {
            'revisions_changed': len(ch),
            'in_this_set': sum(k in rows for k in ch),
            'by_new_label_in_set': dict(Counter(ch[k] for k in ch if k in rows)),
        }
    v07_info = None
    if args.guide_v07:
        ch = v07_changes()
        v07_info = {
            'revisions_changed': len(ch),
            'in_this_set': sum(k in rows for k in ch),
            'by_source_in_set': dict(Counter(k[0] for k in ch if k in rows)),
            'by_new_label_in_set': dict(Counter(ch[k] for k in ch if k in rows)),
        }
    gold_norm = {norm(g['text']) for g in gold_rows().values()}
    # emoji-only texts normalise to '' under norm(); pool_v3.py already checked those against gold
    overlap = [k for k, t in texts.items() if norm(t) and norm(t) in gold_norm]
    assert not overlap, f'{len(overlap)} rows match a gold comment'

    rng = random.Random(args.seed)
    strata = lambda k: (rows[k]['lang'], rows[k]['label'])  # noqa: E731
    val = stratified_take(rows, strata, VAL_SHARE, rng)
    train = set(rows) - val
    if args.frac < 1:
        train = stratified_take(train, strata, args.frac, random.Random(args.seed + 1))
    assert not (train & val)

    name = (
        f"stage4_{args.labels}_{args.synthetic}{'_semeval' if args.semeval else ''}"
        f"{'_r07' if args.guide_v07 else '_r06' if args.old_v06 else ''}"
        f"{'_v3' if args.v3pool else ''}{f'x{args.v3_repeat}' if args.v3_repeat > 1 else ''}"
        f"{'_v5' if args.v5pool else ''}_f{args.frac:g}"
    )
    copies = lambda k: args.v3_repeat if rows[k]['origin'] == 'v3pool' else 1  # noqa: E731
    train_written = [k for k in sorted(train) for _ in range(copies(k))]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f'{name}.csv'
    keys = train_written + sorted(val)
    with out.open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['text', 'label', 'lang', 'split', 'source', 'ref', 'origin'])
        for k in keys:
            r = rows[k]
            w.writerow(
                [
                    texts[k],
                    r['label'],
                    r['lang'],
                    'val' if k in val else 'train',
                    k[0],
                    k[1],
                    r['origin'],
                ]
            )

    def dist(ks):
        by_lang = defaultdict(Counter)
        for k in ks:
            by_lang[rows[k]['lang']][rows[k]['label']] += 1
            by_lang['ALL'][rows[k]['label']] += 1
        return {
            lang: {
                'n': sum(c.values()),
                **{lab: f'{c[lab]} ({c[lab] / sum(c.values()):.0%})' for lab in CLASSES},
            }
            for lang, c in sorted(by_lang.items())
        }

    summary = {
        'name': name,
        'args': vars(args),
        'rows': len(keys),
        'train': len(train_written),
        'train_unique': len(train),
        'val': len(val),
        'v3_repeat': args.v3_repeat,
        'origin': dict(Counter(rows[k]['origin'] for k in keys)),
        'origin_train_written': dict(Counter(rows[k]['origin'] for k in train_written)),
        'origin_val': dict(Counter(rows[k]['origin'] for k in val)),
        'synthetic_flagged_rows_in_set_before_filter': n_synth,
        'dropped': dict(dropped),
        'cleaning': 'backend/src/onnx_model.normalise (same as serving)',
        'semeval': semeval_info,
        'v3pool': v3_info,
        'v5pool': v5_info,
        'old_rows_revised_to_v0.6': old_v06_info,
        **({'rows_revised_to_v0.7': v07_info} if args.guide_v07 else {}),
        'label_by_lang_train': dist(train_written),
        'label_by_lang_val': dist(val),
        'min_class_share_train': round(
            min(Counter(rows[k]['label'] for k in train_written)[c] for c in CLASSES) / len(train_written), 3
        ),
    }
    (ROOT / 'reports' / f'trainset_{name}.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(
        f'{out.relative_to(ROOT)}: {len(train_written):,} train rows ({len(train):,} unique) + {len(val):,} val'
    )
    print(f"origin {summary['origin']}; dropped {dict(dropped)}")
    if semeval_info:
        print(f"semeval: input {semeval_info['input']}; dropped {semeval_info['dropped']}")
    print(f"{'lang':10s} {'n':>7s}  " + '  '.join(f'{c:>14s}' for c in CLASSES))
    for lang, d in summary['label_by_lang_train'].items():
        print(f"{lang:10s} {d['n']:7d}  " + '  '.join(f'{d[c]:>14s}' for c in CLASSES))


if __name__ == '__main__':
    main()
