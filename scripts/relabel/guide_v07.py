"""
guide_v07.py: bring the training labels in line with docs/LABELING_GUIDE.md v0.7. Gold is never touched.

    venv/bin/python scripts/relabel/guide_v07.py candidates     # emoji rule (automatic) + keyword candidates
    venv/bin/python scripts/relabel/guide_v07.py next [--n 100]  # prints a batch: n, label, rule, text
    venv/bin/python scripts/relabel/guide_v07.py save <batch> <answers.tsv>
        answers: "<n>\\t<keep|pos|neg|neu|mix|skip>", one line per item
    venv/bin/python scripts/relabel/guide_v07.py report          # counts -> reports/labels_v07.json

Rows covered:
  - the old rows (college YouTube set and SemEval Hinglish), with the v0.6 revisions applied;
  - the v3 rows, with their final labels;
  - the v5 rows, with their first-pass labels.
Items the owner spot-checked (v3 and v5 rounds) are left out: the owner's answer wins.

The v0.7 rules:
  emoji      emoji-only comments: backend/src/onnx_model.emoji_only_label (rule 5). Applied
             automatically where it gives a label that differs from the current one; where it
             gives none, the hand label stays.
  mockery    laughter-marked (😂 🤣 😆 😹) comments labelled Negative: Negative only with an
             explicit insult or abusive words; jokes, teasing and sarcasm without one -> Neutral.
             Plain criticism that happens to carry 😂 stays Negative.
  insult     laughter-marked comments labelled Neutral/Positive that contain an insult word
             (v5 rows: with or without laughter): Negative if the insult is aimed at someone.
  plea       a supportive plea on behalf of a specific person -> Positive.
  milestone  like/subscribe/share calls, support for a channel or a song, views or subscriber
             milestones, labelled Positive: Neutral unless something is also praised.
Keyword candidates are each read in full by the in-session annotator; a match is only a hint.

Outputs (gitignored, no text): data/relabel/v07_candidates.csv, data/relabel/labels_v07.jsonl
(one record per row decided: old and new label, rule). build_trainset.py --guide-v07 applies the
changed ones. Report (committed, counts only): reports/labels_v07.json.
"""

import argparse
import csv
import datetime as dt
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'train'))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'backend'))
from common import (  # noqa: E402
    GUIDE_V07,
    RELABEL,
    ROOT,
    V3_SPOT_ROUNDS,
    V5_LABELS,
    V5_SPOT_ITEMS,
    append_jsonl,
    read_jsonl,
    text_of,
    v3_final_labels,
    v5_comments,
)

from src.onnx_model import emoji_only_label  # noqa: E402

CANDIDATES = RELABEL / 'v07_candidates.csv'
BATCHES = RELABEL / 'self_batches'
REPORT = ROOT / 'reports' / 'labels_v07.json'
SHORT = {'pos': 'positive', 'neg': 'negative', 'neu': 'neutral', 'mix': 'mixed', 'skip': 'skip'}
LABELS = ('positive', 'negative', 'neutral', 'mixed')

LAUGH = re.compile('[😂🤣😆😹]')
INSULT = re.compile(
    r'\b(muji|mujhi|muzi|mg|mula|mulaa|machikne|randi|rando|bhalu|kukur|gadha|gadhe|gadhaa|ullu|chutiya|chutiye'
    r'|chu+tiy\w*|bsdk|bhosdi\w*|madarchod|mc|bc|behenchod|gandu|harami|haramkhor|kamina|kamine|kutta|kutte'
    r'|kutiya|sala|saala|saale|sale|pagal|paagal|idiot|stupid|dumb|moron|fool|loser|clown|nalayak|bewakoof'
    r'|bewkoof|besharam|ghatiya|gu|lado|puti|jatha|lampat|nikamma|ganwar|gawar|bakchod|chapal|thukka|fuck\w*'
    r'|shit|bitch|bastard|asshole|retard\w*|bhikari|bhikhari|chor|dalla|dallo|jhole|bhadwa|bhadwe|tatti|lukkha'
    r'|nautanki|jokers?|buddhu|budhu|hijra|chakka)\b'
)
PLEA = re.compile(
    r'(give (him|her|them|this \w+) (a|one|another) (chance|try)|(one|ek|euta|auta) (more )?(chance|mauka)'
    r'|\bmauka (deu|dinu|dim|diu|dinus|dyau|dey|de)\b|\bchance (deu|dinu|dim|diu|dinus|do|de|dijiye)\b'
    r'|support (him|her|them|this (contestant|guy|girl|boy|singer|artist|player))|\b(lai|lae) support'
    r'|\bsath (deu|dinu|dim|dinus|dinuhola)\b|\bsaath (deu|dinu|dim|dinus|dinuhola|do|dijiye)\b'
    r'|\bvote (for|gar|garau|garum|garnu|garnus|deu|dinu)\b|\bforgive (him|her|them)\b|\bmaaf (gar|kar)\w*'
    r'|\bmaf (gar|kar)\w*)',
    re.I,
)
MILESTONE = re.compile(
    r'(subscri\w*|\blike (and|&|,) (share|subscribe|comment)|\blike gar\w*|share gar\w*|\bsupport (gar|kar)\w*'
    r'|\b(let.?s|lets) (all )?(support|make|reach|take)|\bsabai (mile|mili|milera)|\b\d+(\.\d+)? ?(k|m|million'
    r'|lakh|crore|b|billion)\b|\bmillion|\bviews?\b|purai (dim|dinu|deu|dau)|puryau|puraun|purau|\btrending'
    r'|\bviral (banau|bana|garau|garum))',
    re.I,
)
RULES = ('emoji', 'mockery', 'insult', 'plea', 'milestone')


def owner_checked():
    out = set()
    for items, _ in V3_SPOT_ROUNDS:
        if items.exists():
            out |= {('v3pool', r['item_id'][2:]) for r in read_jsonl(items)}
    if V5_SPOT_ITEMS.exists():
        out |= {('v5pool', r['item_id'][2:]) for r in read_jsonl(V5_SPOT_ITEMS)}
    return out


def all_rows():
    """{(source, ref): {label, origin, text}} for every training row the v0.7 revision covers."""
    import build_trainset as B

    rows = {k: {**v, 'text': text_of(*k)} for k, v in B.collect(old_v06=True).items()}
    sv, _, _ = B.collect_semeval(old_v06=True, keep_all_labels=True)
    rows.update(sv)
    v3_text = {r['comment_id']: r['text'] for r in read_jsonl(B.V3_POOL)}
    v3, _ = v3_final_labels()
    for ref, r in v3.items():
        rows[('v3pool', ref)] = {'label': r['sentiment'], 'origin': 'v3pool', 'text': v3_text[ref]}
    v5_text = v5_comments()
    for r in read_jsonl(V5_LABELS):
        rows[('v5pool', r['ref'])] = {
            'label': r['sentiment'],
            'origin': 'v5pool',
            'text': v5_text[r['ref']]['text'],
        }
    for k in owner_checked():
        rows.pop(k, None)
    return rows


def matched_rules(text, label, source=''):
    t = ' '.join(str(text).split())
    low = t.lower()
    out = []
    if LAUGH.search(t) and re.search(r'[^\W\d_]', t):  # has letters (emoji-only is the emoji rule)
        if label == 'negative':
            out.append('mockery')
        elif label in ('neutral', 'positive') and INSULT.search(low):
            out.append('insult')
    elif source == 'v5pool' and label in ('neutral', 'positive') and INSULT.search(low):
        out.append('insult')  # v5: every insult read again, with or without laughter
    if label in ('neutral', 'mixed') and PLEA.search(low):
        out.append('plea')
    if label == 'positive' and MILESTONE.search(low):
        out.append('milestone')
    return out


def cmd_candidates(_):
    rows = all_rows()
    out, auto = [], []
    now = dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')
    latest = (
        {(r['source'], str(r['ref'])): r['new'] for r in read_jsonl(GUIDE_V07)} if GUIDE_V07.exists() else {}
    )
    for (src, ref), r in sorted(rows.items()):
        if r['label'] not in LABELS:
            continue
        lex = emoji_only_label(r['text'])
        if lex is not None:
            # re-applied when the lexicon changes: compare with the label after earlier revisions
            if lex != latest.get((src, ref), r['label']):
                auto.append(
                    {
                        'source': src,
                        'ref': ref,
                        'origin': r['origin'],
                        'old': r['label'],
                        'new': lex,
                        'rule': 'emoji',
                        'matched': 'emoji',
                        'batch': 'auto',
                        'at': now,
                    }
                )
            continue
        rules = matched_rules(r['text'], r['label'], src)
        if rules:
            out.append(
                {
                    'source': src,
                    'ref': ref,
                    'origin': r['origin'],
                    'label': r['label'],
                    'rules': ' '.join(rules),
                }
            )
    with CANDIDATES.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['source', 'ref', 'origin', 'label', 'rules'])
        w.writeheader()
        w.writerows(out)
    if auto:
        append_jsonl(GUIDE_V07, auto)
    print(f'emoji rule: {len(auto)} labels changed automatically -> {GUIDE_V07.relative_to(ROOT)}')
    print(f'{len(out)} candidates to read -> {CANDIDATES.relative_to(ROOT)}')
    print(Counter((c['rules'].split()[0], c['origin']) for c in out))


def candidates():
    return list(csv.DictReader(CANDIDATES.open()))


def done():
    return {(r['source'], str(r['ref'])) for r in read_jsonl(GUIDE_V07)} if GUIDE_V07.exists() else set()


def cmd_next(args):
    BATCHES.mkdir(parents=True, exist_ok=True)
    d = done()
    todo = [c for c in candidates() if (c['source'], c['ref']) not in d][: args.n]
    if not todo:
        print('nothing left')
        return
    bid = f'o07_{len(d):05d}'
    (BATCHES / f'{bid}.json').write_text(json.dumps({'refs': [[c['source'], c['ref']] for c in todo]}))
    rows = all_rows()
    left = len([c for c in candidates() if (c['source'], c['ref']) not in d])
    print(f'batch {bid} ({len(todo)} items, {left} left before it)')
    for n, c in enumerate(todo, 1):
        text = ' '.join(rows[(c['source'], c['ref'])]['text'].split())
        print(f"{n}\t{c['label']}\t{c['rules']}\t{text}")


def cmd_save(args):
    refs = [tuple(x) for x in json.loads((BATCHES / f'{args.batch}.json').read_text())['refs']]
    cand = {(c['source'], c['ref']): c for c in candidates()}
    answers = {}
    for line in Path(args.answers).read_text().splitlines():
        if line.strip():
            parts = [p.strip() for p in line.split('\t')]
            answers[int(parts[0])] = parts[1:]
    missing = [n for n in range(1, len(refs) + 1) if n not in answers]
    if missing:
        sys.exit(f'missing answers for items {missing[:10]}; nothing saved')
    now = dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')
    recs = []
    for n, k in enumerate(refs, 1):
        c, a = cand[k], answers[n]
        new = c['label'] if a[0] == 'keep' else SHORT[a[0]]
        recs.append(
            {
                'source': k[0],
                'ref': k[1],
                'origin': c['origin'],
                'old': c['label'],
                'new': new,
                'rule': c['rules'].split()[0] if new != c['label'] else None,
                'matched': c['rules'],
                'batch': args.batch,
                'at': now,
            }
        )
    append_jsonl(GUIDE_V07, recs)
    (BATCHES / f'{args.batch}.json').unlink()
    print(f'saved {len(recs)} ({sum(r["new"] != r["old"] for r in recs)} changed)')


def cmd_report(_):
    recs = read_jsonl(GUIDE_V07)
    last = list({(r['source'], str(r['ref'])): r for r in recs}.values())  # later records win
    changed = [r for r in last if r['new'] != r['old']]
    read = [r for r in recs if r['batch'] != 'auto']
    cands = candidates()
    out = {
        'date': dt.date.today().isoformat(),
        'guide': 'docs/LABELING_GUIDE.md v0.7',
        'scope': 'old training rows (v0.6 revisions applied), v3 rows (final labels), v5 rows (first pass); '
        'owner spot-checked items left out; gold untouched',
        'emoji_rule_automatic_changes': sum(1 for r in changed if r['batch'] == 'auto'),
        'candidates_to_read': len(cands),
        'read': len(read),
        'changed': len(changed),
        'candidates_by_first_rule': dict(Counter(c['rules'].split()[0] for c in cands)),
        'changed_by_rule': dict(Counter(r['rule'] for r in changed).most_common()),
        'changed_by_rule_and_direction': {
            rule: dict(Counter(f"{r['old']}->{r['new']}" for r in changed if r['rule'] == rule).most_common())
            for rule in sorted({r['rule'] for r in changed})
        },
        'changed_by_rule_and_origin': {
            rule: dict(Counter(r['origin'] for r in changed if r['rule'] == rule).most_common())
            for rule in sorted({r['rule'] for r in changed})
        },
        'kept_by_first_rule': dict(Counter(r['matched'].split()[0] for r in read if r['new'] == r['old'])),
        'note': 'The emoji rule is applied by the app lexicon; keyword candidates were each read in full. '
        'Mixed and skip results leave the training set (three classes).',
    }
    REPORT.write_text(json.dumps(out, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps(out, indent=2, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('candidates')
    n = sub.add_parser('next')
    n.add_argument('--n', type=int, default=100)
    s = sub.add_parser('save')
    s.add_argument('batch')
    s.add_argument('answers')
    sub.add_parser('report')
    args = ap.parse_args()
    {'candidates': cmd_candidates, 'next': cmd_next, 'save': cmd_save, 'report': cmd_report}[args.cmd](args)


if __name__ == '__main__':
    main()
