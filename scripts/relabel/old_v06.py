"""
old_v06.py: bring the old training rows (labelled before docs/LABELING_GUIDE.md v0.6) in line
with the v0.6 rules. Gold is never touched.

    venv/bin/python scripts/relabel/old_v06.py candidates     # keyword search -> candidates file
    venv/bin/python scripts/relabel/old_v06.py next [--n 100]  # prints a batch: n, label, rule, text
    venv/bin/python scripts/relabel/old_v06.py save <batch> <answers.tsv>
        answers: "<n>\\t<keep|pos|neg|neu|mix|skip>[\\t<rule>]", one line per item; the rule
        (welcome, prayer_wish, patriotic, disaster, tiebreak) defaults to the first rule matched
    venv/bin/python scripts/relabel/old_v06.py report         # counts -> reports/old_labels_v06.json

Old rows: the API, in-session and hard-English labels of the college YouTube set
(scripts/train/build_trainset.collect) and the SemEval Hinglish tweets (collect_semeval).
The v3 rows were revised to v0.6 separately (data/relabel/v3_labels_v06.jsonl).

Candidates: a row matches a v0.6 rule by keywords and its label differs from what the rule
would give. Each candidate is read by the in-session annotator, who sees the current label
and the rule, and keeps the label or changes it under the full guide (a keyword match is
only a hint: "praying for his downfall" stays negative). The v0.6 rules:
  welcome      "Welcome to Nepal / our country / <place>", "swagat cha" -> Positive
  prayer_wish  a prayer or wish for someone's good ("god bless", "best of luck",
               "get well soon", "bhagwan ... raksha") -> Positive
  patriotic    patriotic slogans ("Jai Nepal", "Jai Hind", "Vande Mataram") -> Positive
  disaster     distress about a real disaster or tragedy (flood, earthquake, accident)
               -> Negative; a prayer for the victims stays Positive
  tiebreak     sadness, nostalgia or a story with explicit praise, labelled Neutral or Mixed:
               the neutral part does not cancel the praise -> Positive (only criticism makes Mixed)

Outputs (gitignored, no text): data/relabel/old_v06_candidates.csv, data/relabel/old_labels_v06.jsonl
(one record per candidate read: old and new label, rule). build_trainset.py --old-v06 applies
the changed ones. Report (committed, counts only): reports/old_labels_v06.json.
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
from common import OLD_REVISIONS, RELABEL, ROOT, append_jsonl, read_jsonl, text_of  # noqa: E402

CANDIDATES = RELABEL / 'old_v06_candidates.csv'
BATCHES = RELABEL / 'self_batches'
REPORT = ROOT / 'reports' / 'old_labels_v06.json'
SHORT = {'pos': 'positive', 'neg': 'negative', 'neu': 'neutral', 'mix': 'mixed', 'skip': 'skip'}

RULES = {  # rule: (keyword pattern on lowercased text, the label the rule gives)
    'welcome': (
        r'\bwel+come (to|in) (nepal|our (country|nepal|desh)|my (country|nepal)|india|bharat|kathmandu'
        r'|pokhara|hamro)|\bswagat(am)? (cha|xa|chha|hai)|\bswagatam\b',
        'positive',
    ),
    'prayer_wish': (
        r'\bgod bless|\bbless (you|u|him|her|them)\b|\bmay (god|bhagwan|lord)|\bbhagw?aa?n\b.*\b(raksha|rakhun'
        r'|rakhos|bless|kripa|bhala|sath)|\bbest of luck\b|\bgood luck\b|\ball the best\b|\bs[uh]+bh?a?kaa?mana'
        r'|\bshubh ?kamna|\bget well soon|\bspeedy recovery|\bstay safe|\bpray(ing)? for\b|\bprayers?\b'
        r'|\bduaa?\b|\bhope (you|u|he|she|they|it)\b.{0,40}\b(well|recover|happy|safe|better|success|succeed)',
        'positive',
    ),
    'patriotic': (
        r'\bja[iy] (nepal|hind|bharat|nepali)\b|\b[vb]ande ?mataram\b|\bbharat mata ki ja[iy]\b'
        r'|\b(nepal|hindustan|india) zindabad\b|\bja[iy] desh\b',
        'positive',
    ),
    'disaster': (
        r'\bflood|\bearthquake|\bbhukamp|\bbaa?dhi\b|\bpahiro|\blandslide|\btsunami|\bcyclone|\bplane crash'
        r'|\b(bus|car|road|train) (accident|crash)|\bdurghatana|\bdeath toll|\blost (their|his|her|our) '
        r'(lives|life|homes?)|\bvictims?\b|\btragedy\b|\btragic\b',
        'negative',
    ),
}
SAD = (
    r'\b(miss(ing|ed)?|cried|crying|cry|tears|rula (diya|dia)|ruwayo|runu|nostalgi\w*|childhood|old days'
    r'|purana din|sad|emotional|dukha|heart ?touching|goosebumps|rip)\b'
)
PRAISE = (
    r'\b(best|great|love|loved|amazing|beautiful|ramro|sundar|mitho|awesome|legend|thank\w*|dhanyabad'
    r'|dhanyawad|superb|excellent|masterpiece|wonderful|lajawab|kamaal|kamal)\b'
)


def old_rows():
    """{(source, ref): {label, origin, text}} for every old row (mixed and skip included)."""
    import build_trainset as B

    rows = {k: {**v, 'text': text_of(*k)} for k, v in B.collect().items()}
    sv, _, _ = B.collect_semeval(keep_all_labels=True)
    rows.update(sv)
    return rows


def matched_rules(text, label):
    t = text.lower()
    out = [r for r, (rx, want) in RULES.items() if re.search(rx, t) and label != want]
    if label in ('neutral', 'mixed') and re.search(SAD, t) and re.search(PRAISE, t):
        out.append('tiebreak')
    return out


def cmd_candidates(_):
    rows = old_rows()
    out = []
    for (src, ref), r in sorted(rows.items()):
        if r['label'] == 'skip':
            continue
        rules = matched_rules(r['text'], r['label'])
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
    print(f'{len(out)} candidates -> {CANDIDATES.relative_to(ROOT)}')
    print(Counter(c['rules'].split()[0] for c in out))


def candidates():
    return list(csv.DictReader(CANDIDATES.open()))


def done():
    return (
        {(r['source'], str(r['ref'])) for r in read_jsonl(OLD_REVISIONS)} if OLD_REVISIONS.exists() else set()
    )


def cmd_next(args):
    BATCHES.mkdir(parents=True, exist_ok=True)
    d = done()
    todo = [c for c in candidates() if (c['source'], c['ref']) not in d][: args.n]
    if not todo:
        print('nothing left')
        return
    bid = f'o06_{len(d):05d}'
    (BATCHES / f'{bid}.json').write_text(json.dumps({'refs': [[c['source'], c['ref']] for c in todo]}))
    rows = old_rows()
    print(f'batch {bid} ({len(todo)} items)')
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
        rule = a[1] if len(a) > 1 and a[1] else c['rules'].split()[0]
        if rule not in list(RULES) + ['tiebreak', 'other']:
            sys.exit(f'item {n}: unknown rule {rule}')
        recs.append(
            {
                'source': k[0],
                'ref': k[1],
                'origin': c['origin'],
                'old': c['label'],
                'new': new,
                'rule': rule if new != c['label'] else None,
                'matched': c['rules'],
                'batch': args.batch,
                'at': now,
            }
        )
    append_jsonl(OLD_REVISIONS, recs)
    (BATCHES / f'{args.batch}.json').unlink()
    print(f'saved {len(recs)} ({sum(r["new"] != r["old"] for r in recs)} changed)')


def cmd_report(_):
    recs = read_jsonl(OLD_REVISIONS)
    changed = [r for r in recs if r['new'] != r['old']]
    out = {
        'date': dt.date.today().isoformat(),
        'guide': 'docs/LABELING_GUIDE.md v0.6',
        'scope': 'old training rows (college YouTube set: API, in-session, hard-English labels; SemEval '
        'Hinglish tweets); gold untouched; v3 rows revised separately',
        'candidates': len(candidates()),
        'read': len(recs),
        'changed': len(changed),
        'candidates_by_first_rule': dict(Counter(c['rules'].split()[0] for c in candidates())),
        'changed_by_rule': dict(Counter(r['rule'] for r in changed).most_common()),
        'changed_by_rule_and_direction': {
            rule: dict(Counter(f"{r['old']}->{r['new']}" for r in changed if r['rule'] == rule).most_common())
            for rule in sorted({r['rule'] for r in changed})
        },
        'changed_by_origin': dict(Counter(r['origin'] for r in changed).most_common()),
        'kept_by_first_rule': dict(Counter(r['matched'].split()[0] for r in recs if r['new'] == r['old'])),
        'note': 'Keyword candidates were each read in full; a match is only a hint. Mixed and skip results '
        'leave the training set (three classes).',
    }
    REPORT.write_text(json.dumps(out, indent=2) + '\n')
    print(json.dumps(out, indent=2))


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
