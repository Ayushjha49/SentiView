"""
self_label.py: in-session labelling of the non-English rows (Stage 2b).

The in-session LLM annotator works through the rows in batches. Each batch is
saved as soon as it is labelled, so a session that stops (usage limit,
context reset) loses nothing; the next session continues with `next`.

    venv/bin/python scripts/relabel/self_label.py next [--n 100] [--gold-dev]
        writes data/relabel/self_batches/<id>.json and prints the batch as
        numbered lines (text only; no old label, no model prediction)
    venv/bin/python scripts/relabel/self_label.py save <id> <answers.tsv>
        answers: one line per item, "<n>\\t<sentiment>\\t<lang>[\\t<flags>]"
        sentiment: pos | neg | neu | mix | skip   flags: X (sarcasm), U (unsure)
    venv/bin/python scripts/relabel/self_label.py kappa      gold-dev agreement
    venv/bin/python scripts/relabel/self_label.py status

Production order is a fixed shuffle of the in-scope rows, so any prefix is a
random sample. --gold-dev serves the non-English gold-dev items (shuffled, no
video title) for validation; their answers go to self_gold_dev.jsonl.

Outputs (gitignored, no text): data/relabel/self_labels.jsonl, self_gold_dev.jsonl
Report (committed): reports/relabel_self_validation.json
"""
import argparse
import datetime as dt
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (LANGS, RELABEL, ROOT, append_jsonl, gold_rows, gold_split,  # noqa: E402
                    guide_contaminated_gold_ids, kappa, read_jsonl, scope_rows, text_of)

BATCHES = RELABEL / 'self_batches'
LABELS = RELABEL / 'self_labels.jsonl'
GOLD_DEV = RELABEL / 'self_gold_dev.jsonl'
REPORT = ROOT / 'reports' / 'relabel_self_validation.json'
SHORT = {'pos': 'positive', 'neg': 'negative', 'neu': 'neutral', 'mix': 'mixed', 'skip': 'skip'}
# Gold items whose gold label was displayed in this project's working sessions
# after gold was final (error analysis sample, emoji-fix flips); reported
# separately because the annotator may remember them.
SEEN_WITH_LABEL = set('''g001 g009 g032 g050 g053 g060 g062 g069 g070 g071 g077 g090 g096 g097 g100
g125 g136 g148 g149 g158 g161 g167 g171 g192 g196 g197 g202 g207 g208 g209 g211 g212 g215 g229 g230
g242 g256 g261 g271 g285 g300 g301 g329 g342 g347 g354 g355 g364 g366 g375 g395 g398 g399 g401 g407
g413 g426 g450 g460 g464 g480 g487 g493 g494 g500 g524 g527 g530 g539 g551 g556 g559 g577 g578 g588
g623 g627 g633 g642 g647 g185 g238 g259 g266 g280 g337 g385 g451 g511 g531 g562'''.split())


def done_keys():
    return {(r['source'], str(r['ref'])) for r in read_jsonl(LABELS)}


def gold_dev_items():
    split = gold_split()
    skip = guide_contaminated_gold_ids()
    items = [g for g in gold_rows().values()
             if split[g['item_id']] == 'dev' and g['lang'] != 'en' and g['item_id'] not in skip]
    random.Random(11).shuffle(items)
    return items


def cmd_next(args):
    import shutil
    if shutil.disk_usage(ROOT).free < 2 * 1024 ** 3:
        sys.exit('less than 2 GB free disk; stopping')
    BATCHES.mkdir(parents=True, exist_ok=True)
    if args.gold_dev:
        done = {r['item_id'] for r in read_jsonl(GOLD_DEV)}
        refs = [('gold', g['item_id']) for g in gold_dev_items() if g['item_id'] not in done][:args.n]
        bid = f'golddev_{len(done):04d}'
    else:
        done = done_keys()
        rows = scope_rows('self')
        random.Random(7).shuffle(rows)
        refs = [(r['source'], r['ref']) for r in rows if (r['source'], r['ref']) not in done][:args.n]
        bid = f'b{len(done):06d}'
    if not refs:
        print('nothing left')
        return
    (BATCHES / f'{bid}.json').write_text(json.dumps({'refs': refs}))
    print(f'batch {bid} ({len(refs)} items)')
    for n, (src, ref) in enumerate(refs, 1):
        print(f'{n}\t{" ".join(text_of(src, ref).split())}')


def cmd_save(args):
    refs = json.loads((BATCHES / f'{args.batch}.json').read_text())['refs']
    answers = {}
    for line in Path(args.answers).read_text().splitlines():
        if not line.strip():
            continue
        parts = line.split('\t')
        n, sent, lang = int(parts[0]), SHORT[parts[1].strip()], parts[2].strip()
        if lang not in LANGS:
            sys.exit(f'line {n}: unknown language {lang}')
        flags = parts[3].strip() if len(parts) > 3 else ''
        answers[n] = (sent, lang, flags)
    missing = [n for n in range(1, len(refs) + 1) if n not in answers]
    if missing:
        sys.exit(f'missing answers for items {missing[:10]}; nothing saved')
    now = dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')
    if args.batch.startswith('golddev'):
        append_jsonl(GOLD_DEV, [{'item_id': ref, 'sentiment': answers[n][0], 'lang': answers[n][1],
                                 'flags': answers[n][2], 'batch': args.batch, 'at': now}
                                for n, (_, ref) in enumerate(refs, 1)])
    else:
        done = done_keys()
        append_jsonl(LABELS, [{'source': src, 'ref': ref, 'sentiment': answers[n][0], 'lang': answers[n][1],
                               'flags': answers[n][2], 'batch': args.batch, 'at': now}
                              for n, (src, ref) in enumerate(refs, 1) if (src, str(ref)) not in done])
    (BATCHES / f'{args.batch}.json').unlink()   # batch file holds no text, but is no longer needed
    print(f'saved {len(refs)} labels from {args.batch}')


def cmd_kappa(_):
    gold = gold_rows()
    rows = read_jsonl(GOLD_DEV)
    out = {'note': 'non-English gold-dev, raw text, no video title; kappa over sentiment incl. mixed. '
                   'Caveat: the gold labels partly come from an earlier pass by the same kind of annotator '
                   '(pass A), so this is not a fully independent check; the owner-decided subset is.',
           'groups': {}}
    groups = defaultdict(list)
    for r in rows:
        g = gold[r['item_id']]
        groups[g['lang']].append((r, g))
        groups['ALL non-English'].append((r, g))
        groups['ALL, not seen with label'].append((r, g)) if r['item_id'] not in SEEN_WITH_LABEL else None
        if g['source'].startswith('owner'):
            groups['ALL, owner-decided gold'].append((r, g))
    for name, pairs in groups.items():
        y = [g['sentiment'] for _, g in pairs]
        p = [r['sentiment'] for r, _ in pairs]
        out['groups'][name] = {
            'n': len(pairs), 'sentiment_kappa': round(kappa(y, p), 3),
            'sentiment_agreement': round(sum(a == b for a, b in zip(y, p)) / len(y), 3),
            'lang_agreement': round(sum(r['lang'] == g['lang'] for r, g in pairs) / len(pairs), 3),
            'disagreements': [f"{g['item_id']}: gold {g['sentiment']} / mine {r['sentiment']}"
                              for r, g in pairs if r['sentiment'] != g['sentiment']] if name in gold_langs() else None,
        }
        print(f"{name:28s} n={len(pairs):3d}  kappa {out['groups'][name]['sentiment_kappa']:.3f}  "
              f"agree {out['groups'][name]['sentiment_agreement']:.3f}  "
              f"lang {out['groups'][name]['lang_agreement']:.3f}")
    REPORT.write_text(json.dumps(out, indent=2))


def gold_langs():
    return set(LANGS)


def cmd_status(_):
    rows = scope_rows('self')
    done = done_keys()
    n_done = sum((r['source'], r['ref']) in done for r in rows)
    batches = {r['batch'] for r in read_jsonl(LABELS)}
    print(f'self scope {len(rows)}, labelled {n_done} ({n_done / len(rows):.1%}) in {len(batches)} batches, left {len(rows) - n_done}; '
          f'gold-dev answers {len(read_jsonl(GOLD_DEV))}/{len(gold_dev_items())}')


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    n = sub.add_parser('next')
    n.add_argument('--n', type=int, default=100)
    n.add_argument('--gold-dev', action='store_true')
    s = sub.add_parser('save')
    s.add_argument('batch')
    s.add_argument('answers')
    sub.add_parser('kappa')
    sub.add_parser('status')
    args = ap.parse_args()
    {'next': cmd_next, 'save': cmd_save, 'kappa': cmd_kappa, 'status': cmd_status}[args.cmd](args)


if __name__ == '__main__':
    main()
