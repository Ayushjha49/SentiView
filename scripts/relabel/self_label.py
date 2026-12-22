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
    venv/bin/python scripts/relabel/self_label.py sample-hard [--n 2000]
        stratified sample of API rows below the confidence bar (hard English)
    venv/bin/python scripts/relabel/self_label.py next --pool hard_en [--n 100]
        serves that sample blind (no API label, no old label); `save` sends its
        answers to hard_en_labels.jsonl; `hard-report` writes the agreement report
    venv/bin/python scripts/relabel/self_label.py next --pool semeval [--n 100]
        SemEval-2020 SentiMix Hinglish tweets from the relabel pool built by
        scripts/data/semeval_hinglish.py, in its fixed shuffled order, blind (no SemEval
        label, no model prediction); `save` sends the answers to
        data/external/semeval2020/self_labels.jsonl; `semeval-report` writes agreement
        counts (no text) to reports/semeval_hinglish_relabel.json

    venv/bin/python scripts/relabel/self_label.py next --pool v3 [--n 100]
        MuRIL v3 comments (scripts/data/pool_v3.py select: 2,000 new YouTube comments from
        channels without gold comments), in the selection's shuffled order, shown with the
        video title, blind (no model prediction, no selection reason); answers go to
        data/relabel/v3_labels.jsonl
    venv/bin/python scripts/relabel/self_label.py next --pool v3check [--n 100]
        the second, independent pass on the 200 rows marked check=1 (in a different order);
        answers go to data/relabel/v3_check_labels.jsonl; pool_v3.py report gives kappa
    venv/bin/python scripts/relabel/self_label.py next --pool v5 [--n 100]
    venv/bin/python scripts/relabel/self_label.py next --pool v5check [--n 100]
        the same for the v5 round (scripts/data/pool_v5.py select: 1,500 Roman Nepali comments
        where v4 was unsure or v2/v4 disagreed, 300 emoji-only comments), labelled with guide
        v0.6; answers go to data/relabel/v5_labels.jsonl and v5_check_labels.jsonl (150 rows)

Production order is a fixed shuffle of the in-scope rows, so any prefix is a
random sample. --gold-dev serves the non-English gold-dev items (shuffled, no
video title) for validation; their answers go to self_gold_dev.jsonl.

Outputs (gitignored, no text): data/relabel/self_labels.jsonl, self_gold_dev.jsonl,
    hard_en_sample.csv, hard_en_labels.jsonl
Reports (committed): reports/relabel_self_validation.json, reports/relabel_hard_en.json
"""

import argparse
import csv
import datetime as dt
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    LANGS,
    RELABEL,
    ROOT,
    V5_CHECK_LABELS,
    V5_LABELS,
    V5_SELECT,
    append_jsonl,
    gold_rows,
    gold_split,
    guide_contaminated_gold_ids,
    kappa,
    read_jsonl,
    scope_rows,
    text_of,
)

BATCHES = RELABEL / 'self_batches'
LABELS = RELABEL / 'self_labels.jsonl'
GOLD_DEV = RELABEL / 'self_gold_dev.jsonl'
REPORT = ROOT / 'reports' / 'relabel_self_validation.json'
HARD_SAMPLE = RELABEL / 'hard_en_sample.csv'
HARD_LABELS = RELABEL / 'hard_en_labels.jsonl'
HARD_REPORT = ROOT / 'reports' / 'relabel_hard_en.json'
HARD_SEED = 20261215
SEMEVAL = ROOT / 'data' / 'external' / 'semeval2020'  # third-party text: gitignored, never committed
SEMEVAL_POOL = SEMEVAL / 'relabel_pool.csv'
SEMEVAL_TWEETS = SEMEVAL / 'tweets.jsonl'
SEMEVAL_LABELS = SEMEVAL / 'self_labels.jsonl'
SEMEVAL_REPORT = ROOT / 'reports' / 'semeval_hinglish_relabel.json'
V3_POOL = RELABEL / 'pool_v3.jsonl'
V3_SELECT = RELABEL / 'v3_select.csv'
V3_LABELS = RELABEL / 'v3_labels.jsonl'
V3_CHECK_LABELS = RELABEL / 'v3_check_labels.jsonl'
SHORT = {'pos': 'positive', 'neg': 'negative', 'neu': 'neutral', 'mix': 'mixed', 'skip': 'skip'}
# Gold items whose gold label was displayed in this project's working sessions
# after gold was final (error analysis sample, emoji-fix flips); reported
# separately because the annotator may remember them.
SEEN_WITH_LABEL = set('''g001 g009 g032 g050 g053 g060 g062 g069 g070 g071 g077 g090 g096 g097 g100
g125 g136 g148 g149 g158 g161 g167 g171 g192 g196 g197 g202 g207 g208 g209 g211 g212 g215 g229 g230
g242 g256 g261 g271 g285 g300 g301 g329 g342 g347 g354 g355 g364 g366 g375 g395 g398 g399 g401 g407
g413 g426 g450 g460 g464 g480 g487 g493 g494 g500 g524 g527 g530 g539 g551 g556 g559 g577 g578 g588
g623 g627 g633 g642 g647 g185 g238 g259 g266 g280 g337 g385 g451 g511 g531 g562'''.split())


def done_keys(path=LABELS):
    return {(r['source'], str(r['ref'])) for r in read_jsonl(path)}


def hard_sample():
    return (
        [(r['source'], r['ref']) for r in csv.DictReader(HARD_SAMPLE.open())] if HARD_SAMPLE.exists() else []
    )


def semeval_pool():
    if not SEMEVAL_POOL.exists():
        sys.exit(
            f'{SEMEVAL_POOL.relative_to(ROOT)} missing: run scripts/data/semeval_hinglish.py build/predict/split'
        )
    return [('semeval', r['uid']) for r in csv.DictReader(SEMEVAL_POOL.open())]


def v3_refs(check=False):
    rows = list(csv.DictReader(V3_SELECT.open()))
    if check:
        rows = [r for r in rows if r['check'] == '1']
        random.Random(31).shuffle(rows)
    return [('v3pool', r['comment_id']) for r in rows]


def v3_texts():
    titles = {
        v['id']: v['title'] for v in json.loads((ROOT / 'scripts/data/videos_v3.json').read_text())['videos']
    }
    out = {}
    for line in V3_POOL.open():
        c = json.loads(line)
        out[c['comment_id']] = f"[video: {titles.get(c['video_id'], '')}] {c['text']}"
    return out


def v5_refs(check=False):
    rows = list(csv.DictReader(V5_SELECT.open()))
    if check:
        rows = [r for r in rows if r['check'] == '1']
        random.Random(53).shuffle(rows)
    return [('v5pool', r['comment_id']) for r in rows]


def v5_texts():
    from common import v5_comments

    return {cid: f"[video: {c['title']}] {c['text']}" for cid, c in v5_comments().items()}


def semeval_texts():
    return {r['uid']: r['text'] for r in read_jsonl(SEMEVAL_TWEETS)}


def cmd_semeval_report(_):
    pool = {r['uid']: r['semeval_label'] for r in csv.DictReader(SEMEVAL_POOL.open())}
    preds = {r['uid']: r['pred'] for r in read_jsonl(SEMEVAL / 'muril_preds.jsonl')}
    mine = {str(r['ref']): r for r in read_jsonl(SEMEVAL_LABELS)}
    use = [u for u in mine if mine[u]['sentiment'] in ('positive', 'negative', 'neutral')]
    y = [mine[u]['sentiment'] for u in use]

    def agree(other):
        o = [other[u] for u in use]
        return {
            'kappa': round(kappa(y, o), 3),
            'agreement': round(sum(a == b for a, b in zip(y, o)) / max(len(use), 1), 3),
        }

    out = {
        'note': 'SemEval-2020 SentiMix Hinglish relabel pool, labelled blind by the in-session annotator '
        '(guide v0.4). Counts only; the text stays in data/external/ (gitignored).',
        'pool': len(pool),
        'labelled': len(mine),
        'mine': dict(Counter(r['sentiment'] for r in mine.values())),
        'lang': dict(Counter(r['lang'] for r in mine.values())),
        'unsure_flag': sum('U' in r['flags'] for r in mine.values()),
        'semeval_vs_mine': agree(pool),
        'muril_vs_mine': agree(preds),
        'semeval_x_mine': {
            f'{a}->{b}': n
            for (a, b), n in sorted(Counter((pool[u], mine[u]['sentiment']) for u in mine).items())
        },
    }
    SEMEVAL_REPORT.write_text(json.dumps(out, indent=2) + '\n')
    print(json.dumps(out, indent=2))


def cmd_sample_hard(args):
    """Stratified (API label x old label) sample of API rows below the confidence bar, proportional allocation."""
    from api_annotate import KEEP_CONFIDENCE, production_labels

    if HARD_SAMPLE.exists():
        sys.exit(f'{HARD_SAMPLE.relative_to(ROOT)} exists; delete it to redraw')
    old = {(r['source'], r['ref']): r['old_label'] for r in scope_rows('api')}
    low = [(k, v['sentiment']) for k, v in production_labels().items() if v['confidence'] < KEEP_CONFIDENCE]
    strata = defaultdict(list)
    for k, api in sorted(low):
        strata[(api, old.get(k, '?'))].append(k)
    rng = random.Random(HARD_SEED)
    n = min(args.n, len(low))
    # largest-remainder allocation so the total is exactly n
    quota = {s: n * len(v) / len(low) for s, v in strata.items()}
    alloc = {s: int(q) for s, q in quota.items()}
    for s in sorted(quota, key=lambda s: quota[s] - alloc[s], reverse=True)[: n - sum(alloc.values())]:
        alloc[s] += 1
    picked = [k for s, v in strata.items() for k in rng.sample(v, alloc[s])]
    rng.shuffle(picked)
    with HARD_SAMPLE.open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['source', 'ref'])
        w.writerows(picked)
    print(f'{len(picked)} of {len(low)} low-confidence API rows -> {HARD_SAMPLE.relative_to(ROOT)}')
    for s in sorted(strata):
        print(f'  api {s[0]:9s} old {s[1]:9s} {len(strata[s]):5d} -> {alloc[s]}')


def cmd_hard_report(_):
    from api_annotate import production_labels

    api = production_labels()
    mine = {(r['source'], str(r['ref'])): r for r in read_jsonl(HARD_LABELS)}
    old = {(r['source'], r['ref']): r['old_label'] for r in scope_rows('api')}
    keys = [k for k in hard_sample() if k in mine]
    use = [k for k in keys if mine[k]['sentiment'] not in ('skip',)]
    y = [mine[k]['sentiment'] for k in use]
    out = {
        'note': 'Hard-English sample: API rows below the 0.9 confidence bar, labelled blind by the in-session '
        'annotator (guide v0.4). Agreement shows how reliable the dropped low-confidence API labels were.',
        'sample': len(hard_sample()),
        'labelled': len(keys),
        'mine': dict(Counter(mine[k]['sentiment'] for k in keys)),
        'lang': dict(Counter(mine[k]['lang'] for k in keys)),
        'unsure_flag': sum('U' in mine[k]['flags'] for k in keys),
        'api_low_conf_vs_mine': {
            'kappa': round(kappa(y, [api[k]['sentiment'] for k in use]), 3),
            'agreement': round(sum(a == api[k]['sentiment'] for a, k in zip(y, use)) / max(len(use), 1), 3),
        },
        'old_label_vs_mine': {
            'kappa': round(kappa(y, [old.get(k, '?') for k in use]), 3),
            'agreement': round(sum(a == old.get(k) for a, k in zip(y, use)) / max(len(use), 1), 3),
        },
    }
    HARD_REPORT.write_text(json.dumps(out, indent=2) + '\n')
    print(json.dumps(out, indent=2))


def gold_dev_items():
    split = gold_split()
    skip = guide_contaminated_gold_ids()
    items = [
        g
        for g in gold_rows().values()
        if split[g['item_id']] == 'dev' and g['lang'] != 'en' and g['item_id'] not in skip
    ]
    random.Random(11).shuffle(items)
    return items


def cmd_next(args):
    import shutil

    if shutil.disk_usage(ROOT).free < 2 * 1024**3:
        sys.exit('less than 2 GB free disk; stopping')
    BATCHES.mkdir(parents=True, exist_ok=True)
    if args.pool in ('v5', 'v5check'):
        check = args.pool == 'v5check'
        done = done_keys(V5_CHECK_LABELS if check else V5_LABELS)
        refs = [k for k in v5_refs(check) if k not in done][: args.n]
        bid = f"{'v5c' if check else 'v5'}_{len(done):05d}"
        texts = v5_texts()
    elif args.pool in ('v3', 'v3check'):
        check = args.pool == 'v3check'
        done = done_keys(V3_CHECK_LABELS if check else V3_LABELS)
        refs = [k for k in v3_refs(check) if k not in done][: args.n]
        bid = f"{'v3c' if check else 'v3'}_{len(done):05d}"
        texts = v3_texts()
    elif args.pool == 'semeval':
        done = done_keys(SEMEVAL_LABELS)
        refs = [k for k in semeval_pool() if k not in done][: args.n]
        bid = f'sv{len(done):06d}'
        texts = semeval_texts()
    elif args.pool == 'hard_en':
        done = done_keys(HARD_LABELS)
        refs = [k for k in hard_sample() if k not in done][: args.n]
        bid = f'h{len(done):06d}'
    elif args.gold_dev:
        done = {r['item_id'] for r in read_jsonl(GOLD_DEV)}
        refs = [('gold', g['item_id']) for g in gold_dev_items() if g['item_id'] not in done][: args.n]
        bid = f'golddev_{len(done):04d}'
    else:
        done = done_keys()
        rows = scope_rows('self')
        random.Random(7).shuffle(rows)
        refs = [(r['source'], r['ref']) for r in rows if (r['source'], r['ref']) not in done][: args.n]
        bid = f'b{len(done):06d}'
    if not refs:
        print('nothing left')
        return
    (BATCHES / f'{bid}.json').write_text(json.dumps({'refs': refs}))
    print(f'batch {bid} ({len(refs)} items)')
    for n, (src, ref) in enumerate(refs, 1):
        text = texts[ref] if src in ('semeval', 'v3pool', 'v5pool') else text_of(src, ref)
        print(f'{n}\t{" ".join(text.split())}')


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
        append_jsonl(
            GOLD_DEV,
            [
                {
                    'item_id': ref,
                    'sentiment': answers[n][0],
                    'lang': answers[n][1],
                    'flags': answers[n][2],
                    'batch': args.batch,
                    'at': now,
                }
                for n, (_, ref) in enumerate(refs, 1)
            ],
        )
    else:
        if args.batch.startswith('v5c_'):
            path = V5_CHECK_LABELS
        elif args.batch.startswith('v5_'):
            path = V5_LABELS
        elif args.batch.startswith('v3c_'):
            path = V3_CHECK_LABELS
        elif args.batch.startswith('v3_'):
            path = V3_LABELS
        elif args.batch.startswith('sv'):
            path = SEMEVAL_LABELS
        elif args.batch.startswith('h'):
            path = HARD_LABELS
        else:
            path = LABELS
        done = done_keys(path)
        append_jsonl(
            path,
            [
                {
                    'source': src,
                    'ref': ref,
                    'sentiment': answers[n][0],
                    'lang': answers[n][1],
                    'flags': answers[n][2],
                    'batch': args.batch,
                    'at': now,
                }
                for n, (src, ref) in enumerate(refs, 1)
                if (src, str(ref)) not in done
            ],
        )
    (BATCHES / f'{args.batch}.json').unlink()  # batch file holds no text, but is no longer needed
    print(f'saved {len(refs)} labels from {args.batch}')


def cmd_kappa(_):
    gold = gold_rows()
    rows = read_jsonl(GOLD_DEV)
    out = {
        'note': 'non-English gold-dev, raw text, no video title; kappa over sentiment incl. mixed. '
        'Caveat: the gold labels partly come from an earlier pass by the same kind of annotator '
        '(pass A), so this is not a fully independent check; the owner-decided subset is.',
        'groups': {},
    }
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
            'n': len(pairs),
            'sentiment_kappa': round(kappa(y, p), 3),
            'sentiment_agreement': round(sum(a == b for a, b in zip(y, p)) / len(y), 3),
            'lang_agreement': round(sum(r['lang'] == g['lang'] for r, g in pairs) / len(pairs), 3),
            'disagreements': (
                [
                    f"{g['item_id']}: gold {g['sentiment']} / mine {r['sentiment']}"
                    for r, g in pairs
                    if r['sentiment'] != g['sentiment']
                ]
                if name in gold_langs()
                else None
            ),
        }
        print(
            f"{name:28s} n={len(pairs):3d}  kappa {out['groups'][name]['sentiment_kappa']:.3f}  "
            f"agree {out['groups'][name]['sentiment_agreement']:.3f}  "
            f"lang {out['groups'][name]['lang_agreement']:.3f}"
        )
    REPORT.write_text(json.dumps(out, indent=2))


def gold_langs():
    return set(LANGS)


def cmd_status(_):
    rows = scope_rows('self')
    done = done_keys()
    n_done = sum((r['source'], r['ref']) in done for r in rows)
    batches = {r['batch'] for r in read_jsonl(LABELS)}
    print(
        f'self scope {len(rows)}, labelled {n_done} ({n_done / len(rows):.1%}) in {len(batches)} batches, left {len(rows) - n_done}; '
        f'gold-dev answers {len(read_jsonl(GOLD_DEV))}/{len(gold_dev_items())}'
    )
    if SEMEVAL_POOL.exists():
        pool = semeval_pool()
        sd = done_keys(SEMEVAL_LABELS)
        print(
            f'semeval pool {len(pool)}, labelled {sum(k in sd for k in pool)}, left {sum(k not in sd for k in pool)}'
        )
    hard = hard_sample()
    if hard:
        hd = done_keys(HARD_LABELS)
        print(f'hard_en sample {len(hard)}, labelled {sum(k in hd for k in hard)}')
    if V3_SELECT.exists():
        for name, check, path in (('v3', False, V3_LABELS), ('v3check', True, V3_CHECK_LABELS)):
            refs, d = v3_refs(check), done_keys(path)
            print(f'{name}: {len(refs)} selected, labelled {sum(k in d for k in refs)}')
    if V5_SELECT.exists():
        for name, check, path in (('v5', False, V5_LABELS), ('v5check', True, V5_CHECK_LABELS)):
            refs, d = v5_refs(check), done_keys(path)
            print(f'{name}: {len(refs)} selected, labelled {sum(k in d for k in refs)}')


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    n = sub.add_parser('next')
    n.add_argument('--n', type=int, default=100)
    n.add_argument('--gold-dev', action='store_true')
    n.add_argument(
        '--pool', choices=['self', 'hard_en', 'semeval', 'v3', 'v3check', 'v5', 'v5check'], default='self'
    )
    h = sub.add_parser('sample-hard')
    h.add_argument('--n', type=int, default=2000)
    sub.add_parser('hard-report')
    sub.add_parser('semeval-report')
    s = sub.add_parser('save')
    s.add_argument('batch')
    s.add_argument('answers')
    sub.add_parser('kappa')
    sub.add_parser('status')
    args = ap.parse_args()
    {
        'next': cmd_next,
        'save': cmd_save,
        'kappa': cmd_kappa,
        'status': cmd_status,
        'sample-hard': cmd_sample_hard,
        'hard-report': cmd_hard_report,
        'semeval-report': cmd_semeval_report,
    }[args.cmd](args)


if __name__ == '__main__':
    main()
