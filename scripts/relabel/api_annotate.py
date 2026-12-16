"""
api_annotate.py: relabel the English rows with the API LLM annotator (Stage 2b).

    venv/bin/python scripts/relabel/api_annotate.py validate --batch-sizes 100,50,25 --repeats 2
    venv/bin/python scripts/relabel/api_annotate.py run          (prompt v3, batch 50: the production setting)
    venv/bin/python scripts/relabel/api_annotate.py status

Free tier only: the script never needs billing. It counts the requests that get
an answer per quota day (midnight US Pacific, when the free-tier counters reset),
sends normal batches only while that count is below daily_limit - reserve,
and keeps the reserve for retries. When the service reports the daily quota
as exhausted, or the local count reaches daily_limit, it saves and exits;
the next run continues where it stopped. Only requests that got a real
answer (HTTP < 500) are counted: overload (5xx) answers and network errors are
retried with exponential backoff (15 s doubling, capped at 5 min) and do not
use up the local budget. Ctrl-C is safe: labels are appended
after every batch.

Vendor details (endpoint, model, the .env variable holding the key) are kept
out of the repo in data/relabel/annotator_config.json (gitignored):
    {"endpoint": "https://.../models/{model}:generateContent",
     "model": "...", "key_env": "...", "key_header": "...",
     "daily_limit": 300, "reserve": 20, "rpm": 10}
The key is read from backend/.env, sent only as a request header and never
printed, logged or written anywhere.

Outputs (gitignored, no text):
    data/relabel/api_labels.jsonl       source, ref, sentiment, lang, confidence, batch
    data/relabel/api_usage.json         quota day and requests sent
    data/relabel/api_validation.jsonl   gold-dev answers from validate
    reports/relabel_api_validation.json kappa per batch size (committed)
"""

import argparse
import datetime as dt
import json
import random
import sys
import time
from pathlib import Path
from zoneinfo import ZoneInfo

import requests
from dotenv import dotenv_values

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    LANGS,
    RELABEL,
    ROOT,
    SENTIMENTS,
    append_jsonl,
    gold_rows,
    gold_split,
    guide_body,
    guide_contaminated_gold_ids,
    kappa,
    read_jsonl,
    scope_rows,
    text_of,
)

CONFIG = RELABEL / 'annotator_config.json'
LABELS = RELABEL / 'api_labels.jsonl'
USAGE = RELABEL / 'api_usage.json'
VALID = RELABEL / 'api_validation.jsonl'
REPORT = ROOT / 'reports' / 'relabel_api_validation.json'


MAX_ATTEMPTS = 10  # per request; overload backoff 15 s doubling to 5 min (~25 min worst case)


class DailyLimit(Exception):
    pass


class ServiceUnavailable(Exception):
    """Repeated overload/network errors: stop cleanly and resume later."""


class Client:
    def __init__(self):
        if not CONFIG.exists():
            sys.exit(f'missing {CONFIG.relative_to(ROOT)} (see module docstring)')
        self.cfg = json.loads(CONFIG.read_text())
        self._key = dotenv_values(ROOT / 'backend' / '.env').get(self.cfg['key_env'])
        if not self._key:
            sys.exit(f"{self.cfg['key_env']} not set in backend/.env")
        self.url = self.cfg['endpoint'].format(model=self.cfg['model'])
        self.min_gap = 60.0 / self.cfg.get('rpm', 10)
        self.last = 0.0
        self.usage = self._load_usage()

    @staticmethod
    def quota_day():
        return dt.datetime.now(ZoneInfo('America/Los_Angeles')).date().isoformat()

    def _load_usage(self):
        u = json.loads(USAGE.read_text()) if USAGE.exists() else {}
        if u.get('day') != self.quota_day():
            u = {'day': self.quota_day(), 'requests': 0}
        return u

    def _count(self):
        self.usage = self._load_usage()
        self.usage['requests'] += 1
        USAGE.write_text(json.dumps(self.usage))

    def may_send(self, retry=False):
        self.usage = self._load_usage()
        cap = self.cfg['daily_limit'] - (0 if retry else self.cfg['reserve'])
        return self.usage['requests'] < cap

    @staticmethod
    def backoff(k, base=15.0, cap=300.0):
        """Wait before retry k (0-based) after an overload or network error: 15, 30, 60, ... s, capped at 5 min, +0-10 % jitter."""
        return min(cap, base * 2**k) * (1 + random.random() * 0.1)

    def generate(self, system, user, schema, cooldowns=3, cooldown_s=300):
        """Send one request; on repeated overload, cool down and try again before giving up."""
        for round_ in range(cooldowns + 1):
            try:
                return self._generate(system, user, schema)
            except ServiceUnavailable:
                if round_ == cooldowns:
                    raise
                print(f'  service overloaded; cooling down {cooldown_s // 60} min ({round_ + 1}/{cooldowns})')
                time.sleep(cooldown_s)

    def _generate(self, system, user, schema):
        body = {
            'systemInstruction': {'parts': [{'text': system}]},
            'contents': [{'role': 'user', 'parts': [{'text': user}]}],
            'generationConfig': {
                'temperature': 0,
                'responseMimeType': 'application/json',
                'responseSchema': schema,
            },
        }
        fails = 0  # consecutive overload/network failures (not counted against the daily budget)
        for attempt in range(MAX_ATTEMPTS):
            if not self.may_send(retry=attempt > 0):
                raise DailyLimit('local daily request count reached')
            wait = self.min_gap - (time.time() - self.last)
            if wait > 0:
                time.sleep(wait)
            self.last = time.time()
            try:
                r = requests.post(
                    self.url,
                    json=body,
                    timeout=180,
                    headers={self.cfg['key_header']: self._key, 'Content-Type': 'application/json'},
                )
            except requests.RequestException as e:
                delay = self.backoff(fails)
                fails += 1
                print(f'  network error ({type(e).__name__}); retrying in {delay:.0f}s')
                time.sleep(delay)
                continue
            if r.status_code >= 500:
                delay = self.backoff(fails)
                fails += 1
                print(f'  server error {r.status_code}; retrying in {delay:.0f}s')
                time.sleep(delay)
                continue
            self._count()  # only requests that got a real answer count against the daily budget
            fails = 0
            if r.ok:
                parts = r.json()['candidates'][0]['content']['parts']
                return json.loads(''.join(p.get('text', '') for p in parts))
            err = r.json().get('error', {}) if 'json' in r.headers.get('content-type', '') else {}
            if r.status_code == 429:
                details = json.dumps(err.get('details', []))
                if 'PerDay' in details or 'per day' in err.get('message', '').lower():
                    raise DailyLimit('service reports the daily quota is used up')
                delay = 30
                for d in err.get('details', []):
                    if d.get('@type', '').endswith('RetryInfo'):
                        delay = int(float(d.get('retryDelay', '30s').rstrip('s'))) + 1
                print(f'  rate limited (per minute); waiting {delay}s')
                time.sleep(delay)
                continue
            sys.exit(f"request failed: HTTP {r.status_code} {err.get('status', '')}")
        raise ServiceUnavailable('service kept failing (overloaded or unreachable)')


SYSTEM = """You are an LLM annotator labelling YouTube comments for a sentiment dataset.
Follow this labelling guide exactly (it is the project's guide; keys and flags in it are for a
different tool, ignore them):

{guide}

Notes for this task:
- Many comments were lowercased and had emoji and some punctuation removed before you see them;
  judge the words that remain.
- There is no video title; judge the comment alone.
- Output one result per input id: sentiment (positive, negative, neutral, mixed, or skip for
  unlabellable text), lang (one of the guide's language tags), sarcasm (true/false) and
  confidence (0 to 1, how sure you are of the sentiment label).
"""

# Prompt revisions (chosen on gold-dev only):
#   v1  guide + task notes
#   v2  v1 + clarifications of the guide's positive definition and of the language tags
#   v3  v2 + a short reason written before the label
NOTES_V2 = """- Positive also covers support and encouragement (wishes, "keep it up", urging others to watch
  or support), excitement, and saying one misses or longs for something one liked; these state an
  attitude. Plain nostalgia, jokes and requests without such a statement stay neutral (rule 7).
- Language: tag en when the words are English. Mentioning Nepal, India, a Nepali or Indian name,
  or a single loanword does not make a comment Nepali or Hindi; ne_en_mix needs Nepali words.
"""
PROMPTS = {'v1': (SYSTEM, False), 'v2': (SYSTEM + NOTES_V2, False), 'v3': (SYSTEM + NOTES_V2, True)}
PROMPT = 'v1'  # set by --prompt

SCHEMA = {
    'type': 'ARRAY',
    'items': {
        'type': 'OBJECT',
        'properties': {
            'id': {'type': 'INTEGER'},
            'sentiment': {'type': 'STRING', 'enum': SENTIMENTS},
            'lang': {'type': 'STRING', 'enum': LANGS},
            'sarcasm': {'type': 'BOOLEAN'},
            'confidence': {'type': 'NUMBER'},
        },
        'required': ['id', 'sentiment', 'lang', 'confidence'],
    },
}


def schema():
    if not PROMPTS[PROMPT][1]:
        return SCHEMA
    props = {
        'id': {'type': 'INTEGER'},
        'reason': {'type': 'STRING'},
        **{k: v for k, v in SCHEMA['items']['properties'].items() if k != 'id'},
    }
    return {
        'type': 'ARRAY',
        'items': {
            'type': 'OBJECT',
            'properties': props,
            'propertyOrdering': list(props),
            'required': ['id', 'reason', 'sentiment', 'lang', 'confidence'],
        },
    }


def label_batch(client, items):
    """items: list of (key, text). Returns {key: result} for the ids answered correctly."""
    payload = json.dumps([{'id': i + 1, 'text': t} for i, (_, t) in enumerate(items)], ensure_ascii=False)
    system, reasons = PROMPTS[PROMPT]
    ask = f'Label these {len(items)} comments. Return a JSON array' + (
        ' (for each, first a reason of at most 12 words).' if reasons else '.'
    )
    out = client.generate(system.format(guide=guide_body()), f'{ask}\n{payload}', schema())
    res = {}
    for o in out if isinstance(out, list) else []:
        i = o.get('id')
        if (
            isinstance(i, int)
            and 1 <= i <= len(items)
            and o.get('sentiment') in SENTIMENTS
            and o.get('lang') in LANGS
            and items[i - 1][0] not in res
        ):
            res[items[i - 1][0]] = {
                'sentiment': o['sentiment'],
                'lang': o['lang'],
                'sarcasm': bool(o.get('sarcasm', False)),
                'confidence': float(o.get('confidence', 0)),
            }
    return res


# Production setting chosen on gold-dev (docs/RELABEL_PLAN.md). Labels made with
# any other prompt or batch size (early validation filler) are redone.
PRODUCTION = ('v3', 50)
KEEP_CONFIDENCE = 0.9  # lower-confidence labels are kept in the file but not used for training
MIN_FREE_DISK = 2 * 1024**3


def is_production(rec):
    return (rec.get('prompt'), rec.get('batch_size')) == PRODUCTION or rec['batch'].startswith(
        'validate_v3_50_'
    )


def production_labels():
    """Latest production-setting label per row."""
    out = {}
    for r in read_jsonl(LABELS):
        if is_production(r):
            out[(r['source'], str(r['ref']))] = r
    return out


def done_keys():
    return set(production_labels())


def pending_rows():
    done = done_keys()
    rows = [r for r in scope_rows('api') if (r['source'], r['ref']) not in done]
    random.Random(7).shuffle(rows)  # fixed order: a partial run is a random sample
    return rows


def save_production(results, batch_id, batch_size):
    append_jsonl(
        LABELS,
        [
            {'source': k[0], 'ref': k[1], **v, 'batch': batch_id, 'prompt': PROMPT, 'batch_size': batch_size}
            for k, v in results.items()
        ],
    )


# ── validate ─────────────────────────────────────────────────────────────────
def cmd_validate(args):
    client = Client()
    split = gold_split()
    skip = guide_contaminated_gold_ids()
    gold = [
        g
        for g in gold_rows().values()
        if split[g['item_id']] == 'dev' and g['lang'] == 'en' and g['item_id'] not in skip
    ]
    print(
        f'English gold-dev items: {len(gold)} (left out, quoted in the guide: '
        f'{sorted(i for i in skip if split.get(i) == "dev")})'
    )
    filler_pool = pending_rows()
    done_runs = {(r['batch_size'], r['repeat']) for r in read_jsonl(VALID) if r.get('prompt', 'v1') == PROMPT}
    try:
        for bs in [int(x) for x in args.batch_sizes.split(',')]:
            for rep in range(args.repeats):
                if (bs, rep) in done_runs:
                    continue
                rng = random.Random(1000 * bs + rep)
                g = gold[:]
                rng.shuffle(g)
                n_batches = -(-len(g) // bs)
                per = -(-len(g) // n_batches)
                answers = []
                for b in range(n_batches):
                    chunk = g[b * per : (b + 1) * per]
                    fill = [filler_pool.pop() for _ in range(bs - len(chunk))]
                    items = [(('gold', x['item_id']), x['text']) for x in chunk] + [
                        ((r['source'], r['ref']), text_of(r['source'], r['ref'])) for r in fill
                    ]
                    rng.shuffle(items)
                    res = label_batch(client, items)
                    save_production(
                        {k: v for k, v in res.items() if k[0] != 'gold'}, f'validate_{PROMPT}_{bs}_{rep}', bs
                    )
                    answers += [{'item_id': k[1], **v} for k, v in res.items() if k[0] == 'gold']
                    print(
                        f'  batch size {bs} repeat {rep}: request {b + 1}/{n_batches}, '
                        f'{len(res)}/{len(items)} answered'
                    )
                append_jsonl(
                    VALID,
                    [{'prompt': PROMPT, 'batch_size': bs, 'repeat': rep, **a} for a in answers]
                    or [{'prompt': PROMPT, 'batch_size': bs, 'repeat': rep, 'item_id': None}],
                )
    except (DailyLimit, ServiceUnavailable) as e:
        print(f'stopped: {e}; progress saved, run again to continue')
    report(gold)


def report(gold):
    g = {x['item_id']: x for x in gold}
    rows = [r for r in read_jsonl(VALID) if r.get('item_id') in g]
    out = {
        'n_gold_items': len(g),
        'note': 'English gold-dev, raw comment text, no video title; '
        'kappa over sentiment labels incl. mixed',
        'by_batch_size': {},
    }
    for pv, bs in sorted({(r.get('prompt', 'v1'), r['batch_size']) for r in rows}):
        rs = [r for r in rows if r['batch_size'] == bs and r.get('prompt', 'v1') == pv]
        y = [g[r['item_id']]['sentiment'] for r in rs]
        p = [r['sentiment'] for r in rs]
        ly = [g[r['item_id']]['lang'] for r in rs]
        lp = [r['lang'] for r in rs]
        per_rep = {}
        for rep in sorted({r['repeat'] for r in rs}):
            rr = [r for r in rs if r['repeat'] == rep]
            per_rep[rep] = round(
                kappa([g[r['item_id']]['sentiment'] for r in rr], [r['sentiment'] for r in rr]), 3
            )
        answered = len(rs) / (len(g) * len(per_rep)) if per_rep else 0
        key = f'{pv} batch {bs}'
        out['by_batch_size'][key] = {
            'judgements': len(rs),
            'answered_share': round(answered, 3),
            'sentiment_kappa_pooled': round(kappa(y, p), 3),
            'sentiment_kappa_per_repeat': per_rep,
            'sentiment_agreement': round(sum(a == b for a, b in zip(y, p)) / len(y), 3),
            'lang_agreement': round(sum(a == b for a, b in zip(ly, lp)) / len(ly), 3),
            'confusion_gold_to_pred': _confusion(y, p),
        }
        print(
            f'prompt {pv} batch size {bs:3d}: kappa {kappa(y, p):.3f} per repeat {per_rep}  '
            f'agreement {out["by_batch_size"][key]["sentiment_agreement"]:.3f}  '
            f'lang agreement {out["by_batch_size"][key]["lang_agreement"]:.3f}  answered {answered:.0%}'
        )
    REPORT.write_text(json.dumps(out, indent=2))


def _confusion(y, p):
    from collections import Counter

    return {f'{a}->{b}': n for (a, b), n in sorted(Counter(zip(y, p)).items()) if a != b}


# ── run ──────────────────────────────────────────────────────────────────────
def cmd_run(args):
    import shutil

    if (PROMPT, args.batch_size) != PRODUCTION:
        sys.exit(f'production setting is prompt {PRODUCTION[0]}, batch size {PRODUCTION[1]}')
    if shutil.disk_usage(ROOT).free < MIN_FREE_DISK:
        sys.exit('less than 2 GB free disk; stopping (free some space, then run again)')
    client = Client()
    rows = pending_rows()
    print(f'pending: {len(rows)} rows; requests used today: {client.usage["requests"]}')
    n_req = 0
    try:
        while rows:
            batch = rows[: args.batch_size]
            items = [((r['source'], r['ref']), text_of(r['source'], r['ref'])) for r in batch]
            res = label_batch(client, items)
            bid = f'run_{dt.datetime.now(dt.timezone.utc):%Y%m%dT%H%M%S}'
            save_production(res, bid, args.batch_size)
            answered = set(res)
            rows = [r for r in rows if (r['source'], r['ref']) not in answered]
            n_req += 1
            print(
                f'  {bid}: {len(res)}/{len(batch)} labelled, {len(rows)} left, '
                f'{client.usage["requests"]} requests today'
            )
            if len(res) == 0:
                rows = rows[len(batch) :] + batch  # move an unanswerable batch to the end
            if args.max_requests and n_req >= args.max_requests:
                break
    except DailyLimit as e:
        print(f'stopped for today: {e}. Run again after midnight US Pacific to continue.')
    except ServiceUnavailable as e:
        print(f'stopped: {e}; progress saved, run again later to continue')
    except KeyboardInterrupt:
        print('interrupted; progress saved')
    cmd_status(None)


def cmd_status(_):
    rows = scope_rows('api')
    labels = production_labels()
    got = [labels[(r['source'], r['ref'])] for r in rows if (r['source'], r['ref']) in labels]
    kept = sum(x['confidence'] >= KEEP_CONFIDENCE for x in got)
    u = json.loads(USAGE.read_text()) if USAGE.exists() else {}
    today = u.get('requests', 0) if u.get('day') == Client.quota_day() else 0
    left = len(rows) - len(got)
    days = -(-left // PRODUCTION[1]) / 280 if left else 0
    print(
        f'\nAPI stream: {len(got):,} of {len(rows):,} rows done ({len(got) / len(rows):.1%}); '
        f'kept (confidence >= {KEEP_CONFIDENCE}) {kept:,}, low-confidence {len(got) - kept:,}; '
        f'{left:,} left (~{days:.1f} more days); requests today {today}/300'
    )


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    v = sub.add_parser('validate')
    v.add_argument('--batch-sizes', default='100,50,25')
    v.add_argument('--repeats', type=int, default=2)
    v.add_argument('--prompt', default='v1', choices=list(PROMPTS))
    r = sub.add_parser('run')
    r.add_argument('--batch-size', type=int, default=PRODUCTION[1])
    r.add_argument('--prompt', default=PRODUCTION[0], choices=list(PROMPTS))
    r.add_argument(
        '--max-requests', type=int, default=0, help='stop after N requests (0 = until done or limit)'
    )
    sub.add_parser('status')
    args = ap.parse_args()
    global PROMPT
    PROMPT = getattr(args, 'prompt', PRODUCTION[0])
    {'validate': cmd_validate, 'run': cmd_run, 'status': cmd_status}[args.cmd](args)


if __name__ == '__main__':
    main()
