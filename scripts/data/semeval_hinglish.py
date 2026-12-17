"""
semeval_hinglish.py: build the SemEval-2020 Task 9 (SentiMix) Hinglish relabelling pool.

    venv/bin/python scripts/data/semeval_hinglish.py build     # parse train+dev, filter to Hinglish
    venv/bin/python scripts/data/semeval_hinglish.py predict   # MuRIL (served file) on the Hinglish tweets
    venv/bin/python scripts/data/semeval_hinglish.py split     # keep / relabel pools + counts report

Source: https://zenodo.org/record/3974927 (CC-BY-4.0; cite Patwa et al., SemEval-2020).
The data is third-party tweet text: everything this script reads or writes is under
data/external/semeval2020/ (gitignored). Only counts go to reports/ (no text).

Hinglish filter (word-level language tags from the dataset, which are automatic and noisy):
  content words = alphabetic tokens that are not part of a mention (handles with
  underscores are split over several tokens), hashtag, URL or "RT";
  a tweet is Hinglish if it has >= 3 content words tagged Hin, Hin is >= 30 % of the
  content words, and at least one Hin-tagged word is a common Hindi function word
  (lang_markers.HINDI plus HINDI_EXTRA below). The last rule stops mistagged English
  and other languages (one training tweet is Czech, tagged Hin/Eng).
  Checked on 200 random training tweets judged by hand (see the report).

Pools:
  keep    = SemEval label negative AND MuRIL (models/stage4/muril, its serve_file) predicts negative
  relabel = every other Hinglish tweet; served blind in a fixed shuffled order by
            scripts/relabel/self_label.py next --pool semeval
"""

import argparse
import collections
import csv
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXT = ROOT / 'data' / 'external' / 'semeval2020'
RAW = EXT / 'raw' / 'Semeval_2020_task9_data' / 'Hinglish'
FILES = {'train': 'Hinglish_train_14k_split_conll.txt', 'dev': 'Hinglish_dev_3k_split_conll.txt'}
TWEETS = EXT / 'tweets.jsonl'  # all train+dev tweets: uid, split, label, text, tag counts, hinglish
PREDS = EXT / 'muril_preds.jsonl'  # uid, probabilities, prediction (Hinglish tweets only)
KEEP = EXT / 'keep.csv'
POOL = EXT / 'relabel_pool.csv'  # fixed shuffled order served to the annotator
REPORT = ROOT / 'reports' / 'semeval_hinglish_pool.json'
SEED = 20261222
MIN_HIN, MIN_SHARE = 3, 0.30
LABELS = ['negative', 'neutral', 'positive']

sys.path.insert(0, str(ROOT / 'backend'))
from src.lang_markers import HINDI  # noqa: E402

URL_PARTS = {'https', 'http', 'htt', 'ht', 't', 'co', 'tco', 'rt', 'amp'}
# Hindi words common in tweets but missing from the app's short list; only counted when the
# dataset tags them Hin (English 'to', 'me', 'ho' are left out on purpose).
HINDI_EXTRA = frozenset(
    '''nhi nai ni h hy he ke kr kro krna krte kiya kiye diya liye ne se par pe ap apke aapka aapko apna
    apni hamare hamara humare hame hume unko usko isko iske uske inke unke jo jab tab kab koi kuch sab
    sabko log logo logon kaha kahan kyon kyo kyun ab ek bahot bohat bht wale wala tumhe tujhe teri tera
    sala saala hota hoti hote gya gyi rha rhi rhe raha rahe jaye jaega hoga sakta sakte chahiye desh'''.split()
)
MARKERS = HINDI | HINDI_EXTRA


def parse(path, split):
    tweets, cur = [], None
    for line in path.open(encoding='utf-8'):
        line = line.rstrip('\n')
        if line.startswith('meta\t'):
            _, uid, label = line.split('\t')[:3]
            cur = {'uid': uid, 'split': split, 'label': label, 'toks': []}
            tweets.append(cur)
        elif line.strip() and cur is not None:
            parts = line.split('\t')
            cur['toks'].append((parts[0], parts[1] if len(parts) > 1 else 'O'))
    return tweets


def clean_text(toks):
    """Tokens back to tweet text: @ name -> @name, # tag -> #tag, URLs and 'RT @x' dropped."""
    s = ' '.join(t for t, _ in toks)
    s = re.sub(r'(\S) _ (?=\S)', r'\1_', s)  # handle pieces: @tha _ rami -> @tha_rami
    s = re.sub(r'(^|\s)RT @ \S+', ' ', s)
    s = re.sub(r'@ (\S)', r'@\1', s)
    s = re.sub(r'# (\S)', r'#\1', s)
    s = re.sub(r'https?\s*//\s*t\s*\.?\s*co\s*/\s*\S+', ' ', s)
    s = re.sub(r'\s(htt\S*|https?)\s*…?\s*$', ' …', s)
    s = re.sub(r'\s+([.,!?;:])', r'\1', s)
    return ' '.join(s.split())


def tag_counts(toks):
    hin = eng = 0
    marker = False
    for i, (tok, tag) in enumerate(toks):
        prev = toks[i - 1][0] if i else ''
        prev2 = toks[i - 2][0] if i > 1 else ''
        # mention/hashtag/URL id: the token after @ # /, and handle pieces joined by _
        if prev in ('@', '#', '/') or (prev == '_' and prev2 not in ('', '.', ',')):
            continue
        low = tok.lower()
        if not tok.isalpha() or not tok.isascii() or low in URL_PARTS:
            continue
        if tag == 'Hin':
            hin += 1
            marker |= low in MARKERS
        elif tag == 'Eng':
            eng += 1
    return hin, eng, marker


def cmd_build(_):
    out = []
    for split, name in FILES.items():
        for t in parse(RAW / name, split):
            hin, eng, marker = tag_counts(t['toks'])
            share = hin / max(hin + eng, 1)
            out.append(
                {
                    'uid': t['uid'],
                    'split': split,
                    'label': t['label'],
                    'text': clean_text(t['toks']),
                    'n_hin': hin,
                    'n_eng': eng,
                    'hinglish': hin >= MIN_HIN and share >= MIN_SHARE and marker,
                }
            )
    with TWEETS.open('w') as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    n = sum(r['hinglish'] for r in out)
    print(f'{len(out)} tweets (train+dev), Hinglish {n} ({n / len(out):.0%}) -> {TWEETS.relative_to(ROOT)}')


def read(path):
    return [json.loads(line) for line in path.open()]


def cmd_predict(args):
    from src.onnx_model import LABELS as MLAB
    from src.onnx_model import OnnxSentimentModel

    rows = [r for r in read(TWEETS) if r['hinglish']]
    m = OnnxSentimentModel(ROOT / 'models' / 'stage4' / 'muril', threads=args.threads)
    p = m.proba([r['text'] for r in rows])
    with PREDS.open('w') as f:
        for r, x in zip(rows, p):
            f.write(
                json.dumps(
                    {
                        'uid': r['uid'],
                        'model': f'muril/{m.file}',
                        **{f'p_{lab}': round(float(v), 4) for lab, v in zip(MLAB, x)},
                        'pred': MLAB[int(x.argmax())],
                    }
                )
                + '\n'
            )
    print(f'{len(rows)} predictions ({m.name}/{m.file}) -> {PREDS.relative_to(ROOT)}')


def cmd_split(_):
    tweets = read(TWEETS)
    rows = [r for r in tweets if r['hinglish']]
    pred = {p['uid']: p for p in read(PREDS)}
    missing = [r['uid'] for r in rows if r['uid'] not in pred]
    if missing:
        sys.exit(f'{len(missing)} Hinglish tweets have no prediction; run predict')
    keep = [r for r in rows if r['label'] == 'negative' and pred[r['uid']]['pred'] == 'negative']
    keep_ids = {r['uid'] for r in keep}
    relabel = [r for r in rows if r['uid'] not in keep_ids]
    random.Random(SEED).shuffle(relabel)
    for path, rs in ((KEEP, keep), (POOL, relabel)):
        with path.open('w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['uid', 'split', 'semeval_label'])
            w.writerows([r['uid'], r['split'], r['label']] for r in rs)

    def by(rs, key):
        return dict(collections.Counter(key(r) for r in rs))

    agree = sum(pred[r['uid']]['pred'] == r['label'] for r in rows)
    report = {
        'source': 'SemEval-2020 Task 9 SentiMix Hinglish, train + dev (zenodo.org/record/3974927, CC-BY-4.0)',
        'tweets_train_dev': len(tweets),
        'by_split': by(tweets, lambda r: r['split']),
        'hinglish_filter': f'>= {MIN_HIN} Hin-tagged content words, Hin >= {MIN_SHARE:.0%} of content words, '
        'and a common Hindi function word (lang_markers.HINDI + HINDI_EXTRA) among them tagged Hin',
        'hinglish': len(rows),
        'hinglish_by_split': by(rows, lambda r: r['split']),
        'hinglish_semeval_labels': by(rows, lambda r: r['label']),
        'muril_predictions': by(rows, lambda r: pred[r['uid']]['pred']),
        'muril_model_file': pred[rows[0]['uid']]['model'] if rows else None,
        'muril_vs_semeval_agreement': round(agree / max(len(rows), 1), 3),
        'keep': len(keep),
        'keep_rule': 'SemEval label negative and MuRIL predicts negative',
        'relabel': len(relabel),
        'relabel_by_semeval_label': by(relabel, lambda r: r['label']),
        'relabel_order_seed': SEED,
        'filter_check': filter_check(tweets),
    }
    REPORT.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


def filter_check(tweets):
    """Filter vs a hand judgement of 200 random training tweets (check200/, gitignored), if present."""
    sample, judged = EXT / 'check200' / 'sample200.jsonl', EXT / 'check200' / 'my_hinglish_judgement.txt'
    if not (sample.exists() and judged.exists()):
        return None
    t = {r['uid']: r['hinglish'] for r in tweets}
    rows = read(sample)
    not_h = {
        int(x) for line in judged.read_text().splitlines() if not line.startswith('#') for x in line.split()
    }
    mine = [r['i'] not in not_h for r in rows]
    filt = [t[r['uid']] for r in rows]
    return {
        'n': len(rows),
        'hinglish_by_hand': sum(mine),
        'hinglish_by_filter': sum(filt),
        'agreement': round(sum(a == b for a, b in zip(mine, filt)) / len(rows), 3),
        'missed_hinglish': sum(a and not b for a, b in zip(mine, filt)),
        'non_hinglish_let_through': sum(b and not a for a, b in zip(mine, filt)),
    }


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('build')
    p = sub.add_parser('predict')
    p.add_argument('--threads', type=int, default=6)
    sub.add_parser('split')
    args = ap.parse_args()
    {'build': cmd_build, 'predict': cmd_predict, 'split': cmd_split}[args.cmd](args)


if __name__ == '__main__':
    main()
