"""
flag_synthetic.py: flag training rows that look like LLM-generated Nepali
text (Stage 3.1b, first pass). Nothing is deleted or edited.

    venv/bin/python scripts/data/flag_synthetic.py [--show 10]

The owner reports that some Nepali rows were generated with an LLM chatbot. They read
like news headlines or civic notices, not YouTube comments: "<English noun
phrase> publish/update/explain gareko cha", "... <institution> le", "...
ghatana", "<x> lai matlab chaina", formal spelling (cha/chha, not xa) and no
viewer voice (no dai/bro/hajur, no "I", no names of the video's people).

Score (per row, Romanized text only):
  +2  template ending: "<verb> gareko cha", "(khabar|news|update|report) aayo",
      "publish bhayo", "(diyeko|aako|bhaisako|dekhayeko) cha", "matlab chaina",
      "bhanyera (report|gazette|news) aayo", "... bhayeko chaina"
  +1  ends with an institution as agent: "<ministry|municipality|...> le"
  +1  news/policy vocabulary (ghatana, sarkar, survey, census, data, index,
      policy, ministry, regulation, ...)
  +1  formal Nepali spelling (cha/chha/chaina/hunchha) and no informal
      spelling (xa, xaina, hunxa)
  -2  viewer voice: first person (malai, mero, hami; not "ma", which is also "in"), address (dai, bro,
      hajur, sir, didi, bhai), laughter, or a known creator/artist name
Flagged: score >= 2 (a hand check of 25 flagged non-neutral rows and 12
rows at score 2 found all of them synthetic-looking; recall not yet measured).

Output (no text, committed): reports/synthetic_flags_v1.csv
  row (0-based index in data/processed/comments_cleaned.csv), score, reasons
Summary: reports/synthetic_flags_v1.json
"""
import argparse
import json
import re
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
TRAIN = ROOT / 'data/processed/comments_cleaned.csv'
OUT_CSV = ROOT / 'reports/synthetic_flags_v1.csv'
OUT_JSON = ROOT / 'reports/synthetic_flags_v1.json'

TEMPLATE = re.compile(
    r'(\b\w+ gareko (cha|chha)$'
    r'|\b(khabar|news|update|report|gazette|notice|suchana) (aayo|aako cha)$'
    r'|\bpublish (bhayo|gareko cha)\b'
    r'|\b(diyeko|aako|bhaisako|dekhayeko|gariyeko|bhayeko) (cha|chha|chaina)$'
    r'|\blai matlab chaina$'
    r'|\bbhanyera (report|gazette|news|khabar|suchana) aayo'
    r'|\bko ranking\b|\bdohori(ncha|yo)\b)')
INSTITUTION = re.compile(
    r'\b(ministry|municipality|department|government|ward|sarkar|police|committee|board|'
    r'authority|office|commission|council|parliament|court|bank|company|school|university|'
    r'palika|nagarpalika|hospital|team|association|union|ngo|cdo|district) le( \w+)?$')
NEWSY = frozenset('''ghatana sarkar sarkari survey census data index rate report policy ministry
regulation municipality department documentation awareness campaign schedule publish compile
gazette ranking statistics literacy budget infrastructure enforcement tokenism ownership boundary
demarcation corridor heritage renewal license licence process nutrition welfare act rights
discussion parliament candidate transparency accountability pollution climate biodiversity
anusandhan doshi pidit nyaya bhrastachar'''.split())
FORMAL = re.compile(r'\b(cha|chha|chaina|chhaina|hunchha|huncha|milcha|bhaircha|bhairahecha)\b')
INFORMAL = re.compile(r'\b(xa|xaina|hunxa|parxa|lagxa|garxa|vako|vayo|xu|xan|xau)\b')
VOICE = re.compile(
    r'\b(malai|mero|meri|hami|hamro|maile|i|my|me|dai|daju|bro|hajur|hjr|sir|didi|bhai|yaar|yar|'
    r'haha\w*|lol|love|wow|plz|please|balen|yama|carry|anmol|suhana|laure|bhagwan|kancha)\b')


def score(text):
    t = ' '.join(re.sub(r'[^\w\s?]', ' ', str(text).lower()).split())
    words = t.split()
    s, why = 0, []
    tmpl = bool(TEMPLATE.search(t))
    if tmpl:
        s += 2; why.append('template')
    if INSTITUTION.search(t):
        s += 1; why.append('institution')
    if NEWSY & set(words):
        s += 1; why.append('newsy')
    if FORMAL.search(t) and not INFORMAL.search(t):
        s += 1; why.append('formal')
    if VOICE.search(t):
        s -= 2; why.append('voice')
    flagged = s >= 2
    return s, flagged, '+'.join(why)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--show', type=int, default=0, help='print N random flagged rows (stdout only)')
    args = ap.parse_args()
    d = pd.read_csv(TRAIN)
    res = [score(t) for t in d.comment_text.astype(str)]
    flags = pd.DataFrame({'row': range(len(d)), 'score': [r[0] for r in res],
                          'flagged': [r[1] for r in res], 'reasons': [r[2] for r in res]})
    f = flags[flags.flagged]
    f[['row', 'score', 'reasons']].to_csv(OUT_CSV, index=False)
    summary = {
        'rows': len(d), 'flagged': len(f), 'share': round(len(f) / len(d), 4),
        'flagged_old_labels': d.sentiment[f.row].value_counts().to_dict(),
        'reasons': dict(Counter(f.reasons).most_common()),
        'note': 'Heuristic first pass (precision over recall); not yet checked against a hand-labelled sample.',
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))
    if args.show:
        for _, r in f.sample(min(args.show, len(f)), random_state=1).iterrows():
            print(f"{r.row}\t{r.score}\t{d.comment_text[r.row]}")


if __name__ == '__main__':
    main()
