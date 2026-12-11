"""
Stage 3.3 follow-up: re-check the positive -> neutral label-noise suspects against
LABELING_GUIDE.md rule 7 (v0.2): a comment is Positive only if it states an explicit positive
attitude (praise, approval, thanks, affection, excitement, agreement); otherwise Neutral.

The training text is lower-case ASCII without emoji, so the check is a word list of explicit
positive attitude markers (English, Romanized Nepali, Romanized Hindi):
  - no marker   -> "confirm_neutral" (the suspect's suggested correction stands)
  - any marker  -> "keep_positive"   (the given label stays; suspect rejected)
The rule's accuracy is estimated by a manual audit of a random sample (see PLAN.md).
Ambiguous words (like, lol, haha, happy, funny, deserve, king, hero, cool, fire, win) were removed
after a first audit showed they mostly fire on non-positive comments ("looks like", "happy hogan").

Input : data/processed/label_noise_v1.csv, data/processed/comments_cleaned.csv (read in memory)
Output: data/processed/label_noise_v1_pos2neu_recheck.csv  (row, decision, n_markers; no text)
        reports/label_noise_v1_pos2neu_recheck.json        (counts only)
Use --sample N to print N random rows per decision for the manual audit (stdout only).
"""
import argparse
import json
import random
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

POSITIVE_MARKERS = frozenset('''
love loved loving lovely loves best great good nice awesome amazing
beautiful brilliant excellent fantastic perfect superb wonderful incredible outstanding epic
legend legendary masterpiece goat lit cute sweet adorable gorgeous stunning fabulous
favourite favorite fav fave enjoy enjoyed enjoying glad proud blessed
thank thanks thankyou thx tq appreciate appreciated respect salute congrats congratulations congratz
wow yay hype hyped excited exciting goosebumps chills wholesome hilarious genius talented
inspiring inspired inspiration helpful recommend underrated banger slaps classic iconic bless
thrilled rewatching cinema
ramro ramrai babal dami khatra mitho maya mayalu manparyo manpareko
dhanyabad dhanyawad subhakamana shubhakamana badhai jhakkas
accha acha achha achchha mast zabardast jabardast badhiya badiya shandar kamaal kamal
dhamaal pyaar pyar shukriya dhanyavad maza mazaa waah wah
'''.replace('_', ' ').split())
_TOKEN = re.compile(r"[a-z]+")


def n_markers(text: str) -> int:
    return sum(t in POSITIVE_MARKERS for t in _TOKEN.findall(text))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sample', type=int, default=0)
    ap.add_argument('--seed', type=int, default=11)
    args = ap.parse_args()

    sus = pd.read_csv(ROOT / 'data/processed/label_noise_v1.csv')
    sus = sus[(sus['given'] == 'positive') & (sus['suggested'] == 'neutral')].copy()
    text = pd.read_csv(ROOT / 'data/processed/comments_cleaned.csv', usecols=['comment_text'])['comment_text']
    sus['n_markers'] = [n_markers(str(text.iloc[r])) for r in sus['row']]
    sus['decision'] = ['keep_positive' if n else 'confirm_neutral' for n in sus['n_markers']]

    sus[['row', 'decision', 'n_markers']].to_csv(
        ROOT / 'data/processed/label_noise_v1_pos2neu_recheck.csv', index=False)
    counts = sus['decision'].value_counts().to_dict()
    report = {'suspects_pos_to_neu': int(len(sus)), 'decisions': {k: int(v) for k, v in counts.items()},
              'rule': 'LABELING_GUIDE.md v0.2 rule 7 (explicit positive attitude marker present?)'}
    (ROOT / 'reports/label_noise_v1_pos2neu_recheck.json').write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))

    if args.sample:
        rng = random.Random(args.seed)
        for dec in ('confirm_neutral', 'keep_positive'):
            rows = sus[sus['decision'] == dec]['row'].tolist()
            print(f'\n=== sample: {dec} ===')
            for r in rng.sample(rows, min(args.sample, len(rows))):
                print(f'{r}\t{str(text.iloc[r])[:140]}')


if __name__ == '__main__':
    main()
