"""
split_gold.py: split gold v1 into gold-dev (~150) and gold-test (the rest).

    venv/bin/python scripts/gold/split_gold.py

Stratified by (language, sentiment): each cell gives round(n * 150 / 662)
items to dev (at least 1 when the cell has >= 4 items), drawn with a fixed
seed. gold-test is used only for final scores, never for tuning (prompts,
batch size, thresholds, emoji lists).
Output: data/gold/gold_v1_split.csv (item_id, split), committed (IDs only).
"""

import csv
import json
import random
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEV_TARGET = 150
SEED = 20261211


def main():
    rows = [json.loads(l) for l in (ROOT / 'data/gold/gold_v1.jsonl').open()]
    cells = defaultdict(list)
    for r in rows:
        cells[(r['lang'], r['sentiment'])].append(r['item_id'])
    rng = random.Random(SEED)
    frac = DEV_TARGET / len(rows)
    dev = set()
    for key in sorted(cells):
        ids = sorted(cells[key])
        k = round(len(ids) * frac)
        if k == 0 and len(ids) >= 4:
            k = 1
        dev.update(rng.sample(ids, k))
    out = ROOT / 'data/gold/gold_v1_split.csv'
    with out.open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['item_id', 'split'])
        for r in rows:
            w.writerow([r['item_id'], 'dev' if r['item_id'] in dev else 'test'])
    by = defaultdict(lambda: [0, 0])
    for r in rows:
        by[r['lang']][r['item_id'] in dev] += 1
    print(f'dev {len(dev)}  test {len(rows) - len(dev)}')
    for lang, (t, d) in sorted(by.items()):
        print(f'  {lang:10s} dev {d:3d}  test {t:3d}')


if __name__ == '__main__':
    main()
