"""
zeroshot_xlmr.py: zero-shot scores of cardiffnlp/twitter-xlm-roberta-base-sentiment on gold v1.

Needs torch + transformers, which are not in this project's venv (disk). Run it
with any Python that has them, then score the output with the normal eval:

    <python-with-torch> eval/zeroshot_xlmr.py
    venv/bin/python -m eval.evaluate --model none --split dev  --external xlmr_zeroshot=data/gold/preds_xlmr_zeroshot_raw.csv
    venv/bin/python -m eval.evaluate --model none --split test --external xlmr_zeroshot=data/gold/preds_xlmr_zeroshot_raw.csv

The model is fine-tuned from xlm-roberta-base and uses its tokenizer unchanged,
so the tokenizer is loaded from xlm-roberta-base (fast tokenizer.json; no
sentencepiece package needed). Input is the raw comment with the model card's
preprocessing (@user, http). No Devanagari skipping: the model sees every row.
Output (no text): data/gold/preds_xlmr_zeroshot_raw.csv (+ .json with latency).
"""

import csv
import json
import re
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
MODEL = 'cardiffnlp/twitter-xlm-roberta-base-sentiment'
TOKENIZER = 'xlm-roberta-base'
OUT = ROOT / 'data' / 'gold' / 'preds_xlmr_zeroshot_raw.csv'


def prep(text):
    text = re.sub(r'@\w+', '@user', text)
    return re.sub(r'http\S+', 'http', text)


def main():
    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained(TOKENIZER)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL).eval()
    labels = [model.config.id2label[i].lower() for i in range(3)]
    assert labels == ['negative', 'neutral', 'positive'], labels
    rows = [json.loads(l) for l in (ROOT / 'data/gold/gold_v1.jsonl').open()]
    texts = [prep(r['text']) for r in rows]

    def run(batch_texts):
        out = []
        with torch.inference_mode():
            for i in range(0, len(batch_texts), 32):
                enc = tok(
                    batch_texts[i : i + 32],
                    padding=True,
                    truncation=True,
                    max_length=128,
                    return_tensors='pt',
                )
                out.append(torch.softmax(model(**enc).logits, -1).numpy())
        return np.concatenate(out)

    run(texts[:32])  # warm-up
    t0 = time.perf_counter()
    proba = run(texts)
    secs = time.perf_counter() - t0
    with OUT.open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['item_id', 'p_negative', 'p_neutral', 'p_positive'])
        for r, p in zip(rows, proba):
            w.writerow([r['item_id'], *[f'{x:.4f}' for x in p]])
    meta = {
        'latency_ms_per_1k': secs / len(texts) * 1e6,
        'latency_note': f'{len(texts)} gold comments, one run after warm-up, batch 32, max_length 128, '
        f'torch {torch.__version__} CPU 4 threads, Apple M2, fp32',
    }
    Path(str(OUT) + '.json').write_text(json.dumps(meta, indent=2))
    print(f'{len(rows)} rows in {secs:.1f}s -> {OUT.relative_to(ROOT)}')


if __name__ == '__main__':
    main()
