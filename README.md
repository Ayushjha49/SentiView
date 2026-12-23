# YouTube Sentiment Analyzer

Sentiment analysis for YouTube comments — built to handle **English, Romanized Nepali, Romanized Hindi, and code-mixed text**. The default model is MuRIL, a multilingual transformer fine-tuned on ~45k labelled comments and served on CPU with ONNX Runtime; a faster MiniLM model and the original BiLSTM + ML ensemble are kept as fallbacks.

![Python](https://img.shields.io/badge/Python-3.10-blue) ![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange) ![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-green) ![Next.js](https://img.shields.io/badge/Next.js-14-black)

---

## What it does

Paste a YouTube URL → fetches comments → classifies each one as positive, negative, or neutral → shows a breakdown with charts.

Works well on comments like *"ekdam ramro video thiyo yaar"* or *"kasto bakwas ho time waste"* which most sentiment tools fail on completely.

---

## Stack

- **Backend** — FastAPI + Python
- **Default model** — MuRIL fine-tuned for sentiment, 8-bit ONNX (onnxruntime; no PyTorch at serving time)
- **Fallbacks** — multilingual MiniLM (ONNX, faster); the original ML ensemble (scikit-learn, XGBoost, TF-IDF) + BiLSTM + Attention (TensorFlow/Keras)
- **Frontend** — Next.js 14 + Tailwind CSS + Recharts
- **Data source** — YouTube Data API v3

---

## Project structure

```
├── backend/
│   ├── src/
│   │   ├── preprocess.py       # text cleaning for romanized Nepali/Hindi
│   │   ├── youtube_fetcher.py  # YouTube API integration
│   │   ├── ml_models.py        # 5 ML models + soft-voting ensemble
│   │   ├── dl_model.py         # BiLSTM + Attention model
│   │   └── config.py           # hyperparameters and paths
│   ├── training/
│   │   ├── train_ml.py
│   │   └── train_dl.py
│   ├── saved_ml_models/        # gitignored
│   ├── saved_dl_models/        # gitignored
│   ├── app.py
│   ├── predictor.py
│   └── schemas.py
├── frontend/
│   ├── pages/
│   ├── components/
│   └── styles/
├── data/                       # gitignored
├── requirements.txt          # → requirements/serve.txt + requirements/train.txt (pinned)
└── backend/.env.example
```

---

## Setup

**1. Clone and install**
```bash
git clone https://github.com/Ayushjha49/SentiView.git
cd SentiView

python -m venv venv
source venv/bin/activate

pip install -r requirements.txt
cd frontend && npm install
```

**2. Environment**
```bash
cp backend/.env.example backend/.env
cp frontend/.env.local.example frontend/.env.local
# add your YOUTUBE_API_KEY to backend/.env
```

Get a free API key at [console.cloud.google.com](https://console.cloud.google.com) → enable YouTube Data API v3 → Credentials → API Key.

**3. Train models**
```bash
cd backend

# ML models (~5-15 min)
python training/train_ml.py --data ../data/processed/comments_cleaned.csv

# DL model (~5-10 min on GPU, use Colab if no GPU)
python training/train_dl.py --data ../data/processed/comments_cleaned.csv
```

**4. Run**
```bash
# terminal 1
cd backend && uvicorn app:app --port 8000 --reload

# terminal 2
cd frontend && npm run dev
```

Open http://localhost:3000

---

## Models

Scored on the **gold-test** split of the hand-checked gold set: 437 Latin-script YouTube comments that no model was trained or tuned on. Every model is scored as served, with the current text cleaning and gold labels (`python -m eval.muril_v2_gold --old muril_v2 --new muril_v4 …`, `python -m eval.evaluate`; full results in `reports/muril_v4_vs_v2.md`). Primary metric = macro-F1 averaged over Romanized Nepali, Nepali-English mix, Romanized Hindi and English, with a 95% bootstrap CI. Speed and memory: 2,000 comments, one at a time, 2 CPU threads, Apple M2.

| Model | Primary macro-F1 [95% CI] | Romanized Nepali | Nepali-English mix | Romanized Hindi | English | Time per 2,000 comments | RAM |
|-------|---------------------------|------|------|------|------|------|------|
| **MuRIL v4 (default)** | **0.769** [0.715, 0.816] | 0.677 | 0.841 | 0.768 | 0.791 | ~50 s | ~0.75 GB |
| MuRIL v2 (fallback, `ONNX_MODEL=muril_v2`) | 0.745 [0.690, 0.786] | 0.737 | 0.793 | 0.683 | 0.768 | ~50 s | ~0.75 GB |
| MiniLM (fallback, `ONNX_MODEL=minilm`) | 0.706 [0.644, 0.752] | 0.657 | 0.759 | 0.651 | 0.757 | ~11 s | ~0.7 GB |
| Old app: ML ensemble + BiLSTM | 0.585 [0.526, 0.633] | 0.526 | 0.651 | 0.559 | 0.603 | ~3 s | ~1.3 GB |

- **The transformers beat the old app by a clear margin** (+0.12 to +0.18). In the earlier paired tests, the CIs for MiniLM and MuRIL v1 against the old app excluded zero, and v4 is further ahead.
- **MuRIL v4** is MuRIL v2 plus three things: one round of pre-training on about 74,000 unlabelled YouTube comments, the 150 most common emojis added to its vocabulary (MuRIL had none, so every emoji was unknown to it), and 2,000 newly labelled YouTube comments.
  - **It makes about 15 % fewer errors on gold** (98 vs 115 on dev + test) and reads emojis: it fixes 10 of v2's 12 emoji-carried mistakes.
  - **The overall gain over v2 (+0.024) is not statistically confirmed.** v4 is better in 87 % of paired-bootstrap resamples; our bar for "clearly better" is 90 %. Romanized Hindi (+0.085) and Nepali-English mix (+0.048) are up. **Romanized Nepali is slightly lower** (−0.061 on test, −0.068 on dev, both within noise).
- **MiniLM** is about four times faster, so use it when speed matters more.
- **Emoji-only comments** (no letters or digits) are labelled from a small emoji list that follows the labelling guide, not by the model: hearts, love and praise emojis and 🙏 = positive, 😂 🤣 alone = neutral, 😡 🤬 👎 = negative. Mixed or unknown emojis still go to the model. No training or gold comment is emoji-only, so the model had never learnt them: a fan video full of lone 💜 came out neutral before this, and positive after. Gold scores are unchanged.
- **Devanagari-only comments** are still skipped.

The server's model is set by `ONNX_MODEL` in `backend/.env` (default `muril_v4,muril_v2,minilm`: the first that loads is used; if none loads, the old models are used). The comment-count picker defaults to 1,000 comments, which takes about 24 s with MuRIL.

### What I tried

Not every training round helped. All of these were scored on gold-test, as in the table above.

- **v3: the new comments counted twice → over-positive.** It was v4's recipe with the 2,000 new YouTube labels repeated in training. It called too many neutral comments positive (35 such errors vs 16 for v2), and Romanized Nepali dropped. It scored 0.728 and was not used.
- **v4: the same data counted once → fixed, and the current default.** It made 98 errors on gold, against v3's 114 and v2's 115 (details above).
- **v5: more data and stricter labels → worse, especially on Romanized Hindi.** It added 1,781 labels (hard Romanized Nepali comments and emoji-only comments) and revised every training label to labelling guide v0.7. It scored 0.746 against v4's 0.769, which is no better than v2. Romanized Hindi fell by 0.094, and that drop is statistically clear. Romanized Nepali, the target of the round, rose only slightly (+0.027, within noise).
  - **Likely cause:** the v0.7 mockery rule. A mocking comment without an explicit insult is now neutral, not negative. That rule moved 200 training labels from negative to neutral, 166 of them SemEval Hinglish tweets. v5's Romanized Hindi errors where a negative comment is called neutral went from 4 to 10.
  - This has not been tested by retraining without that change.
  - **v4 was kept.** Full results: `reports/muril_v5_vs_v4.md`.

---

## Dataset format

```csv
comment_text,sentiment
"This video is amazing!",positive
"kasto bakwas video ho yaar",negative
"okay ho not bad",neutral
```

125k+ comments across English, Romanized Nepali, Romanized Hindi, and code-mixed text.

---

## API

`POST /api/analyze`
```json
{
  "url": "https://youtube.com/watch?v=...", 
  "max_comments": 1000,
  "model": "auto"
}
```

`GET /api/health` — check if models are loaded

`GET /api/demo` — test without an API key

---

## License

MIT
