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
git clone <your-repo>
cd youtube-sentiment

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

Scored on the **gold-test** split of the hand-checked gold set: 437 Latin-script YouTube comments that no model was trained or tuned on (`python -m eval.stage4_gold`; full results in `reports/stage4_models.md` and `reports/muril_v2_vs_v1.md`). Primary metric = macro-F1 averaged over Romanized Nepali, Nepali-English mix, Romanized Hindi and English, with a 95% bootstrap CI. Speed and memory: 2,000 comments, one at a time, 2 CPU threads, Apple M2.

| Model | Primary macro-F1 [95% CI] | Romanized Nepali | Nepali-English mix | Romanized Hindi | English | Time per 2,000 comments | RAM |
|-------|---------------------------|------|------|------|------|------|------|
| **MuRIL v2 (default)** | **0.738** [0.681, 0.781] | 0.741 | 0.782 | 0.669 | 0.760 | ~47 s | ~0.75 GB |
| MuRIL v1 (fallback, `ONNX_MODEL=muril`) | 0.714 [0.659, 0.759] | 0.673 | 0.816 | 0.641 | 0.726 | ~47 s | ~0.75 GB |
| MiniLM (fallback, `ONNX_MODEL=minilm`) | 0.702 [0.642, 0.748] | 0.614 | 0.788 | 0.650 | 0.755 | ~11 s | ~0.7 GB |
| Old app: ML ensemble + BiLSTM | 0.582 [0.524, 0.631] | 0.526 | 0.651 | 0.548 | 0.603 | ~3 s | ~1.3 GB |

- **The transformers beat the old app by a clear margin** (v1 and MiniLM: +0.12 to +0.13; the paired-bootstrap CIs exclude zero).
- **MuRIL v2** is MuRIL v1 retrained with about 8,700 relabelled Romanized Hindi (Hinglish) tweets from SemEval-2020. Its gain over v1 (+0.024) is small and not statistically proven (paired CI [−0.020, +0.067]), and it dipped slightly on Nepali-English mix (−0.035, within noise).
- **MuRIL v1 and MiniLM are close overall** (difference +0.012, within the CI). MuRIL was chosen over MiniLM because it is ahead on Romanized Nepali in every measurement: training validation 0.76 vs 0.72, gold-dev and gold-test.
- **MiniLM** is about four times faster, so use it when speed matters more.
- **Devanagari-only comments** are still skipped.

The server's model is set by `ONNX_MODEL` in `backend/.env` (default `muril_v2,muril,minilm`: the first that loads is used; if none loads, the old models are used). The comment-count picker defaults to 1,000 comments, which takes about 24 s with MuRIL.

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
