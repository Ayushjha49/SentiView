# SentiView: YouTube Comment Sentiment Analyzer

SentiView reads the comments on a YouTube video and labels each one positive, negative or neutral, including comments written in Roman Nepali and Hinglish.

**Live demo:** https://sentiview-lilac.vercel.app

The backend sleeps when unused, so the first analysis can take longer, and the online version analyzes up to 5,000 comments.

![SentiView results page: overall verdict, sentiment chart, analysis stats and labeled comments](docs/images/results.png)
*Example data, not a real video*

## Highlights

- **Clearly better scores:** macro-F1 rose from 0.585 (the original app) to 0.769 (MuRIL v4) on 437 test comments that no model was trained on ([details](#models)).
- **Built for mixed languages:** English, Roman Nepali, Hinglish, and comments that mix them.
- **Large samples:** up to 20,000 of a video's latest comments, or its top comments.
- **No GPU needed:** both models run on a normal CPU with ONNX Runtime.
- **Two models to choose from:** MuRIL v4, the most accurate, or MiniLM, which is about four times faster.

Macro-F1 is a score from 0 to 1 that averages how well the model finds positive, negative and neutral comments, so each of the three counts equally however common it is.

---

## What it does

![SentiView landing page: link box, example videos, top or latest comments, model choice and comment count](docs/images/landing.png)

Paste a YouTube link, then choose top or latest comments, a model, and how many comments to analyze. SentiView fetches the comments, shows live progress, and labels each one. The results page shows:
- the overall verdict, with a one-sentence summary;
- the share of positive, negative and neutral comments;
- how many comments were analyzed and how many were skipped, and why;
- every analyzed comment with its label, which you can filter by label and sort by likes or YouTube order.

It is built for comments like *"ekdam ramro video thiyo yaar"* or *"kasto bakwas ho time waste"*.

---

## My part

The first version, with the ML ensemble and BiLSTM, was a college team project. I rebuilt it on my own: everything listed below is my solo work.
- **A labeled test set:** 662 YouTube comments, labeled in two automated passes. I settled every disagreement by hand and spot-checked a sample of the rest. The model scores are measured on its 437 Latin-script test comments.
- **The MuRIL and MiniLM models:** fine-tuned for sentiment, compressed to 8-bit, and served on CPU. They replaced the original machine-learning ensemble and BiLSTM.
- **Live progress:** each analysis runs as a background job that streams its progress to the page and can be canceled.
- **The new interface:** the current landing and results pages.

The original comment dataset was put together by the team: some rows were labeled by hand, others by a model, and some Nepali comments were generated rather than collected ([docs/DATA_CARD.md](docs/DATA_CARD.md)). The current training data builds on part of it: about 40,800 of MuRIL v4's 50,408 training rows are comments from that dataset, relabeled for this project.

---

## Limits

- Jokes, sarcasm and slang can be labeled wrong.
- Comments written only in Devanagari or other non-Latin scripts are skipped.
- Results describe the comments analyzed, not every viewer.

---

## Stack

![Python](https://img.shields.io/badge/Python-3.10-blue) ![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-CPU-lightgrey) ![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-green) ![Next.js](https://img.shields.io/badge/Next.js-14-black)

- **Backend** — FastAPI + Python
- **Models** — MuRIL fine-tuned for sentiment (default) and multilingual MiniLM (faster), both 8-bit ONNX (onnxruntime; no PyTorch or TensorFlow at serving time)
- **Old baseline (not served)** — ML ensemble (scikit-learn, XGBoost, TF-IDF) + BiLSTM + Attention (TensorFlow/Keras), kept for evaluation only
- **Frontend** — Next.js 14 + Tailwind CSS
- **Data source** — YouTube Data API v3

---

## Project structure

```
├── backend/
│   ├── src/
│   │   ├── preprocess.py       # text cleaning for romanized Nepali/Hindi
│   │   ├── youtube_fetcher.py  # YouTube API integration
│   │   ├── onnx_model.py       # serves a transformer folder with onnxruntime
│   │   ├── model_store.py      # downloads missing model files at startup (deployments)
│   │   ├── ml_models.py        # old baseline: 5 ML models + soft-voting ensemble
│   │   ├── dl_model.py         # old baseline: BiLSTM + Attention model
│   │   └── config.py           # settings, hyperparameters and paths
│   ├── training/
│   │   ├── train_ml.py         # old baseline only
│   │   └── train_dl.py         # old baseline only
│   ├── saved_ml_models/        # gitignored (old baseline)
│   ├── saved_dl_models/        # gitignored (old baseline)
│   ├── app.py
│   ├── limits.py               # public limits: per-visitor hourly limit, daily YouTube budget
│   ├── model_manifest.json     # the model files to serve, with sizes and SHA-256
│   ├── Dockerfile              # code-only server image (built from the repo root)
│   ├── predictor.py            # MuRIL / MiniLM inference
│   ├── legacy_predictor.py     # old ML + BiLSTM, for the baseline evaluation only
│   └── schemas.py
├── frontend/
│   ├── pages/
│   ├── components/
│   └── styles/
├── models/stage4/              # gitignored: transformer folders (muril_v4, minilm, …)
├── data/                       # gitignored
├── requirements/             # serve.txt (server), baseline.txt (old models), train.txt, ci.txt
├── requirements.txt          # everything: → requirements/train.txt (pinned)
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

pip install -r requirements.txt   # everything; see below for smaller installs
cd frontend && npm install
```

| Install | For |
|---|---|
| `pip install -r requirements/serve.txt` | the server only (FastAPI, onnxruntime, tokenizers; no TensorFlow, Keras, XGBoost, scikit-learn or SciPy) |
| `pip install -r requirements/baseline.txt` | plus the old ML + BiLSTM baseline (`eval/evaluate.py`, `backend/training/`) |
| `pip install -r requirements.txt` | plus training and analysis (PyTorch, transformers, pandas) |

**2. Environment**
```bash
cp backend/.env.example backend/.env
cp frontend/.env.local.example frontend/.env.local
# add your YOUTUBE_API_KEY to backend/.env
```

Get a free API key at [console.cloud.google.com](https://console.cloud.google.com) → enable YouTube Data API v3 → Credentials → API Key.

**3. Model files**

The model files are **not in the repo** (each MuRIL folder is about 1 GB). The server needs at least one transformer folder under `models/stage4/`:
- `models/stage4/muril_v4/`: the default;
- `models/stage4/minilm/`: optional, for the faster choice.

Each folder holds `tokenizer.json`, `onnx_meta.json` and the model file that `onnx_meta.json` names. The folders are trained on Colab with `notebooks/stage4_finetune.ipynb` (steps in `docs/COLAB_STAGE4.md`). Then quantize them with `scripts/train/quantize.py` and `scripts/train/quant_check.py --write-meta`.

Without a transformer folder, the server still starts, but `/api/health` says `degraded` and analysis returns 503. If MiniLM is missing, only that choice is disabled.

`backend/training/train_ml.py` and `train_dl.py` only recreate the old ML + BiLSTM baseline, which the app no longer serves:
```bash
cd backend
python training/train_ml.py --data ../data/processed/comments_cleaned.csv   # ~5-15 min
python training/train_dl.py --data ../data/processed/comments_cleaned.csv   # ~5-10 min on GPU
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

The default model is MuRIL v4, a multilingual transformer fine-tuned on about 50,000 labeled comments (50,408 training rows, including about 7,800 Hinglish tweets from SemEval-2020; `reports/trainset_stage4_new_include_semeval_v3_f1.json`) and served on CPU with ONNX Runtime. A faster MiniLM model can be chosen instead. The original ML ensemble + BiLSTM is no longer served; it is kept only as the baseline the transformers are measured against.

Scored on the **gold-test** split of the gold set: 437 Latin-script YouTube comments that no model was trained or tuned on. The gold set's 662 comments were labeled in two independent automated passes by a language model, following `docs/LABELING_GUIDE.md`. A person settled all 97 disagreements by hand and spot-checked 30 agreed labels from the first 500 comments: 3 of the 30 were wrong. Details: [docs/DATA_CARD.md](docs/DATA_CARD.md). Every model is scored as served, with the current text cleaning and gold labels (`python -m eval.muril_v2_gold --old muril_v2 --new muril_v4 …`, `python -m eval.evaluate`; full results in `reports/muril_v4_vs_v2.md`). Primary metric = macro-F1 averaged over Romanized Nepali, Nepali-English mix, Romanized Hindi and English, with a 95% bootstrap CI. Speed and memory: 2,000 comments, one at a time, 2 CPU threads, Apple M2.

| Model | Primary macro-F1 [95% CI] | Romanized Nepali | Nepali-English mix | Romanized Hindi | English | Time per 2,000 comments | RAM |
|-------|---------------------------|------|------|------|------|------|------|
| **MuRIL v4 (default)** | **0.769** [0.715, 0.816] | 0.677 | 0.841 | 0.768 | 0.791 | ~50 s | ~0.75 GB |
| MuRIL v2 (used if v4 is missing) | 0.745 [0.690, 0.786] | 0.737 | 0.793 | 0.683 | 0.768 | ~50 s | ~0.75 GB |
| MiniLM (the "faster" choice) | 0.706 [0.644, 0.752] | 0.657 | 0.759 | 0.651 | 0.757 | ~11 s | ~0.7 GB |
| Old app: ML ensemble + BiLSTM (baseline, not served) | 0.585 [0.526, 0.633] | 0.526 | 0.651 | 0.559 | 0.603 | ~3 s | ~1.3 GB |

- **The transformers beat the old app by a clear margin** (+0.12 to +0.18). In the earlier paired tests, the CIs for MiniLM and MuRIL v1 against the old app excluded zero, and v4 is further ahead.
- **MuRIL v4** is MuRIL v2 plus three things: one round of pre-training on about 74,000 unlabeled YouTube comments, the 150 most common emojis added to its vocabulary (MuRIL had none, so every emoji was unknown to it), and 2,000 newly labeled YouTube comments.
  - **It makes about 15 % fewer errors on gold** (98 vs 115 on dev + test) and reads emojis: it fixes 10 of v2's 12 emoji-carried mistakes.
  - **The overall gain over v2 (+0.024) is not statistically confirmed.** v4 is better in 87 % of paired-bootstrap resamples; our bar for "clearly better" is 90 %. Romanized Hindi (+0.085) and Nepali-English mix (+0.048) are up. **Romanized Nepali is slightly lower** (−0.061 on test, −0.068 on dev, both within noise).
- **MiniLM** is about four times faster, so pick it when speed matters more.
- **Emoji-only comments** (no letters or digits) are labeled from a small emoji list that follows the labeling guide, not by the model: hearts, love and praise emojis and 🙏 = positive, 😂 🤣 alone = neutral, 😡 🤬 👎 = negative. Mixed or unknown emojis still go to the model. No training or gold comment is emoji-only, so the model had never learned them: a fan video full of lone 💜 came out neutral before this, and positive after. Gold scores are unchanged.
- **Devanagari-only comments** are still skipped.

The page offers two models: **MuRIL v4** (most accurate, the default) and **MiniLM** (faster).
- **MuRIL** is set by `ONNX_MODEL` in `backend/.env` (default `muril_v4,muril_v2,minilm`: the first that loads is used). It is loaded at startup.
- **MiniLM** is set by `MINILM_MODEL` (default `minilm`). It is loaded the first time someone picks it, and then kept in memory.
- **If a model can't run**, the server answers 503 and never runs a different model in its place. Each result names the model that really ran.
- **If no transformer loads**, `/api/health` says `degraded` and analysis returns 503. The old models are not a fallback any more.

The comment-count picker defaults to 1,000 comments, which takes about 20 seconds with MuRIL.

### What I tried

Not every training round helped. All of these were scored on gold-test, as in the table above.

- **v3: the new comments counted twice → over-positive.** It was v4's recipe with the 2,000 new YouTube labels repeated in training. It called too many neutral comments positive (35 such errors vs 16 for v2), and Romanized Nepali dropped. It scored 0.728 and was not used.
- **v4: the same data counted once → fixed, and the current default.** It made 98 errors on gold, against v3's 114 and v2's 115 (details above).
- **v5: more data and stricter labels → worse, especially on Romanized Hindi.** It added 1,781 labels (hard Romanized Nepali comments and emoji-only comments) and revised every training label to labeling guide v0.7. It scored 0.746 against v4's 0.769, which is no better than v2. Romanized Hindi fell by 0.094, and that drop is statistically clear. Romanized Nepali, the target of the round, rose only slightly (+0.027, within noise).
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

This is the format of the **original dataset** from the college project: 125,519 labeled rows (123,929 after removing duplicates), mostly English (about 78 %), plus Romanized Nepali, Romanized Hindi and code-mixed text (`docs/DATA_CARD.md`, `docs/RELABEL_PLAN.md`). The old baseline was trained on it.

**MuRIL v4 was not trained on all of it.** Its training set has 50,408 rows: rows relabeled from a sample of this dataset, about 7,800 SemEval-2020 Hinglish tweets, and about 1,800 newly labeled YouTube comments (`reports/trainset_stage4_new_include_semeval_v3_f1.json`).

---

## API

`POST /api/analyze`
```json
{
  "url": "https://youtube.com/watch?v=...", 
  "max_comments": 1000,
  "model": "muril"
}
```
`max_comments` is clamped to 10 to `MAX_COMMENTS` (default 20,000), or to `PUBLIC_MAX_COMMENTS` when that is lower. `order` is `"relevance"` (top comments; YouTube shares only about 1,200) or `"time"` (latest comments, up to 20,000). On an M2, 20,000 latest comments take about 1.5 minutes with MiniLM and about 5.5 minutes with MuRIL.

`model` is `"muril"` (default; `"auto"` means the same) or `"minilm"`. The old values `ml`, `dl`, `ensemble` and `transformer` are rejected with HTTP 422. The response's `model_used` and `model_label` (e.g. `MuRIL v4`) name the model that ran.

`GET /api/health` — status (`ok` or `degraded`), which models are available and loaded (it does not load MiniLM to check), `max_comments` (the page's slider maximum) and `analyses_per_hour` (`null` = no limit)

`POST /api/jobs` starts an analysis and returns its `events_url` (live progress over Server-Sent Events; a reconnecting client sends `Last-Event-ID` and gets only the events it missed) and `comments_url`. With the public limits on, a busy server or a visitor over the hourly limit gets HTTP 429 with `Retry-After`, and a spent daily YouTube budget gets 503; each has a plain message that the page shows.

`GET /api/demo` — test without an API key

---

## Deploying

Free plan: the frontend on Vercel, the backend container on Azure Container Apps with one replica. Nothing here creates cloud resources; these are the pieces to do it with.

**Image.** `backend/Dockerfile` builds a code-only image: Python 3.11 slim, the serving requirements, a non-root user, one uvicorn worker on `$PORT` (default 8000). The build context is the repo root, and `/.dockerignore` is an allowlist, so no `.env`, data, model files, frontend or old-baseline code goes in. The **Backend image** workflow (`.github/workflows/backend-image.yml`, started by hand from the Actions tab) builds it for linux/amd64 and pushes it to `ghcr.io/<owner>/sentiview-backend`.

**Model files.** They stay out of the image and out of the repo. Upload these six files to private storage, keeping the folder names, and set `MODEL_BASE_URL` to the container's URL with a read-only token in its query string:

| File | Size |
|---|---|
| `muril_v4/model.w8_a8_e8.onnx` | 252,660,141 bytes (241 MB) |
| `muril_v4/tokenizer.json` | 6,434,931 bytes |
| `muril_v4/onnx_meta.json` | 128 bytes |
| `minilm/model.int8_pc.onnx` | 118,506,979 bytes (113 MB) |
| `minilm/tokenizer.json` | 17,098,241 bytes |
| `minilm/onnx_meta.json` | 127 bytes |

At startup, a model folder that is missing is downloaded from `<MODEL_BASE_URL>/<folder>/<file>` and each file is checked against its SHA-256 in `backend/model_manifest.json` (`scripts/deploy/write_model_manifest.py` rewrites it after a model change). The URL is never logged. Without `MODEL_BASE_URL`, or with the files already on disk, nothing is downloaded.

**Public limits.** All are set with environment variables and are off when unset, so a local server keeps 20,000 comments and no limits:

| Setting | Online | What it does |
|---|---|---|
| `PUBLIC_MAX_COMMENTS` | `5000` | most comments per analysis; the page reads it from `/api/health` and adjusts the slider and its text |
| `RATE_LIMIT_PER_HOUR` | e.g. `5` | analyses each visitor may start per rolling hour |
| `TRUSTED_PROXY_HOPS` | `1` | read the visitor's address from the entry the platform's proxy appends to `X-Forwarded-For` (a value the visitor sends themselves is ignored) |
| `YOUTUBE_DAILY_QUOTA` | e.g. `9000` | YouTube API units per day (capped at 9,999, below YouTube's free 10,000); every request is counted, and none is sent past the budget |
| `MAX_CONCURRENT_JOBS` | `1` | one analysis at a time; others get "busy, try again in a minute" |
| `SSE_MAX_STREAM_SECONDS` | `200` | Azure ends requests after about 4 minutes, so the server closes the progress stream first and the browser resumes it without losing events (`tests/test_sse_reconnect.py`) |

The counters live in memory: a restart or a new replica starts them again.

**Measured on the M2** (light install, both models downloaded from a local server): startup with the download about 3 s, of which the download of 378 MB took 0.8 s on the local network; memory about 0.78 GB with MuRIL loaded and about 1.0 GB once MiniLM has run too; 5,000 comments in about 76 s with MuRIL and 20 s with MiniLM.

**CI** (`.github/workflows/ci.yml`) runs the backend tests twice: with the serving requirements only, which also checks that none of the heavy libraries is installed, and with the old baseline's libraries added.

---

## License

MIT
