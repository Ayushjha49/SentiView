"""
=============================================================================
config.py — Central configuration for all models, paths, and API settings
=============================================================================
"""

import os
from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────────
ROOT_DIR = Path(__file__).resolve().parent.parent.parent  # project root
DATA_DIR = ROOT_DIR / 'data'
RAW_DATA = DATA_DIR / 'raw' / 'comments_raw.csv'
PROCESSED_DATA = DATA_DIR / 'processed' / 'comments_cleaned.csv'
ML_SAVE_DIR = ROOT_DIR / 'backend' / 'saved_ml_models'
DL_SAVE_DIR = ROOT_DIR / 'backend' / 'saved_dl_models'
SAVE_DIR = ML_SAVE_DIR  # backwards compat alias
LOG_DIR = ROOT_DIR / 'logs'

ML_SAVE_DIR.mkdir(parents=True, exist_ok=True)
DL_SAVE_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)


# ── API ────────────────────────────────────────────────────────────────────
def _int_env(name: str, default: int) -> int:
    """Integer setting; an empty value means the default."""
    value = os.getenv(name, '').strip()
    return int(value) if value else default


YOUTUBE_API_KEY = os.getenv('YOUTUBE_API_KEY', '')
MAX_COMMENTS = int(os.getenv('MAX_COMMENTS', '20000'))  # Latest comments; Top stops near 1,200 (YouTube)


# ── Public deployment limits (all off when unset, as on a local machine) ────
#   PUBLIC_MAX_COMMENTS   lower cap on comments per analysis (e.g. 5000 online);
#                         the cap in force is COMMENT_LIMIT, shown in /api/health.
#   RATE_LIMIT_PER_HOUR   analyses each visitor may start per rolling hour.
#   TRUSTED_PROXY_HOPS    proxies in front of the server that append the visitor's
#                         address to X-Forwarded-For (1 behind Azure Container Apps
#                         ingress). 0 = use the TCP peer address and ignore the header.
#   YOUTUBE_DAILY_QUOTA   YouTube Data API units this server may spend per day
#                         (YouTube's day starts at midnight Pacific time). Kept
#                         below YouTube's 10,000: higher values are capped at 9,999.
#   MAX_CONCURRENT_JOBS   (below) 1 = one analysis at a time.
# limits.py applies them; the counters are in memory and start again at a restart.
PUBLIC_MAX_COMMENTS = _int_env('PUBLIC_MAX_COMMENTS', 0)
COMMENT_LIMIT = min(MAX_COMMENTS, PUBLIC_MAX_COMMENTS) if PUBLIC_MAX_COMMENTS > 0 else MAX_COMMENTS
RATE_LIMIT_PER_HOUR = _int_env('RATE_LIMIT_PER_HOUR', 0)
TRUSTED_PROXY_HOPS = _int_env('TRUSTED_PROXY_HOPS', 0)
YOUTUBE_QUOTA_CEILING = 9_999  # YouTube's free daily quota is 10,000 units
YOUTUBE_DAILY_QUOTA = min(_int_env('YOUTUBE_DAILY_QUOTA', 0), YOUTUBE_QUOTA_CEILING)
COMMENT_ORDER = os.getenv('COMMENT_ORDER', 'relevance')  # 'relevance' or 'time'
FETCH_TIMEOUT_SECONDS = int(os.getenv('FETCH_TIMEOUT_SECONDS', '300'))  # 0 = no limit


# ── Stage 4 transformers served with onnxruntime (src/onnx_model.py) ────────
# The app is transformer-only. Two models can be served side by side:
#   ONNX_MODEL   the main model (request model 'auto' or 'muril'), loaded at
#                startup: comma-separated folder names under models/stage4/ (or
#                paths), tried in order; the first that loads is served.
#                Default: MuRIL v4 (owner decision 2026-12-22: gold-test 0.769 vs
#                v2 0.745, not significant, reports/muril_v4_vs_v2.md; ~50 s per
#                2,000 comments on the M2), then MuRIL v2, then MiniLM as the
#                last resort.
#   MINILM_MODEL the faster model (request model 'minilm', ~11 s per 2,000),
#                loaded on its first request and then kept in memory.
# If no ONNX_MODEL choice loads, /api/health reports 'degraded' and analysis
# returns 503. The old ML + BiLSTM models are not served any more
# (legacy_predictor.py keeps them for the baseline evaluation only).
STAGE4_MODELS_DIR = Path(os.getenv('MODELS_DIR') or ROOT_DIR / 'models' / 'stage4')
# MODEL_BASE_URL (optional): where src/model_store.py downloads a model folder that is
# missing at startup: <MODEL_BASE_URL>/<folder>/<file>, e.g. a private storage container
# URL with a read-only access token in its query string. It is a secret and never logged.
# Only the files listed in backend/model_manifest.json are fetched, and each is checked
# against its SHA-256 there. Unset: nothing is downloaded (local behavior).
MODEL_BASE_URL = os.getenv('MODEL_BASE_URL', '').strip()
ONNX_MODEL = os.getenv('ONNX_MODEL', 'muril_v4,muril_v2,minilm')
MINILM_MODEL = os.getenv('MINILM_MODEL', 'minilm')
ONNX_THREADS = int(os.getenv('ONNX_THREADS', '2'))  # the deployment target has 2 CPUs

# ── Analysis jobs (progress over Server-Sent Events) ────────────────────────
MAX_CONCURRENT_JOBS = int(os.getenv('MAX_CONCURRENT_JOBS', '2'))  # more → 429
JOB_TTL_SECONDS = int(os.getenv('JOB_TTL_SECONDS', '1800'))  # finished jobs kept this long
MAX_STORED_JOBS = int(os.getenv('MAX_STORED_JOBS', '50'))  # oldest finished jobs dropped first
# Total per-comment rows kept across finished jobs (memory cap: five 20,000-comment
# runs, roughly 100 MB). Oldest finished jobs are dropped first, never the newest.
MAX_STORED_COMMENTS = int(os.getenv('MAX_STORED_COMMENTS', '100000'))
# Longest a live-progress stream stays open, in seconds (0 = no limit). Azure Container
# Apps ends requests after about 4 minutes, so online it is set below that (e.g. 200):
# the server then closes the stream itself and the browser reconnects at once with
# Last-Event-ID, getting only the events it has not seen (tests/test_sse_reconnect.py).
SSE_MAX_STREAM_SECONDS = _int_env('SSE_MAX_STREAM_SECONDS', 0)


# ── Text Preprocessing ─────────────────────────────────────────────────────
class PreprocessConfig:
    MIN_TEXT_LEN = 3
    MAX_TEXT_LEN = 500


# ── TF-IDF (for ML models) ─────────────────────────────────────────────────
class TFIDFConfig:
    # Word-level
    WORD_MAX_FEATURES = 70000  # increased: better OOV coverage for romanized words
    WORD_NGRAM_RANGE = (1, 3)  # unigrams, bigrams, trigrams
    WORD_MIN_DF = 2
    WORD_MAX_DF = 0.95
    WORD_SUBLINEAR_TF = True

    # Character-level — critical for romanized/code-mixed spelling variants
    # e.g. "ramro", "raamro", "ramrooo" all meaning good/nice
    CHAR_MAX_FEATURES = 40000  # increased
    CHAR_NGRAM_RANGE = (2, 5)
    CHAR_MIN_DF = 3
    CHAR_MAX_DF = 0.95
    CHAR_SUBLINEAR_TF = True

    # Combined TF-IDF weights
    WORD_WEIGHT = 0.7
    CHAR_WEIGHT = 0.3


# ── ML Model Hyperparameters ───────────────────────────────────────────────
class MLConfig:
    RANDOM_SEED = 42
    VAL_SIZE = 0.01  # 1% val / 99% train — no test split

    # Logistic Regression
    # saga solver is faster than lbfgs for large datasets (>50k samples).
    # penalty and n_jobs removed — both deprecated in sklearn 1.8.
    LR_C = 10.0
    LR_MAX_ITER = 2000
    LR_SOLVER = 'saga'

    # Linear SVM
    SVM_C = 2.0
    SVM_MAX_ITER = 3000

    # XGBoost
    # Shallower trees (depth=5) + lower LR (0.05) + more estimators (500)
    # generalizes better than fewer deep trees on sparse TF-IDF features.
    XGB_N_ESTIMATORS = 500
    XGB_MAX_DEPTH = 5
    XGB_LEARNING_RATE = 0.05
    XGB_SUBSAMPLE = 0.8
    XGB_COL_SAMPLE = 0.7


# ── Deep Learning Hyperparameters ──────────────────────────────────────────
class DLConfig:
    # Values below match the trained model (saved_dl_models/dl_meta.json,
    # written by training/write_dl_meta.py; audit MC-09). At inference the
    # sequence length is read from the loaded model, not from here.
    VOCAB_SIZE = 80000  # tokenizer num_words (word_index has 69,981 entries)
    MAX_SEQ_LEN = 64  # model input length
    OOV_TOKEN = '<OOV>'
    EMBED_DIM = 200
    LSTM_UNITS = 128  # first BiLSTM; the second has 64
    LSTM_DROPOUT = 0.3
    LSTM_REC_DROP = 0.2
    DENSE_UNITS = 64
    DROPOUT = 0.4
    BATCH_SIZE = 256
    EPOCHS = 30
    LEARNING_RATE = 1e-3
    L2_LAMBDA = 1e-4
    TEST_SIZE = 0.15
    VAL_SIZE = 0.15
    NUM_CLASSES = 3
    RANDOM_SEED = 42


# ── Inference / Prediction ─────────────────────────────────────────────────
class InferenceConfig:
    PRIMARY_MODEL = 'auto'  # request model when none is given: the ONNX_MODEL model
    # Old ML + BiLSTM ensemble weights, used only by legacy_predictor.py (baseline evaluation).
    DL_WEIGHT = 0.7
    ML_WEIGHT = 0.3
    CONFIDENCE_THRESHOLD = 0.45
    LABELS = ['negative', 'neutral', 'positive']
    LABEL_MAP = {0: 'negative', 1: 'neutral', 2: 'positive'}


# ── Saved Model Filenames ──────────────────────────────────────────────────
class ModelFiles:
    TFIDF_WORD = str(ML_SAVE_DIR / 'tfidf_word.pkl')
    TFIDF_CHAR = str(ML_SAVE_DIR / 'tfidf_char.pkl')
    LABEL_ENCODER = str(ML_SAVE_DIR / 'label_encoder.pkl')
    ML_ENSEMBLE = str(ML_SAVE_DIR / 'ml_ensemble.pkl')
    ML_LR = str(ML_SAVE_DIR / 'ml_lr.pkl')
    ML_SVM = str(ML_SAVE_DIR / 'ml_svm.pkl')
    ML_XGB = str(ML_SAVE_DIR / 'ml_xgb.pkl')
    DL_MODEL = str(DL_SAVE_DIR / 'dl_bilstm_final.keras')
    DL_TOKENIZER = str(DL_SAVE_DIR / 'dl_tokenizer.pkl')
    DL_LABEL_ENCODER = str(DL_SAVE_DIR / 'dl_label_encoder.pkl')
    DL_TEXT_CLEANER = str(DL_SAVE_DIR / 'dl_text_cleaner.pkl')
