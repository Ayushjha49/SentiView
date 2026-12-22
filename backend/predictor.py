"""
=============================================================================
predictor.py — Unified inference engine for ML + DL sentiment prediction
=============================================================================

PREDICTION FLOW:
  0. Comments without usable text are skipped and counted (preprocess.skip_reason)
  Default ('auto'): the Stage 4 transformer (ONNX, src/onnx_model.py): the first
  folder in ONNX_MODEL that loads (default 'muril_v4,muril_v2,minilm'); otherwise steps 1-3 below.
  1. Raw comment texts  →  each model's own TextCleaner  →  Cleaned texts
  2a. ML-cleaned texts  →  TF-IDF  →  ML Ensemble  →  probabilities
  2b. DL-cleaned texts  →  Tokenize/Pad  →  BiLSTM  →  probabilities
  3. Weighted blend of ML + DL probabilities  →  Final predictions
  4. Aggregate per-comment predictions  →  Video-level summary

CACHING:
  Models are loaded once and kept in memory for fast repeated inference.
"""

import logging
import os
import pickle
import re
import sys
import time
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Dict, List, Optional, Tuple

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

logger = logging.getLogger(__name__)

from src.lang_markers import is_supported_language  # noqa: E402


class NoValidCommentsError(ValueError):
    """Every fetched comment was skipped (empty, spam, unsupported script)."""


class AnalysisCancelled(Exception):
    """The caller asked to stop (should_stop returned True)."""


# Request modes. 'auto' = transformer if loaded, else the ML + DL ensemble.
MODES = ('auto', 'transformer', 'ensemble', 'ml', 'dl')


@lru_cache(maxsize=50_000)
def _is_displayable_comment(text: str) -> bool:
    """
    True if the comment is suitable as a sample in top_positive / top_negative.
    Deterministic (no langdetect; audit MC-06) and cached with a bounded LRU.

    1. Letters must be ASCII (rejects other scripts, Devanagari and accented
       Latin such as Spanish/Portuguese).
    2. At least 3 words containing letters (ignores timestamps, numbers).
    3. Emoji/symbols at most 30% of characters.
    4. Looks like English, Romanized Nepali or Romanized Hindi
       (src/lang_markers.py).

    Only affects which comments are DISPLAYED; all classified comments
    still count toward the distribution.
    """
    if any(c.isalpha() and ord(c) > 127 for c in text):
        return False
    alpha_words = [w for w in text.split() if re.search(r'[a-zA-Z]', w)]
    if len(alpha_words) < 3:
        return False
    non_ascii = sum(1 for c in text if ord(c) > 127)
    if non_ascii / max(len(text), 1) > 0.30:
        return False
    return is_supported_language(text)


@dataclass
class CommentPrediction:
    text: str
    sentiment: str  # 'positive', 'negative', 'neutral'
    confidence: float
    scores: Dict[str, float]  # {'positive': 0.7, 'negative': 0.1, 'neutral': 0.2}
    likes: int = 0
    published: str = ''  # ISO time from the API ('' for demo comments)
    language: str = 'unknown'  # lang_markers.guess_language (heuristic)


@dataclass
class VideoSentimentResult:
    video_id: str
    video_title: str
    channel: str
    thumbnail: str
    total_comments_video: int
    fetched_count: int  # comments received from the API
    analyzed_count: int  # comments actually classified
    skipped: Dict[str, int]  # reason -> count (see preprocess.SKIP_REASONS)
    overall_sentiment: str  # plurality label
    verdict_strength: str  # 'clear' | 'lean' | 'split'
    net_score: float  # (positive - negative) / analysed, in [-1, 1]
    agreement: float  # share of comments in the plurality label, [0, 1]
    margin_pp: float  # plurality share minus runner-up share, percentage points
    mean_model_confidence: float  # mean of per-comment max probability, [0, 1]
    distribution: Dict[str, float]  # percentages
    avg_scores: Dict[str, float]  # average probabilities
    top_positive: List[str]
    top_negative: List[str]
    processing_time_s: float
    model_used: str
    comment_predictions: List[CommentPrediction] = field(default_factory=list)
    consumer_timed_out: bool = False  # stopped waiting for the fetcher (partial result)


# Verdict-strength thresholds, in percentage points between the top two labels.
# These are presentation thresholds, not accuracy claims: a 'clear' verdict
# still inherits the model's own error rate (see docs/AUDIT.md EV-01).
CLEAR_MARGIN_PP = 10.0
LEAN_MARGIN_PP = 5.0

# Deterministic tie-break for the plurality label: on an exact tie prefer
# the less extreme reading.
_TIE_PRIORITY = {'neutral': 0, 'positive': 1, 'negative': 2}


def summarize_predictions(labels: List[str], proba: np.ndarray, label_order: List[str]) -> Dict:
    """
    Video-level summary of per-comment predictions.

    Pure function (no models), so it is unit-tested directly.
    """
    n = len(labels)
    if n == 0:
        raise NoValidCommentsError('No valid comments to analyze.')
    counts = {lab: labels.count(lab) for lab in label_order}
    shares = {lab: counts[lab] / n for lab in label_order}

    ranked = sorted(label_order, key=lambda lab: (-counts[lab], _TIE_PRIORITY.get(lab, 9)))
    top, second = ranked[0], ranked[1]
    margin_pp = round((shares[top] - shares[second]) * 100, 1)
    if margin_pp >= CLEAR_MARGIN_PP:
        strength = 'clear'
    elif margin_pp >= LEAN_MARGIN_PP:
        strength = 'lean'
    else:
        strength = 'split'

    return {
        'overall_sentiment': top,
        'verdict_strength': strength,
        'margin_pp': margin_pp,
        'agreement': round(shares[top], 3),
        'net_score': round(shares.get('positive', 0) - shares.get('negative', 0), 3),
        'mean_model_confidence': round(float(proba.max(axis=1).mean()), 3),
        'distribution': {lab: round(shares[lab] * 100, 1) for lab in label_order},
        'avg_scores': {lab: float(proba[:, j].mean()) for j, lab in enumerate(label_order)},
    }


class SentimentPredictor:
    """
    Unified predictor that loads and runs ML and/or DL models.

    Lazy-loads models on first use and caches them.
    Thread-safe for FastAPI concurrent requests (models are read-only after load).
    """

    LABELS = ['negative', 'neutral', 'positive']

    def __init__(self, config=None):
        if config is None:
            from src.config import InferenceConfig, ModelFiles

            self.cfg = InferenceConfig
            self.files = ModelFiles
        else:
            self.cfg = config['inference']
            self.files = config['files']

        from src.preprocess import TextCleaner

        self._ml_model = None
        self._tfidf = None
        self._ml_le = None
        self._dl_model = None
        self._dl_tokenizer = None
        self._dl_cleaner = None
        self._dl_le = None
        self._ml_cleaner = None
        # Model-independent cleaner (no stopword removal) used only to decide
        # whether a comment has any usable text (preprocess.skip_reason).
        self._base_cleaner = TextCleaner()

        self._ml_loaded = False
        self._dl_loaded = False
        self._onnx = None  # OnnxSentimentModel
        self._onnx_loaded = False
        self.onnx_error: Optional[str] = None  # why the configured model did not load

    # ── Stage 4 transformer (ONNX) ────────────────────────────────────────
    def load_onnx(self, setting: Optional[str] = None):
        """Load the first folder in ONNX_MODEL (or `setting`) that loads: a comma-separated
        list tried in order, e.g. 'muril_v4,muril_v2,minilm'. Raises RuntimeError if none is available."""
        if self._onnx_loaded:
            return
        from src import config
        from src.onnx_model import OnnxSentimentModel, resolve_model_dir

        value = config.ONNX_MODEL if setting is None else setting
        names = [n.strip() for n in (value or '').split(',') if n.strip()]
        if not names:
            raise RuntimeError('No transformer configured (ONNX_MODEL is empty).')
        errors = []
        for name in names:
            model_dir = resolve_model_dir(name, config.STAGE4_MODELS_DIR)
            try:
                self._onnx = OnnxSentimentModel(model_dir, threads=config.ONNX_THREADS)
            except Exception as e:  # missing files, bad meta, onnxruntime not installed
                errors.append(f'{name}: {type(e).__name__}: {e}')
                logger.warning(f'[Predictor] Transformer {name!r} not loaded ({type(e).__name__}: {e})')
                continue
            self._onnx_loaded = True
            self.onnx_error = '; '.join(errors) or None  # earlier choices that failed, if any
            logger.info(f'[Predictor] Transformer {name!r} loaded ({self._onnx.file})')
            return
        self.onnx_error = '; '.join(errors)
        logger.error(f'[Predictor] No transformer loaded ({self.onnx_error})')
        kinds = ', '.join(sorted({e.split(': ')[1] for e in errors}))
        raise RuntimeError(f'Transformer model unavailable ({kinds}).')

    def predict_onnx(self, texts: List[str]) -> np.ndarray:
        """Stage 4 transformer on raw texts. Returns (N, 3) probabilities."""
        self.load_onnx()
        return self._onnx.proba(texts)

    @property
    def transformer_name(self) -> Optional[str]:
        return self._onnx.name if self._onnx_loaded else None

    def loaded_models(self) -> List[str]:
        loaded = []
        if self._onnx_loaded:
            loaded.append(f'transformer:{self._onnx.name}')
        if self._ml_loaded:
            loaded.append('ml_ensemble')
        if self._dl_loaded:
            loaded.append('dl_bilstm')
        return loaded

    # ── Model Loading ─────────────────────────────────────────────────────
    def load_ml(self):
        """Load ML ensemble + TF-IDF vectorizers."""
        if self._ml_loaded:
            return
        logger.info('[Predictor] Loading ML ensemble...')
        try:
            from src.preprocess import TextCleaner, TFIDFExtractor

            meta = self._read_ml_meta()
            tfidf_meta = meta.get('tfidf', {})
            self._tfidf = TFIDFExtractor.load(
                self.files.TFIDF_WORD,
                self.files.TFIDF_CHAR,
                tfidf_meta.get('word_weight'),
                tfidf_meta.get('char_weight'),
            )
            with open(self.files.ML_ENSEMBLE, 'rb') as f:
                self._ml_model = pickle.load(f)
            with open(self.files.LABEL_ENCODER, 'rb') as f:
                self._ml_le = pickle.load(f)
            # Clean exactly as at training time (stopword list recorded in ml_meta.json).
            if meta.get('cleaner') == 'legacy_v0':
                from src.legacy_v0 import V0_STOPWORDS

                stopwords = V0_STOPWORDS
            else:
                stopwords = meta.get('stopwords')
            self._ml_cleaner = TextCleaner(remove_stopwords=True, stopwords=stopwords)
            self.ml_version = meta.get('version', 'unknown (no ml_meta.json)')
            self._ml_loaded = True
            logger.info(f'[Predictor] ML models loaded ✓ (version {self.ml_version})')
        except FileNotFoundError as e:
            logger.error(f'[Predictor] ML model file missing: {e}')
            raise RuntimeError(f'ML models not found. Run training/train_ml.py first. ({e})')

    def _read_ml_meta(self) -> Dict:
        import json

        path = os.path.join(os.path.dirname(self.files.ML_ENSEMBLE), 'ml_meta.json')
        if not os.path.exists(path):
            logger.warning('[Predictor] ml_meta.json not found; using config defaults')
            return {}
        with open(path) as f:
            return json.load(f)

    def load_dl(self):
        """Load BiLSTM model + tokenizer."""
        if self._dl_loaded:
            return
        logger.info('[Predictor] Loading DL model...')
        try:
            from src.dl_model import load_dl_model

            self._dl_model = load_dl_model(self.files.DL_MODEL)
            with open(self.files.DL_TOKENIZER, 'rb') as f:
                self._dl_tokenizer = pickle.load(f)
            with open(self.files.DL_LABEL_ENCODER, 'rb') as f:
                self._dl_le = pickle.load(f)
            with open(self.files.DL_TEXT_CLEANER, 'rb') as f:
                self._dl_cleaner = pickle.load(f)
            self._dl_loaded = True
            # The trained model, not config.DLConfig, is the source of truth (audit MC-09).
            logger.info(
                f'[Predictor] DL model loaded ✓ (seq_len={self._dl_model.input_shape[1]}, '
                f'tokenizer num_words={self._dl_tokenizer.num_words})'
            )
        except FileNotFoundError as e:
            logger.error(f'[Predictor] DL model file missing: {e}')
            raise RuntimeError(f'DL model not found. Run training/train_dl.py first. ({e})')

    def load_all(self):
        """
        Load the configured transformer; if it loads, the old ML/DL models are
        loaded only when a request asks for them (saves ~1 GB of RAM).
        Otherwise load the old models as the fallback.
        """
        from src import config

        if config.ONNX_MODEL:
            try:
                self.load_onnx()
                return ['transformer']
            except RuntimeError as e:
                logger.warning(f'[Predictor] {e} Falling back to the ML + DL models.')

        loaded = []
        try:
            self.load_ml()
            loaded.append('ml')
        except RuntimeError as e:
            logger.warning(f'[Predictor] Could not load ML: {e}')

        try:
            self.load_dl()
            loaded.append('dl')
        except RuntimeError as e:
            logger.warning(f'[Predictor] Could not load DL: {e}')

        if not loaded:
            raise RuntimeError('No models available. Please train models first.')

        return loaded

    # ── Individual Model Inference ─────────────────────────────────────────
    # Each model always cleans raw text with ITS OWN training-time cleaner
    # (audit MC-01: the ensemble used to feed the BiLSTM ML-cleaned text).
    def predict_ml(self, texts: List[str]) -> np.ndarray:
        """Run ML ensemble inference on raw texts. Returns (N, 3) probabilities."""
        self.load_ml()
        cleaned = self._ml_cleaner.batch_clean(texts)
        features = self._tfidf.transform(cleaned)
        proba = self._ml_model.predict_proba(features)
        return self._align_proba(proba, self._ml_le.classes_)

    def predict_dl(self, texts: List[str]) -> np.ndarray:
        """Run BiLSTM inference on raw texts. Returns (N, 3) probabilities."""
        from tensorflow.keras.preprocessing.sequence import pad_sequences

        from src.config import DLConfig

        self.load_dl()
        cleaned = self._dl_cleaner.batch_clean(texts)
        sequences = self._dl_tokenizer.texts_to_sequences(cleaned)
        # Read sequence length from the model's actual input shape.
        # Using DLConfig.MAX_SEQ_LEN would break after retraining with
        # a different sequence length since config and model would diverge.
        try:
            model_seq_len = self._dl_model.input_shape[1]
        except Exception:
            model_seq_len = DLConfig.MAX_SEQ_LEN

        padded = pad_sequences(
            sequences,
            maxlen=model_seq_len,
            padding='post',
            truncating='post',
        )
        proba = self._dl_model.predict(padded, batch_size=256, verbose=0)
        return self._align_proba(proba, self._dl_le.classes_)

    def _align_proba(self, proba: np.ndarray, model_classes) -> np.ndarray:
        """Reorder probability columns to match ['negative', 'neutral', 'positive']."""
        target_order = self.LABELS  # ['negative', 'neutral', 'positive']
        class_list = list(model_classes)
        idx = [class_list.index(c) for c in target_order if c in class_list]
        if len(idx) == proba.shape[1]:
            return proba[:, idx]
        return proba

    # ── Combined Prediction ────────────────────────────────────────────────
    def predict(
        self,
        texts: List[str],
        mode: Optional[str] = None,
    ) -> Tuple[np.ndarray, str]:
        """
        Predict sentiment probabilities for a list of texts.

        Args:
            texts : Raw comment texts (NOT pre-cleaned)
            mode  : one of MODES (None = use config default). 'auto' uses the
                    transformer if it is loaded, else the ensemble below.

        Returns:
            proba     : (N, 3) array of [neg, neutral, pos] probabilities
            model_used: string indicating which model(s) were used
        """
        if mode is None:
            mode = self.cfg.PRIMARY_MODEL

        if mode == 'transformer' or (mode == 'auto' and self._onnx_loaded):
            return self.predict_onnx(texts), f'transformer:{self._onnx.name}'

        if mode == 'ml':
            return self.predict_ml(texts), 'ml_ensemble'

        if mode == 'dl':
            return self.predict_dl(texts), 'dl_bilstm'

        # Ensemble: try both, blend, fall back gracefully
        ml_ok = self._ml_loaded or self._try_load_ml()
        dl_ok = self._dl_loaded or self._try_load_dl()

        if ml_ok and dl_ok:
            from concurrent.futures import ThreadPoolExecutor

            # ML and DL run in parallel threads; each cleans with its own
            # cleaner. (Speed-up of the threads not re-measured; PF-01, Stage 5.)
            with ThreadPoolExecutor(max_workers=2) as executor:
                future_ml = executor.submit(self.predict_ml, texts)
                future_dl = executor.submit(self.predict_dl, texts)
                ml_proba = future_ml.result()
                dl_proba = future_dl.result()

            combined = self.cfg.ML_WEIGHT * ml_proba + self.cfg.DL_WEIGHT * dl_proba
            return combined, 'ml+dl_ensemble'
        elif dl_ok:
            return self.predict_dl(texts), 'dl_bilstm'
        elif ml_ok:
            return self.predict_ml(texts), 'ml_ensemble'
        else:
            raise RuntimeError('No models loaded. Train models first.')

    def _try_load_ml(self) -> bool:
        try:
            self.load_ml()
            return True
        except Exception:
            return False

    def _try_load_dl(self) -> bool:
        try:
            self.load_dl()
            return True
        except Exception:
            return False

    # ── Video-Level Analysis ──────────────────────────────────────────────
    def analyze_video(
        self,
        comments: List[Dict],
        metadata: Dict,
        mode: Optional[str] = None,
        on_progress=None,
        should_stop=None,
        page_size: int = 100,
    ) -> VideoSentimentResult:
        """
        Analyse an already-fetched list of {'text': ..., ...} comment dicts.
        Uses the same code path as the pipelined analysis (audit BE-07), in
        pages of `page_size` like the API, so progress is reported the same way.
        """
        import queue as Q

        comments = list(comments)
        page_queue = Q.Queue()
        for i in range(0, len(comments), page_size):
            page_queue.put(comments[i : i + page_size])
        page_queue.put(None)
        return self.analyze_video_pipelined(
            page_queue, metadata, mode, on_progress=on_progress, should_stop=should_stop
        )

    def analyze_video_pipelined(
        self,
        page_queue,  # FetchJob.pages from fetch_comments_pipelined()
        metadata: Dict,
        mode: Optional[str] = None,
        on_stop=None,  # called if we stop reading before the end (e.g. FetchJob.stop)
        on_progress=None,  # on_progress(event, counts) with event 'fetched' or 'classified'
        should_stop=None,  # returns True to cancel (raises AnalysisCancelled)
    ) -> VideoSentimentResult:
        """
        Pipelined analysis: process each page of comments as it arrives
        from the background fetch thread, instead of waiting for ALL
        comments to be fetched first.

        Comments without usable text (empty, spam, Devanagari-only,
        other scripts, emoji/number-only) are counted in `skipped` and
        are NOT classified.

        on_progress receives {'fetched', 'classified', 'skipped'} counts after
        each page is received ('fetched') and after it is classified ('classified').
        """
        import queue as Q

        from src.preprocess import SKIP_REASONS, skip_reason

        t0 = time.time()

        kept_comments: List[Dict] = []
        all_proba: List[np.ndarray] = []
        model_used: str = 'unknown'
        pages_processed: int = 0
        fetched_count: int = 0
        skipped: Dict[str, int] = {r: 0 for r in SKIP_REASONS}

        logger.info('[Predictor-Pipeline] Starting pipelined analysis...')

        def progress(event):
            if on_progress is not None:
                on_progress(
                    event,
                    {
                        'fetched': fetched_count,
                        'classified': len(kept_comments),
                        'skipped': sum(skipped.values()),
                    },
                )

        def cancelled():
            return should_stop is not None and should_stop()

        finished, consumer_timed_out = False, False
        try:
            while True:
                # Wait for the next page (120 s at most), checking for a cancel.
                item, waited = Q.Empty, 0.0
                while item is Q.Empty and waited < 120:
                    if cancelled():
                        raise AnalysisCancelled()
                    try:
                        item = page_queue.get(timeout=0.5)
                    except Q.Empty:
                        waited += 0.5
                if item is Q.Empty:
                    logger.error('[Predictor-Pipeline] Timed out waiting for next page')
                    consumer_timed_out = True
                    break

                # None sentinel = fetch thread is done
                if item is None:
                    finished = True
                    break

                # Error from fetch thread
                if isinstance(item, Exception):
                    raise item

                page_batch = []
                for c in item:
                    fetched_count += 1
                    reason = skip_reason(c.get('text', ''), self._base_cleaner)
                    if reason:
                        skipped[reason] += 1
                    else:
                        page_batch.append(c)
                progress('fetched')
                if not page_batch:
                    continue
                if cancelled():
                    raise AnalysisCancelled()

                batch_proba, model_used = self.predict([c['text'] for c in page_batch], mode=mode)
                kept_comments.extend(page_batch)
                all_proba.append(batch_proba)
                pages_processed += 1
                progress('classified')
        finally:
            # Stopping early (error or timeout): tell the producer, so its
            # thread exits instead of blocking on a full queue (audit BE-04).
            if not finished and on_stop is not None:
                on_stop()

        logger.info(
            f'[Predictor-Pipeline] Fetched {fetched_count}, '
            f'classified {len(kept_comments)}, skipped {skipped}'
        )

        if not kept_comments:
            raise NoValidCommentsError(
                f'No classifiable comments: {fetched_count} fetched, all skipped ({skipped}).'
            )

        result = self._aggregate(
            kept_comments, np.vstack(all_proba), model_used, metadata, fetched_count, skipped, t0
        )
        result.consumer_timed_out = consumer_timed_out
        return result

    def _aggregate(
        self,
        comments: List[Dict],
        proba: np.ndarray,
        model_used: str,
        metadata: Dict,
        fetched_count: int,
        skipped: Dict[str, int],
        t0: float,
    ) -> VideoSentimentResult:
        pred_labels = [self.LABELS[i] for i in proba.argmax(axis=1)]
        confidences = proba.max(axis=1)

        from src.lang_markers import guess_language

        comment_preds = [
            CommentPrediction(
                text=c['text'],
                sentiment=pred_labels[i],
                confidence=round(float(confidences[i]), 4),
                scores={lab: round(float(proba[i, j]), 4) for j, lab in enumerate(self.LABELS)},
                likes=int(c.get('likes') or 0),
                published=c.get('published') or '',
                language=guess_language(c['text']),
            )
            for i, c in enumerate(comments)
        ]

        summary = summarize_predictions(pred_labels, proba, self.LABELS)

        def top_comments(sentiment: str, n: int = 5) -> List[str]:
            # Sort first, then filter lazily: the display filter only runs on
            # as many top-ranked candidates as needed (audit PF-02).
            candidates = sorted(
                ((cp.text, cp.scores[sentiment]) for cp in comment_preds if cp.sentiment == sentiment),
                key=lambda x: -x[1],
            )
            seen, unique = set(), []
            for text, _ in candidates:
                # Normalize key: lowercase, remove digits/punctuation/whitespace
                # so "31.12.2025 Perfect 🎉" and "Perfect ✨" both → "perfect"
                key = re.sub(r'[^a-z]', '', text.lower())
                if not key or key in seen or not _is_displayable_comment(text):
                    continue
                seen.add(key)
                unique.append(text)
                if len(unique) == n:
                    break
            return unique

        elapsed = time.time() - t0
        logger.info(
            f'[Predictor] Done in {elapsed:.2f}s | '
            f'Overall: {summary["overall_sentiment"]} ({summary["verdict_strength"]}, '
            f'margin {summary["margin_pp"]} pp) | Model: {model_used}'
        )

        return VideoSentimentResult(
            video_id=metadata.get('video_id', ''),
            video_title=metadata.get('title', 'Unknown'),
            channel=metadata.get('channel', 'Unknown'),
            thumbnail=metadata.get('thumbnail', ''),
            total_comments_video=metadata.get('comment_count', 0),
            fetched_count=fetched_count,
            analyzed_count=len(comments),
            skipped=skipped,
            top_positive=top_comments('positive'),
            top_negative=top_comments('negative'),
            processing_time_s=elapsed,
            model_used=model_used,
            comment_predictions=comment_preds,
            **summary,
        )


# ── Singleton for FastAPI ──────────────────────────────────────────────────
_predictor_instance: Optional[SentimentPredictor] = None


def get_predictor() -> SentimentPredictor:
    """FastAPI dependency injection — returns singleton predictor."""
    global _predictor_instance
    if _predictor_instance is None:
        _predictor_instance = SentimentPredictor()
        _predictor_instance.load_all()
    return _predictor_instance
