"""
=============================================================================
predictor.py — Unified inference engine for ML + DL sentiment prediction
=============================================================================

PREDICTION FLOW:
  0. Comments without usable text are skipped and counted (preprocess.skip_reason)
  1. Raw comment texts  →  each model's own TextCleaner  →  Cleaned texts
  2a. ML-cleaned texts  →  TF-IDF  →  ML Ensemble  →  probabilities
  2b. DL-cleaned texts  →  Tokenize/Pad  →  BiLSTM  →  probabilities
  3. Weighted blend of ML + DL probabilities  →  Final predictions
  4. Aggregate per-comment predictions  →  Video-level summary

CACHING:
  Models are loaded once and kept in memory for fast repeated inference.
"""

import os
import sys
import re
import pickle
import logging
import time
import numpy as np
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass, field

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

logger = logging.getLogger(__name__)


class NoValidCommentsError(ValueError):
    """Every fetched comment was skipped (empty, spam, unsupported script)."""

# Cache for _is_displayable_comment results.
# langdetect takes ~2-5ms per call — for 20k comments this adds up to
# 40-100s without caching. The cache maps text → bool so each unique
# comment is only language-detected once per server lifetime.
_displayable_cache: Dict[str, bool] = {}


def _is_displayable_comment(text: str) -> bool:
    """
    Returns True only if the comment is suitable for display in
    top_positive / top_negative sections.

    Only English, Romanized Nepali, and Romanized Hindi are allowed.

    Rule 1 — No non-ASCII alphabetic characters.
      If even one letter has ord > 127, reject immediately.
      Catches: Arabic, Chinese, Japanese, Korean, Cyrillic, Thai,
               Devanagari, and accented Latin (Portuguese ã, French é,
               Spanish ñ, German ü, etc.)
      Emojis are not isalpha() so they are unaffected by this rule.

    Rule 2 — Must have at least 3 ASCII letters.
      Filters out emoji-only comments like "🔥🔥🔥" or "👍👍".

    Rule 3 — Language must be English, Nepali, or Hindi (langdetect).
      Catches accent-free European sentences that pass Rule 1, e.g.
      "Esto es muy bueno" (Spanish), "C'est incroyable" (French).
      Romanized Nepali/Hindi is typically detected as 'en' or 'hi' — fine.
      If the text is too short to detect reliably, this rule is skipped
      and Rules 1–2 decide.

    Note: this filter only affects which comments are DISPLAYED.
    All comments still count toward the sentiment distribution.
    """
    # Rule 1 — reject if any alphabetic character is non-ASCII
    if text in _displayable_cache:
        return _displayable_cache[text]

    if any(c.isalpha() and ord(c) > 127 for c in text):
        _displayable_cache[text] = False
        return False

    # Rule 2 — must have at least 3 real ASCII letters (not just emojis)
    ascii_alpha = [c for c in text if c.isalpha()]
    if len(ascii_alpha) < 3:
        _displayable_cache[text] = False
        return False

    # Rule 4 — must have at least 4 alphabetic words
    # Count only words that contain actual letters, ignoring timestamps,
    # numbers, and punctuation tokens like "31.12.2025", "12:37", ">>>"
    alpha_words = [w for w in text.strip().split() if re.search(r'[a-zA-Z]', w)]
    if len(alpha_words) < 4:
        _displayable_cache[text] = False
        return False

    # Rule 5 — emojis must not exceed 30% of total characters
    # Emoji chars have ord > 127 and are not isalpha()
    emoji_chars = [c for c in text if ord(c) > 127 and not c.isalpha()]
    if len(text) > 0 and len(emoji_chars) / len(text) > 0.30:
        _displayable_cache[text] = False
        return False

    # Rule 3 — language detection via langdetect
    try:
        from langdetect import detect, LangDetectException
        try:
            lang = detect(text)
            if lang not in ('en', 'ne', 'hi'):
                _displayable_cache[text] = False
                return False
        except LangDetectException:
            pass  # too short to detect reliably — Rules 1 & 2 are enough
    except ImportError:
        logger.warning(
            '[Predictor] langdetect not installed — accent-free European '
            'comments may still appear in samples. Fix: pip install langdetect'
        )

    _displayable_cache[text] = True
    return True


@dataclass
class CommentPrediction:
    text      : str
    sentiment : str   # 'positive', 'negative', 'neutral'
    confidence: float
    scores    : Dict[str, float]  # {'positive': 0.7, 'negative': 0.1, 'neutral': 0.2}


@dataclass
class VideoSentimentResult:
    video_id             : str
    video_title          : str
    channel              : str
    thumbnail            : str
    total_comments_video : int
    fetched_count        : int               # comments received from the API
    analyzed_count       : int               # comments actually classified
    skipped              : Dict[str, int]    # reason -> count (see preprocess.SKIP_REASONS)
    overall_sentiment    : str               # plurality label
    verdict_strength     : str               # 'clear' | 'lean' | 'split'
    net_score            : float             # (positive - negative) / analysed, in [-1, 1]
    agreement            : float             # share of comments in the plurality label, [0, 1]
    margin_pp            : float             # plurality share minus runner-up share, percentage points
    mean_model_confidence: float             # mean of per-comment max probability, [0, 1]
    distribution         : Dict[str, float]  # percentages
    avg_scores           : Dict[str, float]  # average probabilities
    top_positive         : List[str]
    top_negative         : List[str]
    processing_time_s    : float
    model_used           : str
    comment_predictions  : List[CommentPrediction] = field(default_factory=list)


# Verdict-strength thresholds, in percentage points between the top two labels.
# These are presentation thresholds, not accuracy claims: a 'clear' verdict
# still inherits the model's own error rate (see docs/AUDIT.md EV-01).
CLEAR_MARGIN_PP = 10.0
LEAN_MARGIN_PP  = 5.0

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
        'overall_sentiment'    : top,
        'verdict_strength'     : strength,
        'margin_pp'            : margin_pp,
        'agreement'            : round(shares[top], 3),
        'net_score'            : round(shares.get('positive', 0) - shares.get('negative', 0), 3),
        'mean_model_confidence': round(float(proba.max(axis=1).mean()), 3),
        'distribution'         : {lab: round(shares[lab] * 100, 1) for lab in label_order},
        'avg_scores'           : {lab: float(proba[:, j].mean()) for j, lab in enumerate(label_order)},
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
            self.cfg   = InferenceConfig
            self.files = ModelFiles
        else:
            self.cfg   = config['inference']
            self.files = config['files']

        from src.preprocess import TextCleaner

        self._ml_model       = None
        self._tfidf          = None
        self._ml_le          = None
        self._dl_model       = None
        self._dl_tokenizer   = None
        self._dl_cleaner     = None
        self._dl_le          = None
        self._ml_cleaner     = None
        # Model-independent cleaner (no stopword removal) used only to decide
        # whether a comment has any usable text (preprocess.skip_reason).
        self._base_cleaner   = TextCleaner()

        self._ml_loaded = False
        self._dl_loaded = False

    # ── Model Loading ─────────────────────────────────────────────────────
    def load_ml(self):
        """Load ML ensemble + TF-IDF vectorizers."""
        if self._ml_loaded:
            return
        logger.info('[Predictor] Loading ML ensemble...')
        try:
            from src.preprocess import TFIDFExtractor, TextCleaner
            self._tfidf    = TFIDFExtractor.load(self.files.TFIDF_WORD, self.files.TFIDF_CHAR)
            with open(self.files.ML_ENSEMBLE, 'rb') as f:
                self._ml_model = pickle.load(f)
            with open(self.files.LABEL_ENCODER, 'rb') as f:
                self._ml_le = pickle.load(f)
            self._ml_cleaner = TextCleaner(remove_stopwords=True)
            self._ml_loaded  = True
            logger.info('[Predictor] ML models loaded ✓')
        except FileNotFoundError as e:
            logger.error(f'[Predictor] ML model file missing: {e}')
            raise RuntimeError(
                f'ML models not found. Run training/train_ml.py first. ({e})'
            )

    def load_dl(self):
        """Load BiLSTM model + tokenizer."""
        if self._dl_loaded:
            return
        logger.info('[Predictor] Loading DL model...')
        try:
            from src.dl_model import load_dl_model, AttentionLayer
            self._dl_model = load_dl_model(self.files.DL_MODEL)
            with open(self.files.DL_TOKENIZER, 'rb') as f:
                self._dl_tokenizer = pickle.load(f)
            with open(self.files.DL_LABEL_ENCODER, 'rb') as f:
                self._dl_le = pickle.load(f)
            with open(self.files.DL_TEXT_CLEANER, 'rb') as f:
                self._dl_cleaner = pickle.load(f)
            self._dl_loaded  = True
            logger.info('[Predictor] DL model loaded ✓')
        except FileNotFoundError as e:
            logger.error(f'[Predictor] DL model file missing: {e}')
            raise RuntimeError(
                f'DL model not found. Run training/train_dl.py first. ({e})'
            )

    def load_all(self):
        """Load all available models."""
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
        cleaned  = self._ml_cleaner.batch_clean(texts)
        features = self._tfidf.transform(cleaned)
        proba    = self._ml_model.predict_proba(features)
        return self._align_proba(proba, self._ml_le.classes_)

    def predict_dl(self, texts: List[str]) -> np.ndarray:
        """Run BiLSTM inference on raw texts. Returns (N, 3) probabilities."""
        from tensorflow.keras.preprocessing.sequence import pad_sequences
        from src.config import DLConfig

        self.load_dl()
        cleaned   = self._dl_cleaner.batch_clean(texts)
        sequences = self._dl_tokenizer.texts_to_sequences(cleaned)
        # Read sequence length from the model's actual input shape.
        # Using DLConfig.MAX_SEQ_LEN would break after retraining with
        # a different sequence length since config and model would diverge.
        try:
            model_seq_len = self._dl_model.input_shape[1]
        except Exception:
            model_seq_len = DLConfig.MAX_SEQ_LEN

        padded    = pad_sequences(
            sequences,
            maxlen     = model_seq_len,
            padding    = 'post',
            truncating = 'post',
        )
        proba = self._dl_model.predict(padded, batch_size=256, verbose=0)
        return self._align_proba(proba, self._dl_le.classes_)

    def _align_proba(self, proba: np.ndarray, model_classes) -> np.ndarray:
        """Reorder probability columns to match ['negative', 'neutral', 'positive']."""
        target_order = self.LABELS  # ['negative', 'neutral', 'positive']
        class_list   = list(model_classes)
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
            mode  : 'ml', 'dl', or 'ensemble' (None = use config default)

        Returns:
            proba     : (N, 3) array of [neg, neutral, pos] probabilities
            model_used: string indicating which model(s) were used
        """
        if mode is None:
            mode = self.cfg.PRIMARY_MODEL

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
                ml_proba  = future_ml.result()
                dl_proba  = future_dl.result()

            combined = (
                self.cfg.ML_WEIGHT * ml_proba +
                self.cfg.DL_WEIGHT * dl_proba
            )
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
    ) -> VideoSentimentResult:
        """
        Analyse an already-fetched list of {'text': ..., ...} comment dicts.
        Uses the same code path as the pipelined analysis (audit BE-07).
        """
        import queue as Q
        page_queue = Q.Queue()
        page_queue.put(list(comments))
        page_queue.put(None)
        return self.analyze_video_pipelined(page_queue, metadata, mode)

    def analyze_video_pipelined(
        self,
        page_queue,           # queue.Queue from fetch_comments_pipelined()
        metadata : Dict,
        mode     : Optional[str] = None,
    ) -> VideoSentimentResult:
        """
        Pipelined analysis: process each page of comments as it arrives
        from the background fetch thread, instead of waiting for ALL
        comments to be fetched first.

        Comments without usable text (empty, spam, Devanagari-only,
        other scripts, emoji/number-only) are counted in `skipped` and
        are NOT classified.
        """
        import queue as Q
        from src.preprocess import skip_reason, SKIP_REASONS

        t0 = time.time()

        kept_comments   : List[Dict]       = []
        all_proba       : List[np.ndarray] = []
        model_used      : str              = 'unknown'
        pages_processed : int              = 0
        fetched_count   : int              = 0
        skipped         : Dict[str, int]   = {r: 0 for r in SKIP_REASONS}

        logger.info('[Predictor-Pipeline] Starting pipelined analysis...')

        while True:
            try:
                # Block until next page arrives (timeout prevents hanging forever)
                item = page_queue.get(timeout=120)
            except Q.Empty:
                logger.error('[Predictor-Pipeline] Timed out waiting for next page')
                break

            # None sentinel = fetch thread is done
            if item is None:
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
            if not page_batch:
                continue

            batch_proba, model_used = self.predict([c['text'] for c in page_batch], mode=mode)
            kept_comments.extend(page_batch)
            all_proba.append(batch_proba)
            pages_processed += 1

        logger.info(f'[Predictor-Pipeline] Fetched {fetched_count}, '
                    f'classified {len(kept_comments)}, skipped {skipped}')

        if not kept_comments:
            raise NoValidCommentsError(
                f'No classifiable comments: {fetched_count} fetched, all skipped ({skipped}).')

        return self._aggregate(kept_comments, np.vstack(all_proba), model_used,
                               metadata, fetched_count, skipped, t0)

    def _aggregate(
        self,
        comments     : List[Dict],
        proba        : np.ndarray,
        model_used   : str,
        metadata     : Dict,
        fetched_count: int,
        skipped      : Dict[str, int],
        t0           : float,
    ) -> VideoSentimentResult:
        pred_labels = [self.LABELS[i] for i in proba.argmax(axis=1)]
        confidences = proba.max(axis=1)

        comment_preds = [
            CommentPrediction(
                text       = c['text'],
                sentiment  = pred_labels[i],
                confidence = float(confidences[i]),
                scores     = {lab: float(proba[i, j]) for j, lab in enumerate(self.LABELS)},
            )
            for i, c in enumerate(comments)
        ]

        summary = summarize_predictions(pred_labels, proba, self.LABELS)

        def top_comments(sentiment: str, n: int = 5) -> List[str]:
            candidates = [
                (cp.text, cp.scores[sentiment])
                for cp in comment_preds
                if cp.sentiment == sentiment
                and _is_displayable_comment(cp.text)
            ]
            candidates.sort(key=lambda x: -x[1])
            seen, unique = set(), []
            for text, score in candidates:
                # Normalize key: lowercase, remove digits/punctuation/whitespace
                # so "31.12.2025 Perfect 🎉" and "Perfect ✨" both → "perfect"
                key = re.sub(r'[^a-z]', '', text.lower())
                if key and key not in seen:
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
            video_id             = metadata.get('video_id', ''),
            video_title          = metadata.get('title', 'Unknown'),
            channel              = metadata.get('channel', 'Unknown'),
            thumbnail            = metadata.get('thumbnail', ''),
            total_comments_video = metadata.get('comment_count', 0),
            fetched_count        = fetched_count,
            analyzed_count       = len(comments),
            skipped              = skipped,
            top_positive         = top_comments('positive'),
            top_negative         = top_comments('negative'),
            processing_time_s    = elapsed,
            model_used           = model_used,
            comment_predictions  = comment_preds,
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
