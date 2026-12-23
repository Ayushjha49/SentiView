"""
=============================================================================
predictor.py — transformer-only inference engine (ONNX, src/onnx_model.py)
=============================================================================

MODELS (request field "model"):
  'auto' / 'muril'  the main model: the first folder in ONNX_MODEL that loads
                    (default muril_v4, then muril_v2, then minilm as the last
                    resort), loaded at startup.
  'minilm'          the faster model (MINILM_MODEL, default models/stage4/minilm),
                    loaded on its first request, then kept in memory.
  A model that cannot run raises ModelUnavailableError (the API answers 503);
  another model is never run in its place. model_used always names the folder
  that really ran. 'muril' is refused when the main model is MiniLM (last
  resort); 'auto' then runs MiniLM and says so in model_used.

PREDICTION FLOW:
  0. Comments without usable text are skipped and counted (app_skip_reason)
  1. Raw texts → the model's own light normalisation → tokenizer → ONNX → probabilities
  2. Aggregate per-comment predictions → video-level summary

The old ML ensemble + BiLSTM are not served; legacy_predictor.py keeps them for
the baseline evaluation (eval/evaluate.py, eval/bench_v1.py, scripts/gold/).
"""

import logging
import os
import re
import sys
import threading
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


# Request modes (schemas.MODEL_CHOICES). 'auto' = 'muril' = the ONNX_MODEL model.
MODES = ('auto', 'muril', 'minilm')
# Values the API accepted before the app became transformer-only (now rejected).
RETIRED_MODES = ('transformer', 'ensemble', 'ml', 'dl')


class ModelUnavailableError(RuntimeError):
    """The requested model cannot run. The message is safe to show to users (no paths)."""


MINILM_UNAVAILABLE = 'The MiniLM model is not available on this server. Choose MuRIL instead.'
MURIL_UNAVAILABLE = 'The MuRIL model is not available on this server.'
NO_MODEL = 'No sentiment model could be loaded on this server.'


def model_label(folder: Optional[str]) -> Optional[str]:
    """Display name for a model folder: muril_v4 -> 'MuRIL v4', minilm -> 'MiniLM'."""
    if not folder:
        return None
    low = folder.lower()
    if 'minilm' in low:
        return 'MiniLM'
    m = re.fullmatch(r'muril(?:_v(\d+))?', low)
    if m:
        return f'MuRIL v{m.group(1) or 1}'
    return folder


def _is_minilm(folder: Optional[str]) -> bool:
    return 'minilm' in (folder or '').lower()


def app_skip_reason(text: str, cleaner) -> Optional[str]:
    """preprocess.skip_reason for the app, plus one exception: an emoji-only comment
    that the emoji lexicon labels (onnx_model.emoji_only_label, e.g. 🥳 or 👿) is
    classified, not skipped as 'no_usable_text'. The old text cleaner drops some of
    these emoji, so skip_reason alone would skip them before the lexicon sees them.
    skip_reason itself is unchanged: the gold, DAPT and training-pool scripts use it."""
    from src.onnx_model import emoji_only_label
    from src.preprocess import skip_reason

    reason = skip_reason(text, cleaner)
    if reason == 'no_usable_text' and emoji_only_label(text):
        return None
    return reason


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
    Holds up to two ONNX transformers: the main model (ONNX_MODEL, loaded at
    startup) and MiniLM (MINILM_MODEL, loaded on first request under a lock,
    so two jobs starting together load it once). Both stay in memory.
    onnxruntime sessions are safe to run from several threads.
    """

    LABELS = ['negative', 'neutral', 'positive']

    def __init__(self):
        from src.config import InferenceConfig
        from src.preprocess import TextCleaner

        self.cfg = InferenceConfig
        # Model-independent cleaner (no stopword removal) used only to decide
        # whether a comment has any usable text (preprocess.skip_reason).
        self._base_cleaner = TextCleaner()

        self._main = None  # OnnxSentimentModel for 'auto' / 'muril'
        self.main_error: Optional[str] = None  # why ONNX_MODEL choices failed (for the log/health)
        self._main_lock = threading.Lock()
        self._minilm = None  # OnnxSentimentModel for 'minilm' (unless the main model is MiniLM)
        self.minilm_error: Optional[str] = None  # set once a MiniLM load failed; not retried
        self._minilm_lock = threading.Lock()
        self.minilm_loads = 0  # times MiniLM was actually loaded (should stay <= 1)

    # ── Loading ───────────────────────────────────────────────────────────
    @staticmethod
    def _model_dir(name: str):
        from src import config
        from src.onnx_model import resolve_model_dir

        return resolve_model_dir(name, config.STAGE4_MODELS_DIR)

    def _open(self, name: str):
        from src import config
        from src.onnx_model import OnnxSentimentModel

        return OnnxSentimentModel(self._model_dir(name), threads=config.ONNX_THREADS)

    def load_main(self, setting: Optional[str] = None):
        """Load the first folder in ONNX_MODEL (or `setting`) that loads, e.g.
        'muril_v4,muril_v2,minilm'. Raises ModelUnavailableError if none does
        (tried again on the next call)."""
        if self._main is not None:
            return self._main
        from src import config

        with self._main_lock:
            if self._main is not None:
                return self._main
            value = config.ONNX_MODEL if setting is None else setting
            names = [n.strip() for n in (value or '').split(',') if n.strip()]
            if not names:
                self.main_error = 'ONNX_MODEL is empty.'
                raise ModelUnavailableError(NO_MODEL)
            errors = []
            for name in names:
                try:
                    model = self._open(name)
                except Exception as e:  # missing files, bad meta, onnxruntime not installed
                    errors.append(f'{name}: {type(e).__name__}: {e}')
                    logger.warning(f'[Predictor] Model {name!r} not loaded ({type(e).__name__}: {e})')
                    continue
                self._main = model
                self.main_error = '; '.join(errors) or None  # earlier choices that failed, if any
                logger.info(f'[Predictor] Main model {name!r} loaded ({model.file})')
                return model
            self.main_error = '; '.join(errors)
            logger.error(f'[Predictor] No model in ONNX_MODEL loaded ({self.main_error})')
            kinds = ', '.join(sorted({e.split(': ')[1] for e in errors}))
            raise ModelUnavailableError(f'{NO_MODEL[:-1]} ({kinds}).')

    def _main_is_minilm_folder(self) -> bool:
        from src import config

        main_dir = getattr(self._main, 'model_dir', None)
        if main_dir is None:
            return False
        minilm_dir = self._model_dir(config.MINILM_MODEL)
        return minilm_dir is not None and main_dir.resolve() == minilm_dir.resolve()

    def load_minilm(self):
        """MiniLM, loaded on first use and kept. Raises ModelUnavailableError if it
        cannot load; a failed load is remembered and not retried (restart to retry)."""
        if self._main_is_minilm_folder():
            return self._main  # the main model already is MiniLM: no second copy
        if self._minilm is not None:
            return self._minilm
        from src import config

        with self._minilm_lock:
            if self._minilm is not None:
                return self._minilm
            if self.minilm_error is not None:
                raise ModelUnavailableError(MINILM_UNAVAILABLE)
            try:
                model = self._open(config.MINILM_MODEL)
            except Exception as e:
                self.minilm_error = f'{config.MINILM_MODEL}: {type(e).__name__}: {e}'
                logger.error(f'[Predictor] MiniLM not loaded ({self.minilm_error})')
                raise ModelUnavailableError(MINILM_UNAVAILABLE) from None
            self.minilm_loads += 1
            self._minilm = model
            logger.info(f'[Predictor] MiniLM loaded on first request ({model.name}/{model.file})')
            return model

    def model_for(self, mode: Optional[str] = None):
        """The model a request mode runs on, loading it if needed.
        Raises ValueError for an unknown mode, ModelUnavailableError if it cannot run."""
        if mode is None:
            mode = self.cfg.PRIMARY_MODEL
        if mode not in MODES:
            raise ValueError(f"model must be one of {', '.join(MODES)}")
        if mode == 'minilm':
            return self.load_minilm()
        model = self.load_main()
        if mode == 'muril' and _is_minilm(model.name):
            raise ModelUnavailableError(MURIL_UNAVAILABLE)
        return model

    # ── Status (never loads a model) ──────────────────────────────────────
    @property
    def transformer_name(self) -> Optional[str]:
        """Folder of the main model, or None if it is not loaded."""
        return self._main.name if self._main is not None else None

    def loaded_models(self) -> List[str]:
        loaded = []
        if self._main is not None:
            loaded.append(f'transformer:{self._main.name}')
        if self._minilm is not None:
            loaded.append(f'transformer:{self._minilm.name}')
        return loaded

    def models_info(self) -> List[Dict]:
        """One entry per choice ('muril', 'minilm'): label, folder, loaded, available, note.
        MiniLM's availability is checked from its files on disk; it is not loaded here."""
        from src import config
        from src.onnx_model import find_serve_file

        main = self._main
        muril_ok = main is not None and not _is_minilm(main.name)
        if muril_ok:
            muril_note = None
        elif main is not None:
            muril_note = 'MuRIL did not load; the server is running MiniLM instead.'
        else:
            muril_note = 'No model loaded; see the server log.'
        muril = {
            'id': 'muril',
            'label': model_label(main.name) if muril_ok else 'MuRIL',
            'folder': main.name if muril_ok else None,
            'loaded': muril_ok,
            'available': muril_ok,
            'note': muril_note,
        }

        minilm_dir = self._model_dir(config.MINILM_MODEL)
        loaded = self._minilm is not None or self._main_is_minilm_folder()
        note = None
        if loaded:
            available = True
        elif self.minilm_error is not None:
            available, note = False, 'MiniLM failed to load; see the server log.'
        else:
            try:
                find_serve_file(minilm_dir)
                available = True
            except (FileNotFoundError, TypeError, ValueError):
                available, note = False, 'MiniLM model files are not on this server.'
        minilm = {
            'id': 'minilm',
            'label': 'MiniLM',
            'folder': minilm_dir.name if minilm_dir is not None else None,
            'loaded': loaded,
            'available': available,
            'note': note,
        }
        return [muril, minilm]

    def is_available(self, mode: Optional[str]) -> bool:
        """Whether a request mode can run, without loading MiniLM."""
        mode = mode or self.cfg.PRIMARY_MODEL
        info = {m['id']: m for m in self.models_info()}
        if mode == 'minilm':
            return info['minilm']['available']
        if mode == 'muril':
            return info['muril']['available']
        return self._main is not None  # 'auto': whatever main model loaded

    # ── Prediction ────────────────────────────────────────────────────────
    def predict(self, texts: List[str], mode: Optional[str] = None) -> Tuple[np.ndarray, str]:
        """
        (N, 3) probabilities in LABELS order for raw comment texts, and
        model_used = 'transformer:<folder that ran>'.
        """
        model = self.model_for(mode)
        return model.proba(texts), f'transformer:{model.name}'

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

        from src.preprocess import SKIP_REASONS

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
                    reason = app_skip_reason(c.get('text', ''), self._base_cleaner)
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
_predictor_lock = threading.Lock()


def get_predictor() -> SentimentPredictor:
    """FastAPI dependency: the shared predictor, with the main model loaded if it can be.
    Never raises because a model is missing: /api/health then reports 'degraded'
    and analysis requests get 503 (load_main is tried again on each request)."""
    global _predictor_instance
    if _predictor_instance is None:
        with _predictor_lock:
            if _predictor_instance is None:
                pred = SentimentPredictor()
                try:
                    pred.load_main()
                except ModelUnavailableError as e:
                    logger.error(f'[Predictor] {e} Analysis requests will get 503.')
                _predictor_instance = pred
    return _predictor_instance
