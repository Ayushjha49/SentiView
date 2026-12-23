"""
legacy_predictor.py — the old TF-IDF ML ensemble + BiLSTM, for evaluation only.

The app no longer serves these models (it is transformer-only: predictor.py).
This module keeps the old inference code, unchanged, so the baseline can still
be measured and reproduced:
  eval/evaluate.py       gold scores of the v0/v1 ML, BiLSTM and ensemble configs
                         (README baseline row: v1 ensemble, gold-test 0.585)
  eval/bench_v1.py       speed and RAM of the v1 ensemble
  scripts/gold/build_sample.py, build_topup.py   v1 ML predictions used only to
                         oversample likely negatives when the gold set was built

The model files (backend/saved_ml_models/, backend/saved_dl_models/) are not in
the repo; training/train_ml.py and training/train_dl.py recreate them.

PREDICTION FLOW:
  1. Raw comment texts  →  each model's own TextCleaner  →  cleaned texts
  2a. ML-cleaned texts  →  TF-IDF  →  ML ensemble  →  probabilities
  2b. DL-cleaned texts  →  tokenize/pad  →  BiLSTM  →  probabilities
  3. Ensemble: 0.3 ML + 0.7 DL (InferenceConfig.ML_WEIGHT / DL_WEIGHT)
"""

import json
import logging
import os
import pickle
import sys
from typing import Dict, List, Tuple

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

logger = logging.getLogger(__name__)

LEGACY_MODES = ('ensemble', 'ml', 'dl')


class LegacyPredictor:
    """Loads and runs the old ML ensemble and/or BiLSTM. Not used by the server."""

    LABELS = ['negative', 'neutral', 'positive']

    def __init__(self, config=None):
        if config is None:
            from src.config import InferenceConfig, ModelFiles

            self.cfg = InferenceConfig
            self.files = ModelFiles
        else:
            self.cfg = config['inference']
            self.files = config['files']

        self._ml_model = None
        self._tfidf = None
        self._ml_le = None
        self._dl_model = None
        self._dl_tokenizer = None
        self._dl_cleaner = None
        self._dl_le = None
        self._ml_cleaner = None
        self._ml_loaded = False
        self._dl_loaded = False

    # ── Model loading ─────────────────────────────────────────────────────
    def load_ml(self):
        """Load ML ensemble + TF-IDF vectorizers."""
        if self._ml_loaded:
            return
        logger.info('[Legacy] Loading ML ensemble...')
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
            logger.info(f'[Legacy] ML models loaded (version {self.ml_version})')
        except FileNotFoundError as e:
            logger.error(f'[Legacy] ML model file missing: {e}')
            raise RuntimeError(f'ML models not found. Run training/train_ml.py first. ({e})')

    def _read_ml_meta(self) -> Dict:
        path = os.path.join(os.path.dirname(self.files.ML_ENSEMBLE), 'ml_meta.json')
        if not os.path.exists(path):
            logger.warning('[Legacy] ml_meta.json not found; using config defaults')
            return {}
        with open(path) as f:
            return json.load(f)

    def load_dl(self):
        """Load BiLSTM model + tokenizer."""
        if self._dl_loaded:
            return
        logger.info('[Legacy] Loading DL model...')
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
                f'[Legacy] DL model loaded (seq_len={self._dl_model.input_shape[1]}, '
                f'tokenizer num_words={self._dl_tokenizer.num_words})'
            )
        except FileNotFoundError as e:
            logger.error(f'[Legacy] DL model file missing: {e}')
            raise RuntimeError(f'DL model not found. Run training/train_dl.py first. ({e})')

    # ── Individual model inference ────────────────────────────────────────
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
        # Sequence length from the model's input shape, not DLConfig (they can diverge).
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
        class_list = list(model_classes)
        idx = [class_list.index(c) for c in self.LABELS if c in class_list]
        if len(idx) == proba.shape[1]:
            return proba[:, idx]
        return proba

    # ── Combined prediction ───────────────────────────────────────────────
    def predict(self, texts: List[str], mode: str = 'ensemble') -> Tuple[np.ndarray, str]:
        """
        (N, 3) probabilities in LABELS order, and the name of what ran.
        mode: 'ml', 'dl' or 'ensemble' (0.3 ML + 0.7 DL; both models must load).
        """
        if mode not in LEGACY_MODES:
            raise ValueError(f"mode must be one of {', '.join(LEGACY_MODES)}")
        if mode == 'ml':
            return self.predict_ml(texts), 'ml_ensemble'
        if mode == 'dl':
            return self.predict_dl(texts), 'dl_bilstm'

        self.load_ml()
        self.load_dl()
        from concurrent.futures import ThreadPoolExecutor

        # ML and DL run in parallel threads; each cleans with its own cleaner.
        with ThreadPoolExecutor(max_workers=2) as executor:
            future_ml = executor.submit(self.predict_ml, texts)
            future_dl = executor.submit(self.predict_dl, texts)
            ml_proba = future_ml.result()
            dl_proba = future_dl.result()

        combined = self.cfg.ML_WEIGHT * ml_proba + self.cfg.DL_WEIGHT * dl_proba
        return combined, 'ml+dl_ensemble'
