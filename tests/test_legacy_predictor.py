"""The old ML + BiLSTM ensemble (legacy_predictor.py), kept for the baseline evaluation only.
MC-01: each model gets text cleaned by its own training-time cleaner."""

import numpy as np
import pytest
from legacy_predictor import LegacyPredictor


class RecordingCleaner:
    def __init__(self, tag):
        self.tag, self.calls = tag, []

    def batch_clean(self, texts):
        self.calls.append(list(texts))
        return [f'{self.tag}:{t}' for t in texts]


class FakeLE:
    classes_ = np.array(['negative', 'neutral', 'positive'])


def _stub_legacy(ml_out=(0.2, 0.2, 0.6), dl_out=(0.1, 0.1, 0.8)):
    pred = LegacyPredictor()
    seen = {}

    class TFIDF:
        def transform(self, cleaned):
            seen['ml_input'] = list(cleaned)
            return cleaned

    class MLModel:
        def predict_proba(self, X):
            return np.tile(ml_out, (len(X), 1))

    class Tok:
        def texts_to_sequences(self, cleaned):
            seen['dl_input'] = list(cleaned)
            return [[1, 2]] * len(cleaned)

    class DLModel:
        input_shape = (None, 8)

        def predict(self, padded, batch_size=None, verbose=0):
            return np.tile(dl_out, (len(padded), 1))

    pred._ml_cleaner, pred._dl_cleaner = RecordingCleaner('ML'), RecordingCleaner('DL')
    pred._tfidf, pred._ml_model, pred._ml_le = TFIDF(), MLModel(), FakeLE()
    pred._dl_tokenizer, pred._dl_model, pred._dl_le = Tok(), DLModel(), FakeLE()
    pred._ml_loaded = pred._dl_loaded = True
    return pred, seen


def test_ensemble_gives_each_model_its_own_cleaned_text():
    pytest.importorskip('tensorflow')  # predict_dl pads with keras
    pred, seen = _stub_legacy()
    proba, used = pred.predict(['hello world', 'ramro xaina'], mode='ensemble')
    assert used == 'ml+dl_ensemble'
    assert seen['ml_input'] == ['ML:hello world', 'ML:ramro xaina']
    assert seen['dl_input'] == ['DL:hello world', 'DL:ramro xaina']
    assert pred._ml_cleaner.calls == [['hello world', 'ramro xaina']]
    assert pred._dl_cleaner.calls == [['hello world', 'ramro xaina']]
    np.testing.assert_allclose(proba[0], 0.3 * np.array([0.2, 0.2, 0.6]) + 0.7 * np.array([0.1, 0.1, 0.8]))


def test_ml_only_mode():
    pred, seen = _stub_legacy()
    proba, used = pred.predict(['hello'], mode='ml')
    assert used == 'ml_ensemble' and seen['ml_input'] == ['ML:hello'] and proba.shape == (1, 3)


def test_unknown_legacy_mode_rejected():
    pred, _ = _stub_legacy()
    with pytest.raises(ValueError):
        pred.predict(['hello'], mode='muril')
