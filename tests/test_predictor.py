"""Ensemble preprocessing (MC-01) and video-level aggregation (MC-04)."""

import queue

import numpy as np
import pytest

import predictor as P


class RecordingCleaner:
    def __init__(self, tag):
        self.tag, self.calls = tag, []

    def batch_clean(self, texts):
        self.calls.append(list(texts))
        return [f'{self.tag}:{t}' for t in texts]


class FakeLE:
    classes_ = np.array(['negative', 'neutral', 'positive'])


def _stub_predictor(monkeypatch, ml_out=None, dl_out=None):
    pred = P.SentimentPredictor()
    seen = {}

    class TFIDF:
        def transform(self, cleaned):
            seen['ml_input'] = list(cleaned)
            return cleaned

    class MLModel:
        def predict_proba(self, X):
            return np.tile(ml_out if ml_out is not None else [0.2, 0.2, 0.6], (len(X), 1))

    class Tok:
        def texts_to_sequences(self, cleaned):
            seen['dl_input'] = list(cleaned)
            return [[1, 2]] * len(cleaned)

    class DLModel:
        input_shape = (None, 8)

        def predict(self, padded, batch_size=None, verbose=0):
            return np.tile(dl_out if dl_out is not None else [0.1, 0.1, 0.8], (len(padded), 1))

    pred._ml_cleaner, pred._dl_cleaner = RecordingCleaner('ML'), RecordingCleaner('DL')
    pred._tfidf, pred._ml_model, pred._ml_le = TFIDF(), MLModel(), FakeLE()
    pred._dl_tokenizer, pred._dl_model, pred._dl_le = Tok(), DLModel(), FakeLE()
    pred._ml_loaded = pred._dl_loaded = True
    return pred, seen


def test_ensemble_gives_each_model_its_own_cleaned_text(monkeypatch):
    pred, seen = _stub_predictor(monkeypatch)
    proba, used = pred.predict(['hello world', 'ramro xaina'], mode='ensemble')
    assert used == 'ml+dl_ensemble'
    assert seen['ml_input'] == ['ML:hello world', 'ML:ramro xaina']
    assert seen['dl_input'] == ['DL:hello world', 'DL:ramro xaina']
    assert pred._ml_cleaner.calls == [['hello world', 'ramro xaina']]
    assert pred._dl_cleaner.calls == [['hello world', 'ramro xaina']]
    assert proba.shape == (2, 3)


def test_skipped_comments_are_counted_not_classified(monkeypatch):
    pred, seen = _stub_predictor(monkeypatch)
    comments = [{'text': t} for t in ['great song', '', 'यो राम्रो छ', 'sub4sub', '🦒', 'nice video']]
    r = pred.analyze_video(comments, {'video_id': 'x'}, mode='ml')
    assert r.fetched_count == 6
    assert r.analyzed_count == 2
    assert r.skipped == {
        'empty_from_api': 1,
        'spam': 1,
        'devanagari': 1,
        'other_script': 0,
        'no_usable_text': 1,
    }
    assert seen['ml_input'] == ['ML:great song', 'ML:nice video']


def test_all_skipped_raises(monkeypatch):
    pred, _ = _stub_predictor(monkeypatch)
    with pytest.raises(P.NoValidCommentsError):
        pred.analyze_video([{'text': ''}, {'text': 'यो'}], {}, mode='ml')


def test_pipelined_and_list_paths_agree(monkeypatch):
    pred, _ = _stub_predictor(monkeypatch)
    comments = [{'text': f'comment number {i}'} for i in range(5)]
    q = queue.Queue()
    q.put(comments[:2])
    q.put(comments[2:])
    q.put(None)
    a = pred.analyze_video_pipelined(q, {}, mode='ensemble')
    b = pred.analyze_video(comments, {}, mode='ensemble')
    assert (a.distribution, a.net_score, a.fetched_count) == (b.distribution, b.net_score, b.fetched_count)


LABELS = ['negative', 'neutral', 'positive']


def _summ(n_neg, n_neu, n_pos):
    labels = ['negative'] * n_neg + ['neutral'] * n_neu + ['positive'] * n_pos
    proba = np.array([[0.6, 0.2, 0.2]] * len(labels))
    return P.summarize_predictions(labels, proba, LABELS)


def test_summary_metrics():
    s = _summ(20, 30, 50)
    assert s['overall_sentiment'] == 'positive'
    assert s['net_score'] == pytest.approx(0.30)
    assert s['agreement'] == pytest.approx(0.50)
    assert s['margin_pp'] == pytest.approx(20.0)
    assert s['verdict_strength'] == 'clear'
    assert s['mean_model_confidence'] == pytest.approx(0.6)
    assert s['distribution'] == {'negative': 20.0, 'neutral': 30.0, 'positive': 50.0}


def test_near_tie_is_split_and_exact_tie_is_deterministic():
    s = _summ(34, 33, 33)
    assert s['verdict_strength'] == 'split'
    assert _summ(40, 40, 20)['overall_sentiment'] == 'neutral'  # neg/neu tie → neutral
    assert _summ(40, 20, 40)['overall_sentiment'] == 'positive'  # neg/pos tie → positive
    assert _summ(10, 46, 44)['verdict_strength'] == 'split'
    assert _summ(10, 48, 42)['verdict_strength'] == 'lean'
