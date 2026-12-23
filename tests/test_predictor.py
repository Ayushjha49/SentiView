"""Predictor analysis path (skips, pipelining) and video-level aggregation (MC-04).
The old ML + BiLSTM ensemble is tested in test_legacy_predictor.py."""

import queue
from pathlib import Path

import numpy as np
import pytest

import predictor as P


class RecordingModel:
    """Stands in for an OnnxSentimentModel; records the texts it was given."""

    def __init__(self, name='muril_v4', out=(0.1, 0.1, 0.8), seen=None):
        self.name, self.file, self.model_dir = name, 'model.onnx', Path('/nonexistent') / name
        self.out, self.seen = out, seen if seen is not None else {}
        self.calls = 0

    def proba(self, texts):
        self.calls += 1
        self.seen.setdefault('input', []).extend(texts)
        return np.tile(self.out, (len(texts), 1))


def _stub_predictor(monkeypatch, out=None):
    """A SentimentPredictor whose main model is a RecordingModel (no files needed)."""
    pred = P.SentimentPredictor()
    seen = {}
    pred._main = RecordingModel(out=out if out is not None else (0.1, 0.1, 0.8), seen=seen)
    return pred, seen


def test_predict_runs_the_main_model(monkeypatch):
    pred, seen = _stub_predictor(monkeypatch)
    proba, used = pred.predict(['hello world', 'ramro xaina'], mode='auto')
    assert used == 'transformer:muril_v4'
    assert seen['input'] == ['hello world', 'ramro xaina']  # raw text: the model normalises itself
    assert proba.shape == (2, 3)


def test_skipped_comments_are_counted_not_classified(monkeypatch):
    pred, seen = _stub_predictor(monkeypatch)
    comments = [{'text': t} for t in ['great song', '', 'यो राम्रो छ', 'sub4sub', '🦒', 'nice video']]
    r = pred.analyze_video(comments, {'video_id': 'x'}, mode='muril')
    assert r.fetched_count == 6
    assert r.analyzed_count == 2
    assert r.skipped == {
        'empty_from_api': 1,
        'spam': 1,
        'devanagari': 1,
        'other_script': 0,
        'no_usable_text': 1,
    }
    assert seen['input'] == ['great song', 'nice video']
    assert r.model_used == 'transformer:muril_v4'


def test_all_skipped_raises(monkeypatch):
    pred, _ = _stub_predictor(monkeypatch)
    with pytest.raises(P.NoValidCommentsError):
        pred.analyze_video([{'text': ''}, {'text': 'यो'}], {}, mode='muril')


def test_pipelined_and_list_paths_agree(monkeypatch):
    pred, _ = _stub_predictor(monkeypatch)
    comments = [{'text': f'comment number {i}'} for i in range(5)]
    q = queue.Queue()
    q.put(comments[:2])
    q.put(comments[2:])
    q.put(None)
    a = pred.analyze_video_pipelined(q, {}, mode='auto')
    b = pred.analyze_video(comments, {}, mode='auto')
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
