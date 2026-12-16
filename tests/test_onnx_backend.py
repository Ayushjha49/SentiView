"""Stage 5: ONNX transformer serving (src/onnx_model.py) and the predictor's 'auto' mode.

A tiny ONNX graph and tokenizer are built on the fly, so no model files are needed.
The real pilot model is tested too when it is present locally (marked slow).
"""

import json
import os
from pathlib import Path

import numpy as np
import pytest

onnx = pytest.importorskip('onnx')
pytest.importorskip('onnxruntime')
pytest.importorskip('tokenizers')

import predictor as P
from src import config
from src.onnx_model import OnnxSentimentModel, normalise, resolve_model_dir

VOCAB = {'<pad>': 0, '<unk>': 1, 'good': 2, 'bad': 3, 'meh': 4}
# Model output order deliberately differs from predictor.LABELS.
MODEL_LABELS = ['positive', 'negative', 'neutral']


def _write_tiny_model(folder: Path, labels=MODEL_LABELS, file='model.int8.onnx'):
    """logits = sum over unmasked tokens of a per-token embedding row."""
    from onnx import TensorProto, helper, numpy_helper
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace

    folder.mkdir(parents=True, exist_ok=True)
    emb = np.zeros((len(VOCAB), 3), dtype=np.float32)
    emb[VOCAB['good'], labels.index('positive')] = 4.0
    emb[VOCAB['bad'], labels.index('negative')] = 4.0
    emb[VOCAB['meh'], labels.index('neutral')] = 4.0
    emb[VOCAB['<pad>']] = [50.0, -50.0, 0.0]  # would dominate if padding were not masked
    nodes = [
        helper.make_node('Gather', ['emb', 'input_ids'], ['e']),
        helper.make_node('Cast', ['attention_mask'], ['m'], to=TensorProto.FLOAT),
        helper.make_node('Unsqueeze', ['m', 'ax_last'], ['m3']),
        helper.make_node('Mul', ['e', 'm3'], ['em']),
        helper.make_node('ReduceSum', ['em', 'ax_seq'], ['logits'], keepdims=0),
    ]
    graph = helper.make_graph(
        nodes,
        'tiny',
        [
            helper.make_tensor_value_info('input_ids', TensorProto.INT64, ['batch', 'seq']),
            helper.make_tensor_value_info('attention_mask', TensorProto.INT64, ['batch', 'seq']),
        ],
        [helper.make_tensor_value_info('logits', TensorProto.FLOAT, ['batch', 3])],
        initializer=[
            numpy_helper.from_array(emb, 'emb'),
            numpy_helper.from_array(np.array([-1], dtype=np.int64), 'ax_last'),
            numpy_helper.from_array(np.array([1], dtype=np.int64), 'ax_seq'),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 17)])
    model.ir_version = 8
    onnx.save(model, str(folder / file))

    tok = Tokenizer(WordLevel(VOCAB, unk_token='<unk>'))
    tok.pre_tokenizer = Whitespace()
    tok.save(str(folder / 'tokenizer.json'))
    (folder / 'onnx_meta.json').write_text(json.dumps({'labels': labels, 'max_length': 16}))
    return folder


@pytest.fixture
def tiny_dir(tmp_path):
    return _write_tiny_model(tmp_path / 'tiny')


def test_probabilities_are_in_predictor_label_order(tiny_dir):
    m = OnnxSentimentModel(tiny_dir, threads=1)
    p = m.proba(['GOOD good', 'bad', 'meh', 'good good good good bad meh'])
    assert p.shape == (4, 3)
    np.testing.assert_allclose(p.sum(axis=1), 1.0, rtol=1e-5)
    labels = [P.SentimentPredictor.LABELS[i] for i in p.argmax(axis=1)]
    # Short and long texts in one batch: padding must not change the answer.
    assert labels == ['positive', 'negative', 'neutral', 'positive']


def test_padding_uses_the_tokenizers_pad_token(tiny_dir):
    m = OnnxSentimentModel(tiny_dir, threads=1, batch_size=8)
    batched = m.proba(['bad', 'good good good good good'])
    m.batch_size = 1
    np.testing.assert_allclose(batched, m.proba(['bad', 'good good good good good']), atol=1e-6)


def test_empty_input(tiny_dir):
    assert OnnxSentimentModel(tiny_dir, threads=1).proba([]).shape == (0, 3)


def test_falls_back_to_fp32_file(tmp_path):
    d = _write_tiny_model(tmp_path / 'fp32', file='model.onnx')
    assert OnnxSentimentModel(d, threads=1).file == 'model.onnx'


@pytest.mark.parametrize('missing', ['onnx_meta.json', 'tokenizer.json', 'model.int8.onnx'])
def test_missing_file_is_a_clear_error(tiny_dir, missing):
    (tiny_dir / missing).unlink()
    with pytest.raises(FileNotFoundError, match=missing.split('.')[0]):
        OnnxSentimentModel(tiny_dir, threads=1)


def test_bad_labels_rejected(tmp_path):
    d = _write_tiny_model(tmp_path / 'x')
    (d / 'onnx_meta.json').write_text(json.dumps({'labels': ['a', 'b', 'c'], 'max_length': 8}))
    with pytest.raises(ValueError):
        OnnxSentimentModel(d, threads=1)


def test_resolve_model_dir(tmp_path):
    assert resolve_model_dir('', tmp_path) is None
    assert resolve_model_dir('minilm_pilot', tmp_path) == tmp_path / 'minilm_pilot'
    assert resolve_model_dir(str(tmp_path / 'abs'), Path('/elsewhere')) == tmp_path / 'abs'


def test_normalise():
    assert normalise('  Ramro   XA\n') == 'ramro xa'


# ── Predictor integration ───────────────────────────────────────────────────
def test_auto_mode_uses_the_transformer(tiny_dir, monkeypatch):
    monkeypatch.setattr(config, 'ONNX_MODEL', str(tiny_dir))
    pred = P.SentimentPredictor()
    assert pred.load_all() == ['transformer']
    assert not pred._ml_loaded and not pred._dl_loaded  # old models not loaded at start
    proba, used = pred.predict(['good', 'bad'], mode='auto')
    assert used == 'transformer:tiny'
    assert proba.argmax(axis=1).tolist() == [2, 0]
    assert pred.loaded_models() == ['transformer:tiny']


def test_auto_mode_falls_back_when_transformer_missing(tmp_path, monkeypatch):
    from test_predictor import _stub_predictor

    monkeypatch.setattr(config, 'ONNX_MODEL', str(tmp_path / 'nope'))
    pred, _ = _stub_predictor(monkeypatch)
    with pytest.raises(RuntimeError):
        pred.load_onnx()
    assert 'FileNotFoundError' in pred.onnx_error
    _, used = pred.predict(['good'], mode='auto')
    assert used == 'ml+dl_ensemble'
    with pytest.raises(RuntimeError):
        pred.predict(['good'], mode='transformer')


def test_analysis_reports_progress_and_comment_fields(tiny_dir, monkeypatch):
    monkeypatch.setattr(config, 'ONNX_MODEL', str(tiny_dir))
    pred = P.SentimentPredictor()
    pred.load_onnx()
    comments = [{'text': 'good', 'likes': i, 'published': '2026-01-01T00:00:00Z'} for i in range(150)]
    comments.append({'text': ''})  # skipped
    events = []
    r = pred.analyze_video(comments, {}, mode='auto', on_progress=lambda e, d: events.append((e, d)))
    assert [e for e, _ in events] == ['fetched', 'classified', 'fetched', 'classified']
    assert events[-1][1] == {'fetched': 151, 'classified': 150, 'skipped': 1}
    cp = r.comment_predictions[5]
    assert (cp.likes, cp.published, cp.sentiment, cp.language) == (
        5,
        '2026-01-01T00:00:00Z',
        'positive',
        'en',
    )


def test_should_stop_cancels(tiny_dir, monkeypatch):
    monkeypatch.setattr(config, 'ONNX_MODEL', str(tiny_dir))
    pred = P.SentimentPredictor()
    stopped = []
    with pytest.raises(P.AnalysisCancelled):
        pred.analyze_video_pipelined(
            __import__('queue').Queue(),
            {},
            mode='auto',
            on_stop=lambda: stopped.append(1),
            should_stop=lambda: True,
        )
    assert stopped == [1]


# ── The real pilot model, when present locally ──────────────────────────────
def _pilot_dir():
    for name in (os.getenv('ONNX_MODEL', ''), 'minilm_pilot', 'pilot_minilm_1ep'):
        d = resolve_model_dir(name, config.STAGE4_MODELS_DIR) if name else None
        if d and (d / 'onnx_meta.json').exists():
            return d
    return None


@pytest.mark.slow
@pytest.mark.skipif(_pilot_dir() is None, reason='no Stage 4 model folder under models/stage4/')
def test_real_pilot_model_sanity():
    m = OnnxSentimentModel(_pilot_dir(), threads=2)
    p = m.proba(['This video is absolutely amazing!', 'Worst video ever, total waste of time'])
    assert p.argmax(axis=1).tolist() == [2, 0]


def test_gold_scorer_and_server_give_identical_scores(tmp_path, monkeypatch):
    """eval/onnx_predict.py must score exactly like the server, whatever the page grouping."""
    import sys

    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root))
    from eval.onnx_predict import OnnxModel

    d = _write_tiny_model(tmp_path / 'm')
    texts = ['good', 'bad bad good', 'meh', 'good good meh bad', 'unknown words here'] * 30
    gold = OnnxModel(d, 'model.int8.onnx', 1).proba(texts)

    monkeypatch.setattr(config, 'ONNX_MODEL', str(d))
    pred = P.SentimentPredictor()
    pred.load_onnx()
    r = pred.analyze_video([{'text': t} for t in texts], {}, mode='auto', page_size=7)
    served = np.array(
        [[cp.scores[lab] for lab in P.SentimentPredictor.LABELS] for cp in r.comment_predictions]
    )
    np.testing.assert_allclose(served, gold, atol=1e-4)  # scores are rounded to 4 decimals
    assert 'eval.onnx_predict' in sys.modules
