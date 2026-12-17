"""Which ONNX file OnnxSentimentModel serves: model_file > onnx_meta serve_file > model.int8.onnx > model.onnx."""

import json

import numpy as np
import pytest

onnx = pytest.importorskip('onnx')
pytest.importorskip('onnxruntime')
tokenizers = pytest.importorskip('tokenizers')

from src.onnx_model import OnnxSentimentModel  # noqa: E402


def _graph(path, logits):
    """Tiny graph: logits = constant row per input row (ignores the tokens)."""
    from onnx import TensorProto, helper, numpy_helper

    ids = helper.make_tensor_value_info('input_ids', TensorProto.INT64, ['b', 's'])
    mask = helper.make_tensor_value_info('attention_mask', TensorProto.INT64, ['b', 's'])
    out = helper.make_tensor_value_info('logits', TensorProto.FLOAT, ['b', 3])
    row = numpy_helper.from_array(np.array([logits], dtype=np.float32), 'row')
    nodes = [
        helper.make_node('Cast', ['attention_mask'], ['m'], to=TensorProto.FLOAT),
        helper.make_node('ReduceMax', ['m'], ['one'], axes=[1], keepdims=1),  # (b, 1), all ones
        helper.make_node('Mul', ['one', 'row'], ['logits']),
    ]
    g = helper.make_graph(nodes, 'g', [ids, mask], [out], [row])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid('', 13)])
    m.ir_version = 8
    onnx.save(m, str(path))


@pytest.fixture
def folder(tmp_path):
    from tokenizers import Tokenizer, models, pre_tokenizers

    tok = Tokenizer(models.WordLevel({'[PAD]': 0, '[UNK]': 1, 'good': 2}, unk_token='[UNK]'))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.save(str(tmp_path / 'tokenizer.json'))
    (tmp_path / 'onnx_meta.json').write_text(
        json.dumps({'labels': ['negative', 'neutral', 'positive'], 'max_length': 8})
    )
    _graph(tmp_path / 'model.onnx', [0, 0, 9])  # positive
    _graph(tmp_path / 'model.int8.onnx', [9, 0, 0])  # negative
    _graph(tmp_path / 'model.w8_a8_e8.onnx', [0, 9, 0])  # neutral
    return tmp_path


def _label(m):
    return ['negative', 'neutral', 'positive'][int(m.proba(['good stuff'])[0].argmax())]


def test_default_prefers_int8(folder):
    assert OnnxSentimentModel(folder).file == 'model.int8.onnx'


def test_serve_file_in_meta_wins(folder):
    meta = json.loads((folder / 'onnx_meta.json').read_text())
    meta['serve_file'] = 'model.w8_a8_e8.onnx'
    (folder / 'onnx_meta.json').write_text(json.dumps(meta))
    m = OnnxSentimentModel(folder)
    assert m.file == 'model.w8_a8_e8.onnx'
    assert _label(m) == 'neutral'


def test_model_file_argument_wins(folder):
    meta = json.loads((folder / 'onnx_meta.json').read_text())
    meta['serve_file'] = 'model.w8_a8_e8.onnx'
    (folder / 'onnx_meta.json').write_text(json.dumps(meta))
    m = OnnxSentimentModel(folder, model_file='model.onnx')
    assert m.file == 'model.onnx'
    assert _label(m) == 'positive'


def test_missing_serve_file_raises(folder):
    meta = json.loads((folder / 'onnx_meta.json').read_text())
    meta['serve_file'] = 'model.gone.onnx'
    (folder / 'onnx_meta.json').write_text(json.dumps(meta))
    with pytest.raises(FileNotFoundError):
        OnnxSentimentModel(folder)
