"""
quantize.py: build gentler quantized variants of a Stage 4 model from its fp32 model.onnx.

    venv/bin/python scripts/train/quantize.py models/stage4/muril [--variants int8_mm_pc,w8]

Writes model.<variant>.onnx next to model.onnx. model.int8.onnx (the original
export: quantize_dynamic with defaults) is left as it is, for comparison.

Why: the default dynamic int8 export agreed with fp32 on only 34-38 % of labels
for MuRIL (86 % for XLM-R, 98 % for MiniLM). The default quantizes every
weight MatMul *and* the word-embedding Gather with a single scale per tensor,
and quantizes activations to uint8 per tensor at run time. One outlier value
then squeezes everything else into a few int8 steps.

Variants (in the graph, the pooler and classifier are Gemm nodes, which dynamic
int8 never quantizes, so they stay fp32 in every int8 variant):
  int8_pc     dynamic int8, one scale per output channel, all default ops (incl. embeddings)
  int8_mm     dynamic int8, linear-layer MatMuls only (embeddings stay fp32), one scale per tensor
  int8_mm_pc  dynamic int8, linear-layer MatMuls only, one scale per output channel
  w8          weight-only int8 (MatMulNBits, blocks of 32 weights per scale); activations stay fp32
  w8_a8       as w8, but the kernel may quantize activations to int8 per block (accuracy_level 4)
  fp16        all weights and compute in float16 (inputs/outputs stay int64/float32)
  w8_a8_e8    as w8_a8, plus the word-embedding table stored as int8 with one scale per row
              (per token): it is the biggest tensor (e.g. 197k x 768 for MuRIL, 600 MB in fp32)

Tried and dropped (MuRIL, 2,000 comments, 2 threads): onnxruntime's transformer fusion before
w8_a8_e8 (41.3 s, the same as without: it found no attention pattern in this export); batches
of 8 or 32 instead of 1 (54 s, 59 s); blocks of 128 (42 s); 4-bit weights (36-39 s, but only
95-96.5 % agreement on 800 validation rows).

Needs onnx and onnxruntime (onnx-ir as well for w8/w8_a8). Selection of the
variant to serve is done by scripts/train/quant_check.py on the training
validation split only.
"""

import argparse
import sys
import time
from pathlib import Path

VARIANTS = ['int8_pc', 'int8_mm', 'int8_mm_pc', 'w8', 'w8_a8', 'fp16', 'w8_a8_e8']


def weight_only_int8(model, accuracy_level=4):
    """8-bit weights per block of 32 (MatMulNBits). accuracy_level 4 lets the kernel quantize
    activations to int8 per block of each row (fast, and still independent of batch-mates); 1 keeps fp32."""
    from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer

    q = MatMulNBitsQuantizer(
        model,
        bits=8,
        block_size=32,
        is_symmetric=True,
        accuracy_level=accuracy_level,
        op_types_to_quantize=('MatMul',),
    )
    q.process()
    return q.model.model


def int8_embedding_rows(model):
    """Store the largest Gather table as int8 with one fp32 scale per row.

    Gather(W, ids) becomes Cast(Gather(Wq, ids)) * Unsqueeze(Gather(scale, ids), -1), so the
    table is 1 byte per value at run time too (a DequantizeLinear before the Gather would be
    folded back to fp32 when the session loads).
    """
    import numpy as np
    import onnx
    from onnx import helper, numpy_helper

    g = model.graph
    inits = {t.name: t for t in g.initializer}
    gathers = [n for n in g.node if n.op_type == 'Gather' and n.input[0] in inits]
    node = max(gathers, key=lambda n: int(np.prod(inits[n.input[0]].dims)))
    w = numpy_helper.to_array(inits[node.input[0]]).astype(np.float32)
    scale = np.abs(w).max(axis=1) / 127.0
    scale[scale == 0] = 1.0
    wq = np.clip(np.round(w / scale[:, None]), -127, 127).astype(np.int8)
    base = node.input[0].replace('.', '_').replace('/', '_')
    g.initializer.remove(inits[node.input[0]])
    g.initializer.extend(
        [
            numpy_helper.from_array(wq, f'{base}_int8'),
            numpy_helper.from_array(scale.astype(np.float32), f'{base}_scale'),
            numpy_helper.from_array(np.array([-1], dtype=np.int64), f'{base}_axes'),
        ]
    )
    ids, out = node.input[1], node.output[0]
    new = [
        helper.make_node('Gather', [f'{base}_int8', ids], [f'{base}_q'], name=f'{base}_gather_q', axis=0),
        helper.make_node(
            'Cast', [f'{base}_q'], [f'{base}_qf'], name=f'{base}_cast', to=onnx.TensorProto.FLOAT
        ),
        helper.make_node('Gather', [f'{base}_scale', ids], [f'{base}_s'], name=f'{base}_gather_s', axis=0),
        helper.make_node('Unsqueeze', [f'{base}_s', f'{base}_axes'], [f'{base}_s1'], name=f'{base}_unsq'),
        helper.make_node('Mul', [f'{base}_qf', f'{base}_s1'], [out], name=f'{base}_dequant'),
    ]
    i = list(g.node).index(node)
    g.node.remove(node)
    for k, n in enumerate(new):
        g.node.insert(i + k, n)
    return model


def build(src: Path, dst: Path, variant: str):
    import onnx
    from onnxruntime.quantization import QuantType, quantize_dynamic

    if variant.startswith('int8'):
        quantize_dynamic(
            str(src),
            str(dst),
            weight_type=QuantType.QInt8,
            per_channel=variant.endswith('_pc'),
            op_types_to_quantize=['MatMul'] if '_mm' in variant else None,
            extra_options={'MatMulConstBOnly': True},  # only weight MatMuls, never attention
        )
    elif variant in ('w8', 'w8_a8'):
        m = weight_only_int8(onnx.load(str(src)), accuracy_level=4 if variant == 'w8_a8' else 1)
        onnx.save(m, str(dst))
    elif variant == 'w8_a8_e8':
        onnx.save(int8_embedding_rows(weight_only_int8(onnx.load(str(src)))), str(dst))
    elif variant == 'fp16':
        from onnxruntime.transformers.float16 import convert_float_to_float16

        m = convert_float_to_float16(onnx.load(str(src)), keep_io_types=True)
        onnx.save(m, str(dst))
    else:
        sys.exit(f'unknown variant {variant}; choose from {VARIANTS}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('model_dir')
    ap.add_argument('--variants', default=','.join(VARIANTS))
    ap.add_argument('--force', action='store_true', help='rebuild files that exist')
    args = ap.parse_args()
    d = Path(args.model_dir)
    src = d / 'model.onnx'
    for v in args.variants.split(','):
        dst = d / f'model.{v}.onnx'
        if dst.exists() and not args.force:
            print(f'{dst} exists, skipped')
            continue
        t0 = time.time()
        build(src, dst, v)
        print(f'{dst}  {dst.stat().st_size / 2**20:.0f} MB  ({time.time() - t0:.0f}s)', flush=True)


if __name__ == '__main__':
    main()
