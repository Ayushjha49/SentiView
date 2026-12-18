"""
finetune.py: fine-tune one multilingual encoder on the Stage 4 training set,
then export it to ONNX + int8. Used unchanged by the Colab notebook
(notebooks/stage4_finetune.ipynb) and by local pilots.

    python scripts/train/finetune.py --model minilm --data data/train/stage4_new_include_f1.csv \
        --out models/stage4/minilm [--epochs 3] [--seed 42] [--max-steps N]

Candidates (--model): xlmr, minilm, muril, or any Hugging Face checkpoint id.

Training
  - three classes (negative, neutral, positive); rows with split == "val" are
    the validation set (training data, never gold)
  - evaluated three times per epoch on val macro-F1; the best checkpoint is
    kept and training stops after one epoch (3 evaluations) without improvement
  - class-weighted cross-entropy when any class is under 20 % of the training
    rows (--class-weights auto), since model selection uses macro-F1
  - resumes from the newest checkpoint in --out after a disconnect
  - Hugging Face hub kernels are disabled: on a GPU they swap layers such as
    GELU for CUDA-only code, and the trained model then fails on CPU
  - --emoji-tokens FILE (MuRIL v3 onwards): adds the emojis listed in FILE
    (scripts/train/emoji_tokens.json, built by scripts/train/emoji_vocab.py) as new
    tokens, so they stop being [UNK]. Each new embedding row starts as the mean of
    the embeddings of the emoji's name ("❤" from "red heart"). The text must come
    from backend/src/onnx_model.normalise, which puts spaces around emojis. The
    embedding table grows only if the tokenizer outgrows it; the ONNX export and
    tokenizer.json carry the new tokens, so serving needs no change.
  - --init DIR (optional): start from a local checkpoint instead of the hub weights, e.g. the
    DAPT output of scripts/train/dapt.py (<out>/final). Its tokenizer is used too, so emoji
    tokens added there are already known ("0 added (150 already known)") and keep their
    trained embeddings. --model still sets the learning rate and the name in metrics.json.
Export (always on CPU)
  - reloads best/ from disk on CPU, runs a forward-pass check (and compares it
    with the GPU predictions when training ran in the same process), exports,
    then checks the ONNX output against PyTorch
  - if export fails, rerunning skips training (trained.flag) and only exports
Outputs in --out
  best/              model + tokenizer (no optimizer state)
  trained.flag       training finished; metrics.json has the val scores
  model.onnx         fp32 ONNX (input_ids, attention_mask -> logits)
  model.int8.onnx    dynamic int8 quantization of model.onnx
  tokenizer.json     fast tokenizer for onnx inference without transformers
  metrics.json       val macro-F1 overall and per language, settings, versions
  done.flag          written last; the notebook skips models that have it
"""

import argparse
import json
import math
import os
import platform
import shutil
import sys
import time
from pathlib import Path

# Must be set before transformers is imported. transformers 5 loads models with
# hub kernels on by default when the `kernels` package is installed (it is a
# transformers dependency). On Colab's GPU this binds GELU to a CUDA-only kernel,
# so the model breaks on CPU (ONNX export, CPU eval).
os.environ['USE_HUB_KERNELS'] = 'NO'

import numpy as np
import pandas as pd
import torch
import transformers
from sklearn.metrics import f1_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
    set_seed,
)

CANDIDATES = {
    'xlmr': {'model': 'xlm-roberta-base', 'tokenizer': 'xlm-roberta-base', 'lr': 2e-5},
    'minilm': {
        'model': 'microsoft/Multilingual-MiniLM-L12-H384',
        'tokenizer': 'xlm-roberta-base',
        'lr': 5e-5,
    },
    'muril': {'model': 'google/muril-base-cased', 'tokenizer': 'google/muril-base-cased', 'lr': 3e-5},
}
CLASSES = ['negative', 'neutral', 'positive']


class WeightedTrainer(Trainer):
    def __init__(self, *a, class_weights=None, **kw):
        super().__init__(*a, **kw)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if self.class_weights is None:
            return super().compute_loss(model, inputs, return_outputs, num_items_in_batch)
        labels = inputs.pop('labels')
        outputs = model(**inputs)
        loss = torch.nn.functional.cross_entropy(
            outputs.logits, labels, weight=self.class_weights.to(outputs.logits.device)
        )
        return (loss, outputs) if return_outputs else loss


def macro_f1(y, p):
    return float(f1_score(y, p, labels=[0, 1, 2], average='macro', zero_division=0))


def kernel_layers(model):
    """Names of submodules whose code comes from a hub kernel instead of torch/transformers."""
    return [
        name
        for name, m in model.named_modules()
        if 'kernels' in (type(m).__module__ + ' ' + getattr(type(m).forward, '__module__', ''))
    ]


def load_cpu_model(best_dir):
    """Reload the saved best model from disk, on CPU, fp32, without hub kernels."""
    model = (
        AutoModelForSequenceClassification.from_pretrained(
            str(best_dir), use_kernels=False, dtype=torch.float32
        )
        .to('cpu')
        .eval()
    )
    bad = kernel_layers(model)
    if model.use_kernels or bad:
        sys.exit(
            f'EXPORT CHECK FAILED: hub kernels are still active after reloading {best_dir} '
            f'(layers: {bad[:5]}). Uninstall the "kernels" package and rerun.'
        )
    return model


def cpu_check(model, tok, texts, max_len, ref_logits=None):
    """Forward pass on CPU with a clear message on failure. Returns the logits."""
    enc = tok(texts, padding=True, truncation=True, max_length=max_len, return_tensors='pt')
    try:
        with torch.no_grad():
            logits = model(input_ids=enc['input_ids'], attention_mask=enc['attention_mask']).logits
    except Exception as e:
        sys.exit(
            f'EXPORT CHECK FAILED: the saved model does not run on CPU ({type(e).__name__}: {e}). '
            'A GPU-only layer (e.g. a hub kernel) is the usual cause; nothing was exported.'
        )
    if tuple(logits.shape) != (len(texts), len(CLASSES)) or not torch.isfinite(logits).all():
        sys.exit(f'EXPORT CHECK FAILED: CPU output has shape {tuple(logits.shape)} or non-finite values.')
    msg = f'CPU check passed: {len(texts)} texts, output {tuple(logits.shape)}'
    if ref_logits is not None:
        agree = float((logits.argmax(-1).numpy() == np.asarray(ref_logits).argmax(-1)).mean())
        msg += f', same label as the training run for {agree:.0%}'
        if agree < 0.95:
            sys.exit(
                f'EXPORT CHECK FAILED: the reloaded CPU model agrees with the training run on only {agree:.0%} '
                'of the check texts (expected >= 95%).'
            )
    print(msg, flush=True)
    return logits.numpy(), enc


def export_onnx(model, tok, out, max_len, check_texts, ref_logits=None):
    import onnxruntime as ort
    from onnxruntime.quantization import QuantType, quantize_dynamic

    torch_logits, check_enc = cpu_check(model, tok, check_texts, max_len, ref_logits)
    enc = tok(['a short example', 'another one'], padding=True, return_tensors='pt')
    onnx_path, int8_path = out / 'model.onnx', out / 'model.int8.onnx'
    torch.onnx.export(
        model,
        (enc['input_ids'], enc['attention_mask']),
        str(onnx_path),
        input_names=['input_ids', 'attention_mask'],
        output_names=['logits'],
        dynamic_axes={
            'input_ids': {0: 'batch', 1: 'seq'},
            'attention_mask': {0: 'batch', 1: 'seq'},
            'logits': {0: 'batch'},
        },
        opset_version=17,
        dynamo=False,
    )
    quantize_dynamic(str(onnx_path), str(int8_path), weight_type=QuantType.QInt8)
    tok.backend_tokenizer.save(str(out / 'tokenizer.json'))
    (out / 'onnx_meta.json').write_text(json.dumps({'labels': CLASSES, 'max_length': max_len}, indent=2))

    # ONNX must match PyTorch on CPU (fp32 closely; int8 mostly the same labels).
    feeds = {k: check_enc[k].numpy().astype(np.int64) for k in ('input_ids', 'attention_mask')}
    fp32 = ort.InferenceSession(str(onnx_path), providers=['CPUExecutionProvider']).run(None, feeds)[0]
    int8 = ort.InferenceSession(str(int8_path), providers=['CPUExecutionProvider']).run(None, feeds)[0]
    diff = float(np.abs(fp32 - torch_logits).max())
    int8_agree = float((int8.argmax(-1) == torch_logits.argmax(-1)).mean())
    if diff > 1e-3:
        sys.exit(f'EXPORT CHECK FAILED: ONNX fp32 differs from PyTorch by {diff:.2g} (max abs logit).')
    print(f'ONNX check passed: fp32 max diff {diff:.1e}; int8 same label for {int8_agree:.0%}', flush=True)
    return {
        'onnx_mb': round(onnx_path.stat().st_size / 2**20, 1),
        'int8_mb': round(int8_path.stat().st_size / 2**20, 1),
        'onnx_fp32_max_diff': round(diff, 6),
        'int8_label_agreement': round(int8_agree, 4),
        'check_texts': len(check_texts),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--data', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--epochs', type=float, default=3)
    ap.add_argument('--lr', type=float, default=None)
    ap.add_argument('--bs', type=int, default=32)
    ap.add_argument('--max-len', type=int, default=128)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--max-steps', type=int, default=-1, help='stop after N steps (smoke tests)')
    ap.add_argument('--class-weights', choices=['auto', 'on', 'off'], default='auto')
    ap.add_argument('--no-export', action='store_true')
    ap.add_argument('--cpu', action='store_true', help='train on CPU (on a 16 GB Mac, MPS swapped heavily)')
    ap.add_argument('--emoji-tokens', help='JSON list of {"token", "name"}: emojis to add as new tokens')
    ap.add_argument('--init', help='start from this local checkpoint (model + tokenizer), e.g. DAPT output')
    args = ap.parse_args()

    spec = CANDIDATES.get(args.model, {'model': args.model, 'tokenizer': args.model, 'lr': 2e-5})
    lr = args.lr or spec['lr']
    if args.init:
        assert (Path(args.init) / 'config.json').exists(), f'--init {args.init}: no config.json there'
        spec = {**spec, 'model': args.init, 'tokenizer': args.init}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'done.flag').exists():
        print(f'{out} already done; delete done.flag to retrain')
        return
    set_seed(args.seed)
    try:
        import kernels  # noqa: F401

        kern = 'installed, disabled'
    except ImportError:
        kern = 'not installed'
    print(
        f'python {platform.python_version()}, torch {torch.__version__}, transformers {transformers.__version__}; '
        f'hub kernels: {kern} (USE_HUB_KERNELS={os.environ["USE_HUB_KERNELS"]})',
        flush=True,
    )

    df = pd.read_csv(args.data, keep_default_na=False)
    df['y'] = df['label'].map({c: i for i, c in enumerate(CLASSES)})
    tr, va = df[df.split == 'train'].reset_index(drop=True), df[df.split == 'val'].reset_index(drop=True)
    tok = AutoTokenizer.from_pretrained(spec['tokenizer'])
    new_tokens = add_emoji_tokens(tok, args.emoji_tokens) if args.emoji_tokens else []

    class DS(torch.utils.data.Dataset):
        def __init__(self, frame):
            self.enc = tok(frame.text.tolist(), truncation=True, max_length=args.max_len)
            self.y = frame.y.tolist()

        def __len__(self):
            return len(self.y)

        def __getitem__(self, i):
            return {
                'input_ids': self.enc['input_ids'][i],
                'attention_mask': self.enc['attention_mask'][i],
                'labels': self.y[i],
            }

    shares = np.bincount(tr.y, minlength=3) / len(tr)
    use_w = args.class_weights == 'on' or (args.class_weights == 'auto' and shares.min() < 0.20)
    weights = torch.tensor(1 / (3 * shares), dtype=torch.float) if use_w else None
    print(
        f'train {len(tr):,} val {len(va):,}; class shares {np.round(shares, 3).tolist()}; '
        f'class-weighted loss: {use_w}'
    )

    best_dir = out / 'best'
    n_check = min(64, len(va))
    check_texts, ref_logits = va.text[:n_check].tolist(), None
    if (out / 'trained.flag').exists():
        print('training already finished (trained.flag); exporting only', flush=True)
        metrics = json.loads((out / 'metrics.json').read_text())
    else:
        metrics, ref_logits = train(
            args, spec, lr, out, tok, DS, tr, va, shares, use_w, weights, n_check, new_tokens
        )
    if not args.no_export:
        model = load_cpu_model(best_dir)
        tok = AutoTokenizer.from_pretrained(str(best_dir))
        metrics['export'] = export_onnx(model, tok, out, args.max_len, check_texts, ref_logits)
        (out / 'metrics.json').write_text(json.dumps(metrics, indent=2) + '\n')
    shutil.rmtree(out / 'checkpoints', ignore_errors=True)
    (out / 'done.flag').write_text(time.strftime('%Y-%m-%d %H:%M:%S') + '\n')
    print(
        json.dumps(
            {k: metrics[k] for k in ('model', 'val_macro_f1', 'val_per_lang', 'train_seconds', 'device')},
            indent=2,
        )
    )


def add_emoji_tokens(tok, path):
    """Add the emojis in `path` to the tokenizer (in file order, so ids are the same on every
    run and on resume). Returns [(token, id, name)] for the tokens that were not known yet."""
    spec = json.loads(Path(path).read_text())
    unk = tok.unk_token_id
    fresh = [e for e in spec if tok(e['token'], add_special_tokens=False).input_ids in ([], [unk])]
    tok.add_tokens([e['token'] for e in fresh])
    out = [(e['token'], tok.convert_tokens_to_ids(e['token']), e['name']) for e in fresh]
    for t, i, _ in out:
        assert (
            tok(f'a {t} b', add_special_tokens=False).input_ids.count(i) == 1
        ), f'{t} not tokenized as one token'
    print(
        f'emoji tokens: {len(out)} added ({len(spec) - len(out)} already known); vocab {len(tok):,}',
        flush=True,
    )
    return out


def init_emoji_embeddings(model, tok, new_tokens):
    """Grow the embedding table if needed and start each new row at the mean of its name's embeddings."""
    rows = model.get_input_embeddings().weight.shape[0]
    if len(tok) > rows:
        model.resize_token_embeddings(len(tok), mean_resizing=False)
    emb = model.get_input_embeddings().weight
    with torch.no_grad():
        for _token, i, name in new_tokens:
            ids = tok(name, add_special_tokens=False).input_ids
            ids = [j for j in ids if j != tok.unk_token_id and j < rows] or [tok.unk_token_id]
            emb[i] = emb[ids].mean(0)
    return {
        'emoji_tokens_added': len(new_tokens),
        'embedding_rows_before': rows,
        'embedding_rows_after': int(emb.shape[0]),
    }


def init_info(init):
    """What --init started from: the folder name and, for a DAPT checkpoint, its summary."""
    if not init:
        return None
    info = {'dir': Path(init).name}
    m = Path(init) / 'dapt_metrics.json'
    if m.exists():
        d = json.loads(m.read_text())
        info['dapt'] = {
            k: d.get(k)
            for k in (
                'corpus',
                'train_lines',
                'steps_done',
                'epoch_fraction_done',
                'heldout_mlm_loss_before',
                'heldout_mlm_loss_after',
                'train_minutes',
            )
        }
    return info


def train(args, spec, lr, out, tok, DS, tr, va, shares, use_w, weights, n_check, new_tokens=()):
    """Train, save best/ and metrics.json, write trained.flag. Returns (metrics, logits of the check rows)."""
    model = AutoModelForSequenceClassification.from_pretrained(
        spec['model'],
        num_labels=3,
        id2label=dict(enumerate(CLASSES)),
        label2id={c: i for i, c in enumerate(CLASSES)},
        use_kernels=False,
    )
    assert not model.use_kernels and not kernel_layers(model), 'hub kernels must be off'
    emoji_info = init_emoji_embeddings(model, tok, new_tokens) if new_tokens else None
    if emoji_info:
        print(f'embeddings: {emoji_info}', flush=True)
    steps_per_epoch = math.ceil(len(tr) / args.bs)
    eval_steps = max(50, steps_per_epoch // 3)
    if args.max_steps > 0:
        eval_steps = max(10, min(eval_steps, args.max_steps // 2))
    targs = TrainingArguments(
        output_dir=str(out / 'checkpoints'),
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        learning_rate=lr,
        per_device_train_batch_size=args.bs,
        per_device_eval_batch_size=64,
        warmup_steps=max(
            1, int(0.06 * (args.max_steps if args.max_steps > 0 else steps_per_epoch * args.epochs))
        ),
        weight_decay=0.01,
        eval_strategy='steps',
        eval_steps=eval_steps,
        save_strategy='steps',
        save_steps=eval_steps,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model='macro_f1',
        greater_is_better=True,
        logging_steps=50,
        report_to=[],
        seed=args.seed,
        data_seed=args.seed,
        fp16=torch.cuda.is_available() and not args.cpu,
        use_cpu=args.cpu,
        dataloader_num_workers=2 if torch.cuda.is_available() else 0,
    )

    def compute_metrics(p):
        return {'macro_f1': macro_f1(p.label_ids, p.predictions.argmax(-1))}

    trainer = WeightedTrainer(
        model=model,
        args=targs,
        train_dataset=DS(tr),
        eval_dataset=DS(va),
        processing_class=tok,
        data_collator=DataCollatorWithPadding(tok),
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
        class_weights=weights,
    )
    ckpts = sorted((out / 'checkpoints').glob('checkpoint-*'), key=lambda p: int(p.name.split('-')[1]))
    print(f'resuming from {ckpts[-1].name}' if ckpts else 'starting from step 0', flush=True)
    t0 = time.time()
    trainer.train(resume_from_checkpoint=str(ckpts[-1]) if ckpts else None)
    train_s = time.time() - t0

    logits = trainer.predict(DS(va)).predictions
    pred = logits.argmax(-1)
    per_lang = {
        lang: {
            'n': int((va.lang == lang).sum()),
            'macro_f1': round(macro_f1(va.y[va.lang == lang], pred[va.lang == lang]), 4),
        }
        for lang in sorted(va.lang.unique())
    }
    trainer.save_model(str(out / 'best'))  # weights + config + tokenizer, no optimizer state
    metrics = {
        'model': args.model,
        'checkpoint': spec['model'],
        'data': Path(args.data).name,
        'train_rows': len(tr),
        'val_rows': len(va),
        'class_shares_train': np.round(shares, 4).tolist(),
        'class_weighted_loss': bool(use_w),
        'epochs': args.epochs,
        'max_steps': args.max_steps,
        'steps_done': trainer.state.global_step,
        'best_checkpoint': trainer.state.best_model_checkpoint,
        'lr': lr,
        'batch_size': args.bs,
        'max_length': args.max_len,
        'seed': args.seed,
        'val_macro_f1': round(macro_f1(va.y, pred), 4),
        'val_per_lang': per_lang,
        'train_seconds': round(train_s),
        'device': (
            'cpu'
            if args.cpu
            else (
                'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
            )
        ),
        'versions': {
            'torch': torch.__version__,
            'transformers': transformers.__version__,
            'python': platform.python_version(),
        },
        'history': [h for h in trainer.state.log_history if 'eval_macro_f1' in h],
        'emoji_tokens': {**emoji_info, 'file': Path(args.emoji_tokens).name} if emoji_info else None,
        'init': init_info(args.init),
    }
    (out / 'metrics.json').write_text(json.dumps(metrics, indent=2) + '\n')
    (out / 'trained.flag').write_text(time.strftime('%Y-%m-%d %H:%M:%S') + '\n')
    del trainer, model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return metrics, logits[:n_check]


if __name__ == '__main__':
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    sys.exit(main())
