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
Outputs in --out
  best/              model + tokenizer (no optimizer state)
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


def export_onnx(model, tok, out, max_len):
    from onnxruntime.quantization import QuantType, quantize_dynamic

    model = model.to('cpu').eval()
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
    return {
        'onnx_mb': round(onnx_path.stat().st_size / 2**20, 1),
        'int8_mb': round(int8_path.stat().st_size / 2**20, 1),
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
    args = ap.parse_args()

    spec = CANDIDATES.get(args.model, {'model': args.model, 'tokenizer': args.model, 'lr': 2e-5})
    lr = args.lr or spec['lr']
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'done.flag').exists():
        print(f'{out} already done; delete done.flag to retrain')
        return
    set_seed(args.seed)

    df = pd.read_csv(args.data, keep_default_na=False)
    df['y'] = df['label'].map({c: i for i, c in enumerate(CLASSES)})
    tr, va = df[df.split == 'train'].reset_index(drop=True), df[df.split == 'val'].reset_index(drop=True)
    tok = AutoTokenizer.from_pretrained(spec['tokenizer'])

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

    model = AutoModelForSequenceClassification.from_pretrained(
        spec['model'],
        num_labels=3,
        id2label=dict(enumerate(CLASSES)),
        label2id={c: i for i, c in enumerate(CLASSES)},
    )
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

    pred = trainer.predict(DS(va)).predictions.argmax(-1)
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
    }
    if not args.no_export:
        metrics['export'] = export_onnx(trainer.model, tok, out, args.max_len)
    (out / 'metrics.json').write_text(json.dumps(metrics, indent=2) + '\n')
    shutil.rmtree(out / 'checkpoints', ignore_errors=True)
    (out / 'done.flag').write_text(time.strftime('%Y-%m-%d %H:%M:%S') + '\n')
    print(
        json.dumps(
            {k: metrics[k] for k in ('model', 'val_macro_f1', 'val_per_lang', 'train_seconds', 'device')},
            indent=2,
        )
    )


if __name__ == '__main__':
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    sys.exit(main())
