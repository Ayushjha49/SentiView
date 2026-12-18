"""
dapt.py: domain-adaptive pre-training (DAPT) of MuRIL-base: one epoch of masked-LM on unlabelled
YouTube comments, after adding the emoji tokens. finetune.py --init <out>/final then fine-tunes
from this checkpoint. Used unchanged by the Colab notebook (notebooks/stage4_finetune.ipynb).

    python scripts/train/dapt.py --corpus data/dapt/dapt_corpus.txt --out /content/dapt \
        --emoji-tokens scripts/train/emoji_tokens.json [--max-minutes 55] [--max-steps N]

Corpus: one comment per line, already cleaned with backend/src/onnx_model.normalise (built by
scripts/data/dapt_corpus.py; no gold comment or near duplicate, no training row). EVAL_LINES
lines (seeded) are held out to measure the masked-LM loss before and after.

Training
  - emoji tokens are added and initialised exactly as in finetune.py (same file, same order, so
    the same ids); masked-LM then trains their embeddings along with the rest
  - 15 % of tokens masked (BERT recipe: 80 % [MASK], 10 % random, 10 % kept), max 128 tokens,
    dynamic padding, lr 5e-5 with 6 % warm-up and linear decay, fp16 on GPU
  - memory (a T4 has 15 GB): the loss is computed only on the masked positions, so the
    197k-word output layer runs on about 15 % of the tokens instead of all of them (training
    and eval); eval keeps the loss only (no logits), batch 16. Before training, a GPU check
    runs one forward/backward pass on a worst-case batch (every row --max-len tokens, 20 %
    masked) and adds the optimizer's memory (12 bytes per weight); it picks the largest
    micro-batch (32, 16, 8, 4) whose estimated peak stays under --mem-gib (default 12 GB) and
    uses gradient accumulation so the effective batch stays --bs (32).
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True reduces fragmentation
  - --max-minutes: a time budget. Training stops cleanly when it is reached (the learning-rate
    schedule is not stretched) and the model is saved as if the epoch had ended; dapt_metrics.json
    records how much of the epoch ran
  - checkpoints every --save-minutes go to <out>/checkpoints (local disk); a rerun in the same
    runtime resumes from the newest one. They are deleted when the final model is saved
Outputs in --out
  final/             encoder (MuRIL BertModel incl. its pooler) + tokenizer with the emoji tokens;
                     this is what goes to Drive and what finetune.py --init loads
  dapt_metrics.json  lines, steps, minutes, held-out masked-LM loss before/after, GPU memory, settings
  done.flag          written last; a rerun skips DAPT when it exists
"""

import argparse
import json
import math
import os
import platform
import random
import shutil
import sys
import time
from pathlib import Path

# Must be set before transformers is imported (see finetune.py): hub kernels break the CPU export.
os.environ['USE_HUB_KERNELS'] = 'NO'
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')  # before torch touches CUDA
sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch  # noqa: E402
import transformers  # noqa: E402
from finetune import (
    CANDIDATES,
    add_emoji_tokens,
    init_emoji_embeddings,
    kernel_layers,
)  # noqa: E402
from transformers import (  # noqa: E402
    AutoModel,
    AutoModelForMaskedLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainerCallback,
    TrainingArguments,
    set_seed,
)

EVAL_LINES = 2000
EVAL_BS = 16
GIB = 1024**3


def masked_lm_loss(model, inputs, fp16=False):
    """Mean cross-entropy over the masked positions only. Same value as BertForMaskedLM's own loss,
    but the vocabulary projection runs on the masked tokens instead of every token."""
    labels = inputs['labels']
    with torch.autocast('cuda', dtype=torch.float16, enabled=fp16):
        hidden = model.base_model(
            input_ids=inputs['input_ids'],
            attention_mask=inputs.get('attention_mask'),
            token_type_ids=inputs.get('token_type_ids'),
        ).last_hidden_state
        sel = labels.ne(-100)
        if not sel.any():  # no masked token in this batch: zero loss that still has a graph
            return hidden.sum() * 0.0
        scores = model.cls(hidden[sel])  # (masked tokens, vocab)
    return torch.nn.functional.cross_entropy(scores.float(), labels[sel])


class MaskedOnlyTrainer(Trainer):
    """Trainer whose loss (train and eval) is masked_lm_loss; eval returns the loss only."""

    loss_is_scaled_for_ga = False  # a plain mean: the Trainer divides by the accumulation steps

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        loss = masked_lm_loss(model, inputs, fp16=self.args.fp16)
        return (loss, {'loss': loss}) if return_outputs else loss


def gpu_check(model, tok, bs, max_len, mem_gib, mask_share=0.20):
    """Pick the largest micro-batch whose worst-case peak (one forward/backward pass on a full
    batch of max_len tokens + optimizer state) fits mem_gib. Returns (micro_bs, info)."""
    params = sum(p.numel() for p in model.parameters())
    optim = 12 * params  # Adam: two fp32 moments + foreach temporaries
    special = set(tok.all_special_ids)
    vocab = torch.tensor([i for i in range(len(tok)) if i not in special][:50000], device='cuda')
    tried = []
    for micro in (bs, bs // 2, bs // 4, bs // 8):
        if micro < 1 or bs % micro or micro in [t['micro_bs'] for t in tried]:
            continue
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            g = torch.Generator(device='cuda').manual_seed(0)
            ids = vocab[torch.randint(len(vocab), (micro, max_len), device='cuda', generator=g)]
            labels = torch.where(torch.rand(ids.shape, device='cuda', generator=g) < mask_share, ids, -100)
            batch = {'input_ids': ids, 'attention_mask': torch.ones_like(ids), 'labels': labels}
            masked_lm_loss(model, batch, fp16=True).backward()
            peak = torch.cuda.max_memory_allocated()
        except torch.cuda.OutOfMemoryError:
            peak = float('inf')
        model.zero_grad(set_to_none=True)
        total = peak + optim
        tried.append(
            {
                'micro_bs': micro,
                'pass_peak_gib': round(peak / GIB, 2) if peak != float('inf') else 'OOM',
                'estimated_peak_gib': round(total / GIB, 2) if total != float('inf') else 'OOM',
            }
        )
        print(f'GPU check: micro-batch {micro} x {max_len} tokens: {tried[-1]}', flush=True)
        if total <= mem_gib * GIB:
            break
    else:
        sys.exit(f'GPU check failed: no micro-batch fits {mem_gib} GiB ({tried})')
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    info = {
        'gpu': torch.cuda.get_device_name(0),
        'gpu_total_gib': round(torch.cuda.get_device_properties(0).total_memory / GIB, 2),
        'budget_gib': mem_gib,
        'params': params,
        'optimizer_gib': round(optim / GIB, 2),
        'tried': tried,
    }
    return micro, info


class TimeBudget(TrainerCallback):
    """Stop training (and checkpoint) when the time budget is used up; checkpoint every save_s."""

    def __init__(self, budget_s, save_s):
        self.budget_s, self.save_s, self.t0, self.last_save, self.hit = budget_s, save_s, None, None, False

    def on_train_begin(self, args, state, control, **kw):
        self.t0 = self.last_save = time.time()

    def on_step_end(self, args, state, control, **kw):
        now = time.time()
        if self.budget_s and now - self.t0 > self.budget_s:
            self.hit = True
            control.should_training_stop = True
        if self.save_s and now - self.last_save > self.save_s:
            self.last_save = now
            control.should_save = True
        return control


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--corpus', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--model', default='muril')
    ap.add_argument('--emoji-tokens', help='same file as finetune.py --emoji-tokens')
    ap.add_argument('--epochs', type=float, default=1)
    ap.add_argument('--bs', type=int, default=32, help='effective batch (micro-batch x accumulation)')
    ap.add_argument('--micro-bs', type=int, default=0, help='0 = the largest that passes the GPU check')
    ap.add_argument('--mem-gib', type=float, default=12, help='GPU memory budget for the GPU check')
    ap.add_argument('--lr', type=float, default=5e-5)
    ap.add_argument('--max-len', type=int, default=128)
    ap.add_argument('--mlm-prob', type=float, default=0.15)
    ap.add_argument('--max-minutes', type=float, default=55, help='time budget for training (0 = none)')
    ap.add_argument('--save-minutes', type=float, default=15)
    ap.add_argument('--eval-lines', type=int, default=EVAL_LINES)
    ap.add_argument(
        '--max-lines', type=int, default=0, help='use only the first N corpus lines (smoke tests)'
    )
    ap.add_argument('--max-steps', type=int, default=-1, help='stop after N steps (smoke tests)')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--cpu', action='store_true')
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'done.flag').exists():
        print(f'{out} already done; delete done.flag to run DAPT again')
        return
    set_seed(args.seed)
    spec = CANDIDATES.get(args.model, {'model': args.model, 'tokenizer': args.model})
    gpu = torch.cuda.is_available() and not args.cpu
    print(
        f'python {platform.python_version()}, torch {torch.__version__}, transformers {transformers.__version__}; '
        f'device {"cuda" if gpu else "cpu"}; USE_HUB_KERNELS={os.environ["USE_HUB_KERNELS"]}',
        flush=True,
    )

    lines = [t for t in Path(args.corpus).read_text(encoding='utf-8').split('\n') if t.strip()]
    if args.max_lines:
        lines = lines[: args.max_lines]
    random.Random(args.seed).shuffle(lines)
    n_eval = min(args.eval_lines, len(lines) // 10)
    ev, tr = lines[:n_eval], lines[n_eval:]
    tok = AutoTokenizer.from_pretrained(spec['tokenizer'])
    new_tokens = add_emoji_tokens(tok, args.emoji_tokens) if args.emoji_tokens else []

    class DS(torch.utils.data.Dataset):
        def __init__(self, texts):
            self.enc = tok(texts, truncation=True, max_length=args.max_len, return_special_tokens_mask=True)

        def __len__(self):
            return len(self.enc['input_ids'])

        def __getitem__(self, i):
            return {k: self.enc[k][i] for k in ('input_ids', 'attention_mask', 'special_tokens_mask')}

    ds_tr, ds_ev = DS(tr), DS(ev)
    n_tok = sum(map(len, ds_tr.enc['input_ids']))
    print(f'corpus: {len(tr):,} training lines ({n_tok:,} tokens), {len(ev):,} held out', flush=True)

    model = AutoModelForMaskedLM.from_pretrained(spec['model'], use_kernels=False)
    assert not model.use_kernels and not kernel_layers(model), 'hub kernels must be off'
    emoji_info = init_emoji_embeddings(model, tok, new_tokens) if new_tokens else None
    if emoji_info:
        print(f'embeddings: {emoji_info}', flush=True)
    out_emb = model.get_output_embeddings()
    assert out_emb.weight.data_ptr() == model.get_input_embeddings().weight.data_ptr(), 'MLM decoder not tied'
    assert out_emb.weight.shape[0] >= len(tok)

    mem_info = None
    if gpu:
        model.to('cuda')
        micro, mem_info = (
            gpu_check(model, tok, args.bs, args.max_len, args.mem_gib)
            if not args.micro_bs
            else (args.micro_bs, None)
        )
    else:
        micro = args.micro_bs or args.bs
    assert args.bs % micro == 0, f'--bs {args.bs} is not a multiple of the micro-batch {micro}'
    accum = args.bs // micro
    print(f'batch: {micro} x {accum} accumulation = {args.bs} effective', flush=True)
    steps_per_epoch = math.ceil(len(tr) / args.bs)
    planned = args.max_steps if args.max_steps > 0 else math.ceil(steps_per_epoch * args.epochs)
    targs = TrainingArguments(
        output_dir=str(out / 'checkpoints'),
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        learning_rate=args.lr,
        per_device_train_batch_size=micro,
        gradient_accumulation_steps=accum,
        per_device_eval_batch_size=EVAL_BS,
        prediction_loss_only=True,
        warmup_steps=max(1, int(0.06 * planned)),
        weight_decay=0.01,
        eval_strategy='no',
        save_strategy='no',  # TimeBudget asks for checkpoints by wall time
        save_total_limit=1,
        logging_steps=100,
        report_to=[],
        seed=args.seed,
        data_seed=args.seed,
        fp16=gpu,
        use_cpu=args.cpu,
        dataloader_num_workers=2 if gpu else 0,
    )
    budget = TimeBudget(args.max_minutes * 60, args.save_minutes * 60)
    trainer = MaskedOnlyTrainer(
        model=model,
        args=targs,
        train_dataset=ds_tr,
        eval_dataset=ds_ev,
        processing_class=tok,
        data_collator=DataCollatorForLanguageModeling(
            tok, mlm_probability=args.mlm_prob, pad_to_multiple_of=8
        ),
        callbacks=[budget],
    )

    def heldout_loss():
        torch.manual_seed(1234)  # the same masks before and after
        return round(trainer.evaluate()['eval_loss'], 4)

    ckpts = sorted((out / 'checkpoints').glob('checkpoint-*'), key=lambda p: int(p.name.split('-')[1]))
    before = heldout_loss()
    print(f'held-out masked-LM loss before: {before} (perplexity {math.exp(before):.1f})', flush=True)
    print(
        f'{planned:,} steps planned (effective batch {args.bs}); time budget {args.max_minutes:g} min; '
        + (f'resuming from {ckpts[-1].name}' if ckpts else 'starting from step 0'),
        flush=True,
    )
    t0 = time.time()
    trainer.train(resume_from_checkpoint=str(ckpts[-1]) if ckpts else None)
    train_s = time.time() - t0
    after = heldout_loss()
    print(f'held-out masked-LM loss after: {after} (perplexity {math.exp(after):.1f})', flush=True)
    if mem_info:
        mem_info['training_peak_gib'] = round(torch.cuda.max_memory_allocated() / GIB, 2)
        print(f"GPU memory: peak {mem_info['training_peak_gib']} GiB during training and eval", flush=True)

    # Save the encoder as a BertModel with MuRIL's pooler (BertForMaskedLM has no pooler, and the
    # classifier finetune.py builds uses it), plus the tokenizer with the emoji tokens.
    enc = AutoModel.from_pretrained(spec['model'], use_kernels=False)
    if enc.get_input_embeddings().weight.shape[0] != model.get_input_embeddings().weight.shape[0]:
        enc.resize_token_embeddings(model.get_input_embeddings().weight.shape[0], mean_resizing=False)
    res = enc.load_state_dict(model.base_model.state_dict(), strict=False)
    assert all(k.startswith('pooler.') for k in res.missing_keys), res.missing_keys
    assert not res.unexpected_keys, res.unexpected_keys
    final = out / 'final'
    enc.save_pretrained(str(final))
    tok.save_pretrained(str(final))
    steps = trainer.state.global_step
    metrics = {
        'model': args.model,
        'checkpoint': spec['model'],
        'corpus': Path(args.corpus).name,
        'train_lines': len(tr),
        'train_tokens': n_tok,
        'heldout_lines': len(ev),
        'epochs_planned': args.epochs,
        'steps_planned': planned,
        'steps_done': steps,
        'epoch_fraction_done': round(steps / max(1, steps_per_epoch), 3),
        'stopped_by_time_budget': budget.hit,
        'train_minutes': round(train_s / 60, 1),
        'heldout_mlm_loss_before': before,
        'heldout_mlm_loss_after': after,
        'heldout_perplexity_before': round(math.exp(before), 2),
        'heldout_perplexity_after': round(math.exp(after), 2),
        'lr': args.lr,
        'batch_size': args.bs,
        'micro_batch_size': micro,
        'gradient_accumulation_steps': accum,
        'gpu_memory': mem_info,
        'max_length': args.max_len,
        'mlm_probability': args.mlm_prob,
        'seed': args.seed,
        'device': 'cuda' if gpu else 'cpu',
        'emoji_tokens': {**emoji_info, 'file': Path(args.emoji_tokens).name} if emoji_info else None,
        'pooler': 'from the original checkpoint (masked-LM does not train it)',
        'versions': {
            'torch': torch.__version__,
            'transformers': transformers.__version__,
            'python': platform.python_version(),
        },
        'loss_log': [
            {'step': h['step'], 'loss': round(h['loss'], 4)} for h in trainer.state.log_history if 'loss' in h
        ],
    }
    (out / 'dapt_metrics.json').write_text(json.dumps(metrics, indent=2) + '\n')
    shutil.copy(out / 'dapt_metrics.json', final / 'dapt_metrics.json')
    shutil.rmtree(out / 'checkpoints', ignore_errors=True)
    (out / 'done.flag').write_text(time.strftime('%Y-%m-%d %H:%M:%S') + '\n')
    print(json.dumps({k: metrics[k] for k in list(metrics)[:17]}, indent=2), flush=True)


if __name__ == '__main__':
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    sys.exit(main())
