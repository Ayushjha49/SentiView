"""DAPT corpus mix, the masked-LM time budget, and no gold text in the local corpus."""

import json
import random
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts' / 'data'))
sys.path.insert(0, str(ROOT / 'scripts' / 'train'))

import dapt_corpus  # noqa: E402


def _groups(n_hi, n_en, n_unk):
    return {
        'hi_rom': [f'hi {i}' for i in range(n_hi)],
        'en': [f'en {i}' for i in range(n_en)],
        'unknown': [f'unk {i}' for i in range(n_unk)],
    }


def test_mix_keeps_non_english_and_caps_english():
    keep = dapt_corpus.mix(_groups(300, 1000, 300), random.Random(0))
    assert len(keep['target']) == 300 and len(keep['other']) == 300
    total = sum(map(len, keep.values()))
    assert len(keep['en']) == 400 and len(keep['en']) / total == pytest.approx(dapt_corpus.EN_SHARE)


def test_mix_keeps_all_english_when_under_the_cap():
    keep = dapt_corpus.mix(_groups(300, 100, 0), random.Random(0))
    assert len(keep['en']) == 100


def test_mix_trims_english_first_over_the_line_cap(monkeypatch):
    monkeypatch.setattr(dapt_corpus, 'MAX_LINES', 500)
    keep = dapt_corpus.mix(_groups(300, 1000, 150), random.Random(0))
    assert sum(map(len, keep.values())) == 500
    assert len(keep['target']) == 300 and len(keep['other']) == 150 and len(keep['en']) == 50


def test_time_budget_stops_training():
    pytest.importorskip('transformers')  # training stack (requirements/train.txt), not in CI
    from dapt import TimeBudget
    from transformers import TrainerControl

    cb, control = TimeBudget(budget_s=60, save_s=0), TrainerControl()
    cb.on_train_begin(None, None, control)
    cb.on_step_end(None, None, control)
    assert not control.should_training_stop
    cb.t0 = time.time() - 61
    cb.on_step_end(None, None, control)
    assert control.should_training_stop and cb.hit


@pytest.mark.skipif(
    not (dapt_corpus.CORPUS.exists() and (ROOT / 'data/gold/gold_v1.jsonl').exists()),
    reason='local corpus or gold text not present',
)
def test_corpus_has_no_gold_comment():
    gold = {dapt_corpus.norm(json.loads(line)['text']) for line in (ROOT / 'data/gold/gold_v1.jsonl').open()}
    lines = dapt_corpus.CORPUS.read_text(encoding='utf-8').split('\n')
    assert not [t for t in lines if dapt_corpus.norm(t) and dapt_corpus.norm(t) in gold]
    assert len(lines) == len(set(lines))


# torch maths in the same process as onnxruntime (loaded by other tests) can segfault on macOS
# (two OpenMP runtimes), so the masked-LM loss checks run in a fresh interpreter.
MASKED_LOSS_CHECK = r"""
import sys, torch
sys.path.insert(0, sys.argv[1])
from dapt import masked_lm_loss
from transformers import BertConfig, BertForMaskedLM

torch.manual_seed(0)
cfg = BertConfig(vocab_size=97, hidden_size=32, num_hidden_layers=2, num_attention_heads=2, intermediate_size=64)
model = BertForMaskedLM(cfg).eval()
ids = torch.randint(5, 97, (4, 12))
labels = torch.where(torch.rand(ids.shape) < 0.3, ids, -100)
labels[0, 0] = ids[0, 0]  # at least one masked position
batch = {'input_ids': ids, 'attention_mask': torch.ones_like(ids), 'labels': labels}
with torch.no_grad():
    full, ours = model(**batch).loss, masked_lm_loss(model, batch)
assert torch.allclose(full, ours, atol=1e-6), (full, ours)
none = dict(batch, labels=torch.full_like(ids, -100))
loss = masked_lm_loss(model, none)
assert loss.item() == 0.0 and loss.requires_grad
print('ok')
"""


def test_masked_only_loss_equals_full_mlm_loss_and_handles_no_masks():
    import subprocess

    pytest.importorskip('torch')  # training stack (requirements/train.txt), not in CI
    pytest.importorskip('transformers')

    r = subprocess.run(
        [sys.executable, '-c', MASKED_LOSS_CHECK, str(ROOT / 'scripts' / 'train')],
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0 and r.stdout.strip().endswith('ok'), r.stderr[-2000:]
