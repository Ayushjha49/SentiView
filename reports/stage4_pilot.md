# PILOT: 1 epoch, partial labels, not a model-selection result

Date 2026-12-15, branch `stage-4-models`. The pilot tests the Stage 4 pipeline end to end: training set → fine-tune → ONNX int8 → gold scoring → speed/RAM. It is **not** evidence for choosing a model:
- **One epoch, one seed, one model:** Multilingual-MiniLM-L12-H384, trained on CPU because MPS ran out of memory on the 16 GB M2 (see below).
- **Partial labels:** the API stream is at 11,240 of 40,040 rows, so the training set has 25,709 of an eventual ~50k rows.
- **Gold-dev is not fully independent:** it was also used to validate the LLM annotators, so any choice made on it is slightly optimistic. **Gold-test is the only final number.**

## Setup
- **Data:** `data/train/stage4_new_include_f1.csv` (summary: `reports/trainset_stage4_new_include_f1.json`). 23,138 train + 2,571 validation rows, from training data only.
  - Sources: in-session labels 15,795, API labels at confidence ≥ 0.9 7,954, hard-English labels 1,960.
  - Synthetic-flagged rows included. Mixed and skip labels dropped.
- **Classes:** 28 % negative, 33 % neutral, 39 % positive. No class is under 20 %, so the loss was unweighted.
- **Training:** 724 steps, batch 32, max length 128, learning rate 5e-5, seed 42. Took 21 min on M2 CPU.
- **Validation macro-F1 (training data):**

| Overall | en | ne_en_mix | ne_rom | hi_rom |
|---|---|---|---|---|
| 0.714 | 0.712 | 0.809 | 0.649 | 0.560 |

- **Export:** ONNX 449 MB; int8 113 MB.

## Gold results vs the app default (v1 ensemble: ML + BiLSTM)
"Primary" is the mean macro-F1 over ne_rom, ne_en_mix, hi_rom and en, with a stratified bootstrap 95 % CI. Mixed gold rows are excluded. Reports: `reports/eval_stage4_pilot_minilm_{dev,test}_2026-12-15.json`.

| Split | Model | Primary [95 % CI] | Overall | ne_rom | ne_en_mix | hi_rom | en | Devanagari* | ECE | ms / 1k |
|---|---|---|---|---|---|---|---|---|---|---|
| dev (n=129) | v1 ensemble | 0.619 [0.505, 0.719] | 0.596 | 0.706 | 0.657 | 0.529 | 0.582 | 0.380 | 0.132 | 1,158 |
| dev | **pilot** | 0.657 [0.523, 0.763] | 0.671 | 0.672 | 0.657 | 0.573 | 0.725 | 0.632 | 0.070 | 5,470 |
| **test (n=437)** | v1 ensemble | 0.582 [0.524, 0.631] | 0.573 | 0.526 | 0.651 | 0.548 | 0.603 | 0.372 | 0.140 | 928 |
| **test** | **pilot** | **0.638 [0.582, 0.686]** | 0.687 | 0.543 | 0.681 | 0.548 | 0.778 | 0.667 | 0.050 | 5,470 |

\* Devanagari F1 is on model output for all rows. The app currently skips most Devanagari comments.

**Paired bootstrap, pilot − v1 ensemble, primary metric** (`eval/paired.py`):

| Split | Difference [95 % CI] | P(pilot better) |
|---|---|---|
| dev | +0.038 [−0.069, +0.142] | 0.75 |
| test | +0.055 [−0.007, +0.118] | 0.96 |

- **English carries the gain:** +0.18 on test. Romanized Nepali and Hinglish are level with the old model.
- **Not yet significant:** the CI on the test difference still touches zero.
- **Calibration:** much better (ECE 0.05 vs 0.14).

## Speed and memory (budget: ≤ 30 s per 2,000 comments, ≤ 2 GB RAM)
Measured with int8 ONNX on 2,000 training-validation comments, in a fresh process on the M2:

| Threads | Time per 2,000 comments | Peak RSS |
|---|---|---|
| 2 | **10.9 s** | **754 MB** |
| 4 | 11.3 s | 754 MB |

Both are within budget. Not yet measured in a 2-CPU / 2 GB container (Stage 4 acceptance).

## Pipeline findings
- **MPS:** training on MPS on the 16 GB M2 thrashed. Wired GPU memory reached about 10 GB and 8 GB of swap was used, likely from caching kernels for every padded batch shape; steps slowed from 5 s to 190 s. `finetune.py --cpu` trains locally instead; full runs belong on Colab.
- **Resume after interruption:** tested (killed after checkpoint-30, rerun continued at step 31).
- **Text normalisation:** gold text is lowercased and space-normalised at inference to match the training text. Emoji and Devanagari pass through untouched; Stage 3.5 decides how to handle them.

## Next
1. Finish the API stream (about 3 daily runs).
2. Rebuild the training set.
3. Run the Colab notebook: minilm, xlmr, muril, 3 epochs.
4. Score each model with `eval/onnx_predict.py`.
5. Seed-variance re-runs of the top two (PLAN 4.9).
