# Stage 4: fixing quantization, scoring on gold, choosing the app model

Date 2026-12-17, branch `stage-4-models`. The models are from run 3 of the Colab training (`models/stage4/{minilm,xlmr,muril}`, same data and seed as runs 1–2). Training-validation macro-F1 over the three runs: MiniLM 0.803/0.801/0.802, XLM-R 0.821/0.820/0.821, MuRIL 0.822/0.823/0.822.

**Short answer:** the app should use **MiniLM with per-channel int8** (`minilm/model.int8_pc.onnx`). It is the only model that meets the 30-second budget: 11 s per 2,000 comments and 714 MB of RAM. On gold-test it beats the current app by +0.12 primary macro-F1 (significant). It is not measurably worse than the two larger models overall. MuRIL is slightly better on Romanized Nepali, but costs about 42 s per 2,000 comments. If you can accept ~45 s, switch to **MuRIL `model.w8_a8_e8.onnx`**.

## 1. Fixing quantization (training validation split only, never gold)

**Why MuRIL's int8 failed.** The export used `quantize_dynamic` with default settings:
- every weight matrix and the word-embedding table got a single int8 scale per tensor;
- activations got a single uint8 scale per tensor at run time.

One extreme value then squeezes all the others into a few int8 steps. The weights are the cause:
- excluding the embeddings did not help (39 %);
- one scale per output channel (`_pc`) brought agreement up to 86–88 %, which is still too low;
- quantizing only the weights, in blocks of 32 values with a scale each, fixed it (99.5–99.7 %).

The pooler and classifier are `Gemm` nodes, which dynamic int8 never touches, so they were already excluded.

**Options tried** (`scripts/train/quantize.py`):

| Name | What it does |
|---|---|
| `int8` | the original export (dynamic int8 with default settings) |
| `int8_pc` | dynamic int8 with one scale per output channel |
| `int8_mm` / `int8_mm_pc` | int8 on the linear layers only; the embeddings stay fp32 |
| `w8` | 8-bit weights only, one scale per block of 32 weights; activations stay fp32 |
| `w8_a8` | as `w8`, but the kernel also turns activations into int8, per block of each row |
| `w8_a8_e8` | as `w8_a8`, plus the word-embedding table stored as int8 with one scale per token. The fp32 table alone is 600–770 MB in MuRIL and XLM-R. |
| `fp16` | half precision everywhere |

Tried and dropped (all measured on MuRIL):
- ORT transformer fusion: no faster, because it found no attention pattern in this export;
- batching 8–32 comments: slower;
- 4-bit weights: 36–39 s, but only 95–96.5 % agreement.

**Selection rule, fixed before measuring** (`scripts/train/quant_check.py`):
- *Usable* means all of:
  - ≥ 97 % label agreement with fp32 on all 4,531 validation rows;
  - validation macro-F1 at most 0.005 below fp32;
  - ≤ 30 s per 2,000 comments at 2 threads;
  - ≤ 2 GB peak RAM.
- Among usable files, pick the fastest. Files within 5 % of the fastest count as tied, and the tie goes to the higher agreement.
- When the first benchmarks showed that nothing accurate from MuRIL or XLM-R fits 30 s, I added a fallback: the same rule with the speed limit lifted, reported as "best (over speed budget)".

Speed and RAM were measured on the same 2,000 validation comments: one comment at a time (as the server does), 2 threads, a fresh process, on the M2.

| Model | File | Agreement with fp32 | Val macro-F1 | Val ne_rom | Val ne_en_mix | s / 2,000 | Peak RAM MB | File MB |
|---|---|---|---|---|---|---|---|---|
| minilm | fp32 | 100.0 % | 0.802 | 0.711 | 0.833 | 27.8 | 1,598 | 449 |
| minilm | fp16 | 100.0 % | 0.802 | 0.711 | 0.833 | 30.8 | 1,089 | 225 |
| minilm | int8 (original) | 95.3 % | 0.794 | 0.711 | 0.829 | 11.4 | 713 | 113 |
| minilm | int8_mm | 95.5 % | 0.797 | 0.708 | 0.832 | 11.5 | 1,544 | 388 |
| minilm | int8_mm_pc | 98.1 % | 0.799 | 0.711 | 0.827 | 12.8 | 1,553 | 388 |
| minilm | **int8_pc (chosen)** | 97.8 % | 0.800 | 0.716 | 0.829 | 12.1 | 714 | 113 |
| minilm | w8 | 99.8 % | 0.802 | 0.711 | 0.835 | 62.4 | 1,542 | 391 |
| minilm | w8_a8 | 99.7 % | 0.802 | 0.709 | 0.835 | 15.1 | 1,553 | 391 |
| minilm | w8_a8_e8 | 99.6 % | 0.802 | 0.709 | 0.831 | 15.0 | 728 | 117 |
| xlmr | fp32 | 100.0 % | 0.820 | 0.704 | 0.863 | 99.9 | 2,731 | 1,061 |
| xlmr | fp16 | 100.0 % | 0.820 | 0.704 | 0.863 | 102.3 | 2,042 | 531 |
| xlmr | int8 (original) | 93.5 % | 0.808 | 0.690 | 0.860 | 33.8 | 1,054 | 266 |
| xlmr | int8_mm | 93.8 % | 0.804 | 0.687 | 0.843 | 38.4 | 2,712 | 816 |
| xlmr | int8_mm_pc | 94.3 % | 0.814 | 0.697 | 0.847 | 31.8 | 2,721 | 817 |
| xlmr | int8_pc | 94.5 % | 0.812 | 0.703 | 0.853 | 31.1 | 1,055 | 266 |
| xlmr | w8 | 99.4 % | 0.820 | 0.697 | 0.859 | 274.6 | 2,729 | 828 |
| xlmr | w8_a8 | 99.1 % | 0.820 | 0.700 | 0.856 | 39.3 | 2,730 | 828 |
| xlmr | **w8_a8_e8 (best, over speed budget)** | 99.2 % | 0.820 | 0.703 | 0.859 | 50.6 | 1,149 | 280 |
| muril | fp32 | 100.0 % | 0.821 | 0.759 | 0.864 | 93.0 | 2,327 | 906 |
| muril | fp16 | 100.0 % | 0.821 | 0.759 | 0.864 | 89.3 | 1,561 | 454 |
| muril | int8 (original) | **38.6 %** | 0.266 | 0.261 | 0.244 | 30.4 | 646 | 227 |
| muril | int8_mm | 39.3 % | 0.278 | 0.249 | 0.256 | 33.2 | 2,078 | 662 |
| muril | int8_mm_pc | 88.0 % | 0.788 | 0.714 | 0.842 | 30.0 | 2,079 | 662 |
| muril | int8_pc | 86.0 % | 0.774 | 0.701 | 0.832 | 29.5 | 647 | 228 |
| muril | w8 | 99.7 % | 0.822 | 0.758 | 0.875 | 277.4 | 2,089 | 674 |
| muril | w8_a8 | 99.6 % | 0.822 | 0.759 | 0.873 | 45.9 | 2,176 | 674 |
| muril | **w8_a8_e8 (best, over speed budget)** | 99.5 % | 0.822 | 0.759 | 0.873 | 49.6 | 742 | 241 |

What this shows:
- **XLM-R's original int8 was also lossy:** 93.5 % agreement on the full validation split. The 64-text check during training said 86 %.
- **The budget is not reachable for the larger models:** no MuRIL or XLM-R file that stays faithful to fp32 runs in 30 s at 2 threads on the M2. The only ones near 30 s are the inaccurate int8 files. These are 12-layer, 768-wide models, about 4× the compute of MiniLM, and the time goes on real arithmetic: comments average 22 tokens.
- **Speed measurements vary:** single runs drifted by up to 20 % over the session (the M2 has no fan). The picks and the old app were therefore re-measured together: 3 interleaved rounds, median (`final_bench` in the gold reports). Those are the speed numbers below.
- **4 threads were not faster:** they were slower than 2 for all three models, one comment at a time (MiniLM 12.3 s, MuRIL 51.2 s, XLM-R 52.5 s per 2,000).

The pick for each model is now recorded as `serve_file` in its `onnx_meta.json` (local, gitignored), and `backend/src/onnx_model.py` loads that file. A MuRIL folder can no longer silently serve the broken `model.int8.onnx`.

## 2. Gold results

Inference uses the server's code (`backend/src/onnx_model.py`): the tokenizer's own pad token, the same normalisation and truncation, and batch 1. *Primary* is the mean macro-F1 over ne_rom, ne_en_mix, hi_rom and en. Each language's macro-F1 has a 95 % bootstrap CI. Mixed-sentiment rows are excluded. Gold was not used to choose any file. Dev is small (n = 129) and was also used to validate the LLM annotators. **Test is the final number.**

All files that pass the accuracy test, plus each fp32 reference and original int8, are in `reports/stage4_gold_{dev,test}_2026-12-17.json`. Every faithful file of a model scores within ±0.01 primary of its fp32. The table shows each model's fp32, its pick, MuRIL's broken int8 and the app's current default.

**Gold-test** (n = 437 Latin-script rows: ne_rom 71, ne_en_mix 73, hi_rom 85, en 181, other 27)

| Option | Primary [95 % CI] | ne_rom | ne_en_mix | hi_rom | en | ECE | s / 2,000 | Peak RAM MB | File MB |
|---|---|---|---|---|---|---|---|---|---|
| **v1 ensemble (app today)** | 0.582 [0.524, 0.631] | 0.526 [0.42, 0.63] | 0.651 [0.51, 0.76] | 0.548 [0.44, 0.64] | 0.603 [0.52, 0.68] | 0.140 | **3.3** | 1,324 | — |
| minilm fp32 | 0.705 [0.644, 0.754] | 0.637 [0.52, 0.75] | 0.751 [0.60, 0.87] | 0.662 [0.55, 0.75] | 0.770 [0.69, 0.84] | 0.083 | 27.8 | 1,598 | 449 |
| **minilm int8_pc** | **0.702 [0.642, 0.748]** | 0.614 [0.49, 0.72] | 0.788 [0.64, 0.90] | 0.650 [0.54, 0.75] | 0.755 [0.67, 0.82] | 0.093 | **11.3** | **714** | 113 |
| xlmr fp32 | 0.720 [0.663, 0.769] | 0.696 [0.58, 0.80] | 0.709 [0.57, 0.82] | 0.674 [0.57, 0.77] | 0.798 [0.73, 0.86] | 0.087 | 99.9 | 2,731 | 1,061 |
| **xlmr w8_a8_e8** | **0.713 [0.655, 0.761]** | 0.686 [0.57, 0.79] | 0.696 [0.55, 0.81] | 0.665 [0.56, 0.76] | 0.808 [0.74, 0.87] | 0.089 | 47.0 | 1,146 | 280 |
| muril fp32 | 0.715 [0.658, 0.760] | 0.689 [0.58, 0.80] | 0.816 [0.70, 0.90] | 0.629 [0.52, 0.72] | 0.726 [0.65, 0.79] | 0.144 | 93.0 | 2,327 | 906 |
| muril int8 (original) | 0.251 [0.202, 0.292] | 0.298 | 0.238 | 0.285 | 0.184 | 0.512 | 30.4 | 646 | 227 |
| **muril w8_a8_e8** | **0.714 [0.659, 0.759]** | 0.673 [0.56, 0.79] | 0.816 [0.70, 0.90] | 0.641 [0.53, 0.74] | 0.726 [0.65, 0.79] | 0.145 | 41.8 | 742 | 241 |

**Gold-dev** (n = 129: ne_rom 22, ne_en_mix 20, hi_rom 25, en 54)

| Option | Primary [95 % CI] | ne_rom | ne_en_mix | hi_rom | en |
|---|---|---|---|---|---|
| v1 ensemble | 0.619 [0.505, 0.719] | 0.706 | 0.657 | 0.529 | 0.582 |
| minilm int8_pc | 0.619 [0.506, 0.713] | 0.534 | 0.657 | 0.688 | 0.598 |
| xlmr w8_a8_e8 | 0.698 [0.569, 0.795] | 0.709 | 0.778 | 0.528 | 0.777 |
| muril w8_a8_e8 | 0.730 [0.613, 0.829] | 0.800 | 0.677 | 0.639 | 0.803 |

**Paired bootstrap on gold-test, primary metric** (2,000 resamples within language):

| Comparison | Difference [95 % CI] | P(first is better) |
|---|---|---|
| minilm int8_pc − v1 | +0.120 [+0.050, +0.186] | 1.00 |
| xlmr w8_a8_e8 − v1 | +0.131 [+0.063, +0.198] | 1.00 |
| muril w8_a8_e8 − v1 | +0.132 [+0.069, +0.192] | 1.00 |
| muril − minilm (picks) | +0.012 [−0.042, +0.071] | 0.66 |
| xlmr − minilm (picks) | +0.012 [−0.039, +0.062] | 0.69 |
| muril − xlmr (picks) | +0.001 [−0.049, +0.052] | 0.53 |
| muril − minilm, ne_rom only | +0.058 [−0.059, +0.186] | 0.82 |
| muril − minilm, ne_en_mix only | +0.028 [−0.105, +0.175] | 0.66 |
| muril − xlmr, ne_en_mix only | +0.121 [+0.000, +0.262] | 0.98 |
| muril − xlmr, en only | −0.082 [−0.143, −0.020] | 0.00 |

What this shows:
1. **Every Stage 4 model beats the current app clearly**, by +0.12 to +0.13 primary on test. The CIs are far from zero.
2. **The three Stage 4 models are not separable overall on gold-test.** The differences are ≤ 0.012 and the CIs cross zero.
3. **MuRIL vs MiniLM on Romanized Nepali.** MuRIL is ahead in every measurement:
   - val ne_rom F1 0.759 vs 0.716 (n = 840), and the same gap appeared in all 3 training runs;
   - gold-dev 0.800 vs 0.534 (n = 22);
   - gold-test 0.673 vs 0.614 (n = 71).
   Gold alone is too small to confirm it.
4. **MuRIL vs XLM-R.** Against XLM-R, MuRIL is better on Nepali-English mix (+0.12, P = 0.98) and worse on English (−0.08, significant). On test, XLM-R's validation deficit on ne_rom did not show (0.686 vs 0.673).
5. **Calibration.** MuRIL's confidence numbers are less reliable (ECE 0.145 vs 0.09 for MiniLM and XLM-R). This matters if the app shows confidence.

## 3. Recommendation: MiniLM, per-channel int8

**Use `minilm/model.int8_pc.onnx` in the app.**
- It is the only option inside both budgets: 11.3 s per 2,000 comments and 714 MB.
- On gold-test it gains as much as the larger models over today's app: +0.12 primary, with the CIs overlapping theirs.

**The upgrade path is MuRIL `w8_a8_e8`**, if you can relax the speed budget to about 45 s per 2,000 (it measures 41.8 s here and needs 742 MB):
- it is the best model for Romanized Nepali, on validation and in the same direction on gold;
- it is as good as MiniLM on Nepali-English mix;
- it is weaker on English.

XLM-R has no advantage that justifies its cost: it is slower (47 s) and uses more RAM (1.1 GB) for the same overall score.

### What each option means for someone using the app

Each example below is a video with 2,000 comments, where the app reads the comments and shows how many are positive, neutral and negative. "Right" means the label matches the human gold label. These are gold-test accuracies, so they are rough: 71–181 comments per language.

| | Old app (today) | MiniLM int8_pc (recommended) | MuRIL w8_a8_e8 | XLM-R w8_a8_e8 |
|---|---|---|---|---|
| Waiting time for the labels, 2,000 comments | ~3 s | ~11 s | ~42 s | ~47 s |
| Romanized Nepali comments labelled right, out of 10 | about 6 | about 6½ | about 7 | about 7 |
| Nepali-English mix right, out of 10 | about 7½ | about 8½ | about 8½ | about 8½ |
| English right, out of 10 | about 7 | about 8 | about 7½ | about 8½ |
| Server memory | 1.3 GB | 0.7 GB | 0.7 GB | 1.1 GB |

On the larger validation sample (840 Romanized Nepali, 529 mixed comments), MuRIL gets about **4 more comments right out of every 100** than MiniLM in both groups: Romanized Nepali 77 vs 73, mix 88 vs 84.

In practice:
- **Old app:** answers fastest. It is wrong more often in every language; in the made-up examples below it reads a plain question and a request as negative.
- **MiniLM:** handles everyday Nepali and mixed comments well, and its percentage bars are much closer to the truth than today's. It still misses more Romanized Nepali than MuRIL; one example is the mild complaint below.
- **MuRIL:** about 4 more Romanized Nepali comments right per 100. The user waits about four times longer than with MiniLM.
- **MuRIL's original int8:** called almost everything "neutral" and would have made the bars meaningless. Do not use it.

**Made-up example comments** (written for this report, not from the data; 8 comments prove nothing, they only show the kind of difference):

| Comment | Old app | MiniLM int8_pc | MuRIL w8_a8_e8 | MuRIL original int8 |
|---|---|---|---|---|
| "dai ko video ekdam ramro cha, keep it up" | positive | positive | positive | neutral ✗ |
| "kasto bakwas content, time waste bhayo" | negative | negative | negative | neutral ✗ |
| "yo song kaile release hunchha?" (a question) | negative ✗ | neutral | neutral | neutral |
| "next video ma pokhara ko bare ma banaunus na" (a request) | negative ✗ | neutral | neutral | neutral |
| "malai ta khasai man parena, sound quality ali kharab cha" | negative | positive ✗ | negative | neutral ✗ |
| "yesto video banaune bhanda nabanaunu nai ramro" ("better not to make videos like this") | positive ✗ | negative | negative | neutral ✗ |
| "thank you sir, explanation ekdam clear thiyo" | positive (0.62) | positive (0.98) | positive (0.99) | neutral ✗ |

## Caveats

- **Speed was measured on an M2 at 2 threads,** not yet in the 2-CPU / 2 GB container (Stage 4 acceptance). x86 int8 kernels differ, so the MuRIL/XLM-R gap to 30 s may shrink or grow there.
- **Seeds:** the three training runs shared data and seed, so their spread shows run-to-run noise only. PLAN 4.9 (a second seed) is still open.
- **Devanagari:** the app still skips Devanagari comments. Their scores are in the JSON, but not part of this decision.

## Reproduce

```
venv/bin/python scripts/train/quantize.py models/stage4/<model>                 # variants from model.onnx
venv/bin/python scripts/train/quant_check.py models/stage4/<model> --write-meta # val agreement, speed/RAM, pick
venv/bin/python -m eval.stage4_gold                                             # gold dev/test, paired tests, final bench
venv/bin/python eval/bench_v1.py                                                # old app speed/RAM on the same 2,000 comments
```

`onnx-ir==1.2.0` is needed for the `w8*` variants (added to `requirements/train.txt`).
