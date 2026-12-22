# MuRIL v3 vs v2 (2026-12-22)

v3 is `models/stage4/muril_v3`. It is v2's recipe plus three changes:
- DAPT: one masked-LM epoch on 74k unlabelled YouTube comments;
- 150 emoji tokens;
- 2,000 newly labelled YouTube comments, written twice in the train split.

v2 is `models/stage4/muril_v2`, the app's default.

Both models are scored as served, from `model.w8_a8_e8.onnx`, through the server's code with the current cleaning (emoji spacing included). The gold labels are also current: g242 is now Positive (guide v0.6). For both reasons, v2's numbers here differ a little from `muril_v2_vs_v1.md`.

Scripts:
- `scripts/train/quant_check.py --write-meta`;
- `eval/muril_v2_gold.py --old muril_v2 --new muril_v3 --new-val data/train/stage4_new_include_semeval_v3x2_f1.csv --rule v3`;
- `eval/error_analysis_v2.py --compare muril_v3`.

Data: `stage4_quant_muril_v3.json`, `muril_v3_vs_v2_2026-12-22.json` and `error_analysis_muril_v3_vs_v2_2026-12-22.json`. No comment text is included.

## 1. DAPT and quantization

| DAPT (`dapt_metrics.json`) | |
|---|---|
| held-out masked-LM loss (2,000 lines), before → after | 6.29 → 3.44 (perplexity 540 → 31) |
| steps | 2,251 of 2,251 (one full epoch), 6.6 min on a T4 |
| peak GPU memory | 5.17 GiB measured (estimated 7.3 GiB at micro-batch 32), under the 12 GiB budget |

Quantization: the same rule as for v1 and v2 picked `w8_a8_e8`. It is now `serve_file` in `models/stage4/muril_v3/onnx_meta.json`.

| | v2 w8_a8_e8 | v3 w8_a8_e8 |
|---|---|---|
| agreement with own fp32, own held-out val | 99.4 % | 99.1 % (5,604 rows; ne_rom 98.5 %, hi_rom 99.1 %) |
| val macro-F1, fp32 → served | 0.814 → 0.813 | 0.815 → 0.813 |
| agreement with own fp32, quant_check val | 99.5 % | 99.6 % * |
| agreement with own fp32, gold dev / test | – | 99.2 % / 99.1 % |
| s / 2,000 comments, 2 threads (median of 3, interleaved) | 50.5 | 49.3 |
| peak RAM | 742 MB | 742 MB |
| file size | 241 MB | 241 MB |

\* quant_check uses v1's validation split, and most of it is in v3's training data. That is why its val F1 reads 0.92, and why the own-val row is the one to trust.

## 2. Gold scores (primary = mean macro-F1 over ne_rom, ne_en_mix, hi_rom, en)

| | primary [95 % CI] | ne_rom | ne_en_mix | hi_rom | en |
|---|---|---|---|---|---|
| dev v2 (n = 129) | 0.740 [0.628, 0.831] | 0.800 | 0.657 | 0.770 | 0.735 |
| dev v3 | 0.713 [0.600, 0.808] | 0.744 | 0.566 | 0.844 | 0.698 |
| test v2 (n = 437) | 0.745 [0.690, 0.786] | 0.737 | 0.793 | 0.683 | 0.768 |
| test v3 | 0.728 [0.674, 0.777] | 0.626 | 0.802 | 0.723 | 0.761 |

Paired bootstrap, v3 − v2 [95 % CI], P(v3 better):

| | dev | test |
|---|---|---|
| primary | −0.027 [−0.126, +0.069], 0.30 | −0.017 [−0.061, +0.025], 0.21 |
| hi_rom | +0.074 [−0.113, +0.281], 0.79 | +0.041 [−0.051, +0.142], 0.79 |
| ne_rom | −0.056 [−0.313, +0.204], 0.32 | **−0.111 [−0.223, −0.005], 0.02** |
| ne_en_mix | −0.091 [−0.287, +0.000], 0.00 | +0.009 [−0.064, +0.072], 0.62 |
| en | −0.037 [−0.176, +0.093], 0.30 | −0.007 [−0.063, +0.049], 0.39 |

v3 changes 21 dev labels and 59 test labels. On test, its fp32 model scores 0.739, so quantization costs about 0.01 here, mostly on en and ne_rom. Even fp32 v3 is not better than served v2.

## 3. Did v3 become over-positive?

Yes. These counts cover gold dev and test together: the 531 scored rows in the four target languages.

| | v2 | v3 |
|---|---|---|
| all errors | 115 | 114 |
| neutral → positive | 16 | **35** |
| positive → neutral | 46 | 25 |
| negative → positive | 4 | 12 |
| predicted positive (gold has 282) | 250 | 298 |
| predicted neutral (gold has 145) | 176 | 139 |

v3 makes about as many mistakes as v2, but in the other direction. v2 was too cautious, and v3 says Positive too easily. The extra neutral → positive errors are mostly in romanised Nepali:

| neutral → positive / positive → neutral | v2 | v3 |
|---|---|---|
| ne_rom | 4 / 8 | 13 / 3 |
| hi_rom | 4 / 11 | 9 / 6 |
| ne_en_mix | 6 / 4 | 8 / 1 |
| en | 2 / 23 | 5 / 15 |

This is why ne_rom macro-F1 falls on test. Of v3's 41 new errors (v2 right, v3 wrong), 23 are neutral → positive and 6 are negative → positive.

**v2's error types, re-checked** (all 566 scored rows, v2's hand-assigned types):

| type | v2 errors | fixed by v3 | still wrong |
|---|---|---|---|
| emoji-carried | 12 | 7 | 5 |
| implicit praise | 23 | 9 | 14 |
| romanised slang / spelling | 11 | 5 | 6 |
| laughter / banter | 9 | 4 | 5 |
| neutral-by-the-guide read as positive | 10 | 1 | 9 |
| implicit negative | 15 | 2 | 13 |
| sarcasm / mockery | 9 | 2 | 7 |
| negative-word trap | 10 | 3 | 7 |
| mixed / comparison | 10 | 4 | 6 |
| non-target language | 21 | 8 | 13 |

Six of v2's categorised errors are no longer errors under the current gold and cleaning. One new v2 error appeared: g233, Neutral → Positive under the emoji spacing, so it is counted as uncategorised.

The changes did what they were aimed at. The emoji tokens work: only 4.8 % of gold emoji occurrences are now [UNK] (it was 100 %), and 83 of 113 distinct gold emojis are known. Emoji-carried and implicit-praise errors are clearly fewer. But the same push towards Positive adds new neutral → positive mistakes. It also does nothing for the guide's "neutral although warm" comments (1 of 10 fixed).

## 4. Recommendation: keep v2 (no switch made)

The rule was fixed before the v3 gold numbers were read (it is in `eval/muril_v2_gold.py`). v3 fails two of its three parts:

- (a) Overall gain: **fails.** v3 is better in only 21 % of resamples on test and 30 % on dev.
- (b) No language clearly drops: **fails.** On test, romanised Nepali drops by 0.11 and the whole CI is below 0.
- (c) Quantization, speed, RAM: passes. Agreement is 99.1 %, speed and RAM are the same as v2.

In plain words: v3 learned to recognise emojis and warm praise, and Hinglish gets a little better. But it now calls too many plain, neutral comments positive, especially in romanised Nepali, where it is clearly worse. Overall it is slightly worse than v2, so the app should stay on v2.

Ideas worth trying in a later v4 (not done):
- The v3 rows are 53 % Positive (the whole trainset is 41 %), and they are written twice. But gold is also 53 % Positive among the scored rows, so the class mix alone does not explain the lean. A likely cause is that warm YouTube comments now weigh more, with the v0.6 rules: prayers, wishes and welcome are Positive.
- A v4 could keep DAPT and the emoji tokens, add the 2,000 rows once (no `--v3-repeat`), and be checked on gold-dev for neutral → positive errors before anything else.
