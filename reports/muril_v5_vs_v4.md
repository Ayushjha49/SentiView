# MuRIL v5 vs v4 (and v2), 2026-12-23

v5 is `models/stage4/muril_v5`. It uses v4's setup (v3 DAPT encoder with emoji tokens, new YouTube rows once) with two data changes: all training rows follow guide v0.7, and 1,781 new rows were added (Roman Nepali where v4 was unsure, plus emoji-only comments). Trainset: `stage4_new_include_semeval_r07_v3_v5_f1.csv`, 52,290 train / 5,811 val.

All models are scored as served (`model.w8_a8_e8.onnx`), through the server's code, with the current cleaning and the current gold. The gold has no emoji-only comments, so the emoji lexicon does not affect any gold score.

Scripts:
- `scripts/train/quantize.py models/stage4/muril_v5 --variants w8_a8_e8` and `quant_check.py --write-meta`;
- `eval/muril_v2_gold.py --old muril_v4|muril_v2 --new muril_v5 --new-val data/train/stage4_new_include_semeval_r07_v3_v5_f1.csv --rule v3`;
- `eval/error_analysis_v2.py --compare muril_v5`.
- BTS video: a one-off script that fetches once and runs `SentimentPredictor.analyze_video` for each model.

Data (no comment text): `stage4_quant_muril_v5.json`, `muril_v5_vs_v4_2026-12-23.json`, `muril_v5_vs_v2_2026-12-23.json`, `error_analysis_muril_v5_vs_v2_2026-12-23.json` and `bts_l_V9CAtCDRI_v4_v5_2026-12-23.json`.

## 1. Quantization

The same rule picked `w8_a8_e8`, and it is now `serve_file` in `models/stage4/muril_v5/onnx_meta.json`. There was no `model.int8.onnx` to delete.

| | v5 w8_a8_e8 |
|---|---|
| agreement with fp32, v5's own held-out val (5,811 rows) | 99.3 % (en 99.5, ne_rom 98.8, ne_en_mix 99.8, hi_rom 98.8) |
| val macro-F1, fp32 → served | 0.810 → 0.810 |
| agreement with fp32, gold dev / test | 100 % / 99.3 % |
| s / 2,000 comments, 2 threads (median of 3, interleaved with v4) | 114.3 (v4 122.8) |
| peak RAM | 743 MB (v4 759 MB) |
| file size | 241 MB |

The Mac was heavily loaded during this run (load average about 12 from other programs), so the runs ranged from 88 to 127 s. Treat the absolute times as unreliable. v4 and v5 came out the same within noise, as expected for the same architecture. quant_check's own run gave 74.8 s / 2,000 and 99.5 % agreement. Its val F1 of 0.92 is not meaningful, because that split is mostly in v5's training data.

## 2. Gold scores (primary = mean macro-F1 over ne_rom, ne_en_mix, hi_rom, en)

| | primary [95 % CI] | ne_rom | ne_en_mix | hi_rom | en |
|---|---|---|---|---|---|
| dev v2 (n = 129) | 0.740 [0.628, 0.831] | 0.800 | 0.657 | 0.770 | 0.735 |
| dev v4 | 0.756 [0.644, 0.847] | 0.732 | 0.677 | 0.883 | 0.730 |
| dev v5 | 0.722 [0.614, 0.810] | 0.781 | 0.566 | 0.840 | 0.700 |
| test v2 (n = 437) | 0.745 [0.690, 0.786] | 0.737 | 0.793 | 0.683 | 0.768 |
| test v4 | 0.769 [0.715, 0.816] | 0.677 | 0.841 | 0.768 | 0.791 |
| test v5 | 0.746 [0.687, 0.789] | 0.704 | 0.817 | 0.674 | 0.789 |

Paired bootstrap, v5 − v4 [95 % CI], P(v5 better):

| | dev | test |
|---|---|---|
| primary | −0.034 [−0.127, +0.045], 0.22 | −0.023 [−0.064, +0.015], 0.11 |
| hi_rom | −0.042 [−0.146, +0.000], 0.00 | **−0.094 [−0.171, −0.033], 0.00** |
| ne_rom | +0.049 [−0.183, +0.301], 0.60 | +0.027 [−0.065, +0.122], 0.71 |
| ne_en_mix | −0.111 [−0.367, +0.000], 0.00 | −0.024 [−0.112, +0.050], 0.27 |
| en | −0.030 [−0.121, +0.061], 0.26 | −0.002 [−0.051, +0.044], 0.47 |

Overall, v5 − v2: dev −0.019 (P 0.35), test **+0.001** [−0.045, +0.046] (P 0.49). v5 is level with v2 and below v4.

The new rows were aimed at Roman Nepali. That language does move up against v4 (+0.03 test, +0.05 dev), but the gain is not significant. It is still below v2 on test (−0.033). Hinglish loses almost all of v4's gain: on test it drops 0.094 against v4, with the whole CI below 0.

## 3. Error directions (gold dev + test, 531 rows in the four target languages)

| | v2 | v4 | v5 |
|---|---|---|---|
| neutral → positive | 16 | 29 | 32 |
| positive → neutral | 46 | 20 | 23 |
| negative → positive | 4 | 11 | 7 |
| all errors | 115 | **98** | 109 |
| predicted positive (gold: 282) | 250 | 297 | 292 |
| ne_rom: n→p / p→n / all errors | 4 / 8 / 22 | 9 / 3 / 25 | 10 / 3 / 23 |
| hi_rom | 4 / 11 / 33 | 8 / 4 / 23 | 9 / 5 / 32 |
| ne_en_mix | 6 / 4 / 14 | 6 / 2 / 11 | 7 / 0 / 12 |
| en | 2 / 23 / 46 | 6 / 11 / 39 | 6 / 15 / 42 |

v5 leans towards Positive about as much as v4 does. It is not less over-positive, and on Hinglish it gives back most of v4's error reduction (23 → 32).

On v2's hand-typed errors (fixed out of v2's count):

| error type | v4 | v5 |
|---|---|---|
| emoji-carried (12) | 10 | 9 |
| implicit praise (23) | 11 | 11 |
| romanised slang (11) | 7 | 5 |
| laughter / banter (9) | 4 | 3 |
| sarcasm / mockery (9) | 1 | 1 |

v5 adds 40 new errors against v2 (v4 added 34): 18 neutral → positive, 14 in Hinglish and 10 in Roman Nepali. It fixes nothing that v4 did not already fix.

## 4. BTS fan video (l_V9CAtCDRI)

500 comments were fetched once (relevance order) and the same comments were run through each model. 481 were analysed and 19 were skipped (15 empty, 1 Devanagari, 3 with no usable text). 341 of the 481 are emoji-only and are labelled by the lexicon, the same for both models. That is more than on 2026-12-22, because 🎉 🥳 now count as positive and the comment set has changed.

| | verdict | positive | neutral | negative |
|---|---|---|---|---|
| v4 | positive (clear, margin 90.6 pp) | 457 | 21 | 3 |
| v5 | positive (clear, margin 94.2 pp) | 466 | 13 | 2 |

v5 changes 10 labels: 9 neutral → positive and 1 negative → neutral. The verdict is the same.

## 5. Recommendation: keep v4 (no switch made)

The switch rule (`--rule v3`, fixed before any v3, v4 or v5 numbers were read), applied to v5 vs v4:
- (a) Clear overall gain: **fails.** Test P(v5 better) is 0.11 against the 0.9 needed, and dev points the other way (−0.034).
- (b) No language clearly drops: **fails.** Hinglish on test is −0.094, with the whole CI below 0.
- (c) Quantization, speed, RAM: passes. Agreement is 99.3 %, and speed and RAM are the same as v4.

In plain words, v5 is a step back from v4:
- It makes 109 mistakes on gold against v4's 98.
- It loses most of v4's Hinglish gain.
- Its small Roman Nepali gain (the reason for this round) is not significant, and it is still below v2 there.
- On the BTS video it agrees with v4. Most of those comments are emoji-only and are handled by the lexicon, so this video says little about the model itself.

Keep v4 as the default. v5 stays in `models/stage4/muril_v5` for reference. Nothing has been switched.
