# MuRIL v4 vs v2 (and v3), 2026-12-22

v4 is `models/stage4/muril_v4`. It is v3's setup with one change: the 2,000 new YouTube labels appear once in training, not twice. That gives 50,408 train rows. It starts from v3's DAPT encoder, which already has the 150 emoji tokens. The validation rows are the same 5,604 as v3.

All models are scored as served (`model.w8_a8_e8.onnx`), using the server's code, the current cleaning and the current gold.

Scripts:
- `scripts/train/quantize.py` and `quant_check.py --write-meta`;
- `eval/muril_v2_gold.py --old muril_v2|muril_v3 --new muril_v4 --new-val data/train/stage4_new_include_semeval_v3_f1.csv --rule v3`;
- `eval/v3_positive_bias.py --model muril_v4 --val …`;
- `eval/error_analysis_v2.py --compare muril_v4`.

Data (no comment text): `stage4_quant_muril_v4.json`, `muril_v4_vs_v2_2026-12-22.json`, `muril_v4_vs_v3_2026-12-22.json`, `v4_positive_bias_2026-12-22.json` and `error_analysis_muril_v4_vs_v2_2026-12-22.json`.

## 1. Quantization

The same rule picked `w8_a8_e8`. It is now `serve_file` in `models/stage4/muril_v4/onnx_meta.json`.

| | v4 w8_a8_e8 |
|---|---|
| agreement with fp32, v4's own held-out val (5,604 rows) | 99.3 % (en 99.4, ne_rom 99.3, ne_en_mix 99.8, hi_rom 98.9) |
| val macro-F1, fp32 → served | 0.815 → 0.816 |
| agreement with fp32, gold dev / test | 99.2 % / 99.8 % |
| s / 2,000 comments, 2 threads (median of 3, interleaved with v2) | 54.6 (v2 57.3) |
| peak RAM | 743 MB (v2 742 MB) |
| file size | 241 MB |

The Mac was busy during this benchmark: the runs ranged from 44 to 106 s. v4 and v2 still came out the same within noise, as expected for the same architecture. quant_check's own run gave 48.2 s / 2,000. Its val F1 of 0.92 is not meaningful, because that split is mostly in v4's training data.

## 2. Gold scores (primary = mean macro-F1 over ne_rom, ne_en_mix, hi_rom, en)

| | primary [95 % CI] | ne_rom | ne_en_mix | hi_rom | en |
|---|---|---|---|---|---|
| dev v2 (n = 129) | 0.740 [0.628, 0.831] | 0.800 | 0.657 | 0.770 | 0.735 |
| dev v3 | 0.713 [0.600, 0.808] | 0.744 | 0.566 | 0.844 | 0.698 |
| dev v4 | 0.756 [0.644, 0.847] | 0.732 | 0.677 | 0.883 | 0.730 |
| test v2 (n = 437) | 0.745 [0.690, 0.786] | 0.737 | 0.793 | 0.683 | 0.768 |
| test v3 | 0.728 [0.674, 0.777] | 0.626 | 0.802 | 0.723 | 0.761 |
| test v4 | 0.769 [0.715, 0.816] | 0.677 | 0.841 | 0.768 | 0.791 |

Paired bootstrap [95 % CI], P(v4 better):

| | v4 − v2, dev | v4 − v2, test | v4 − v3, dev | v4 − v3, test |
|---|---|---|---|---|
| primary | +0.015 [−0.087, +0.121], 0.63 | +0.024 [−0.020, +0.066], **0.87** | +0.042, 0.86 | **+0.041 [+0.005, +0.079], 0.99** |
| hi_rom | +0.112, 0.88 | +0.085 [−0.008, +0.184], 0.96 | +0.038, 0.63 | +0.045, 0.91 |
| ne_rom | −0.068 [−0.248, +0.084], 0.18 | −0.061 [−0.169, +0.042], 0.13 | −0.012, 0.35 | +0.051, 0.89 |
| ne_en_mix | +0.020, 0.51 | +0.048 [−0.012, +0.120], 0.92 | +0.111, 0.66 | +0.039, 0.82 |
| en | −0.005, 0.47 | +0.023 [−0.038, +0.080], 0.77 | +0.032, 0.68 | +0.030, 0.89 |

v4 is clearly better than v3 on test: the overall CI is above 0, and all four languages move up. So writing the new rows twice was what hurt v3.

## 3. Error directions (gold dev + test, 531 rows in the four target languages)

| | v2 | v3 | v4 |
|---|---|---|---|
| neutral → positive | 16 | 35 | 29 |
| positive → neutral | 46 | 25 | 20 |
| negative → positive | 4 | 12 | 11 |
| all errors | 115 | 114 | **98** |
| predicted positive (gold: 282) | 250 | 298 | 297 |
| ne_rom: neutral → positive / positive → neutral | 4 / 8 | 13 / 3 | 9 / 3 |
| hi_rom | 4 / 11 | 9 / 6 | 8 / 4 |
| ne_en_mix | 6 / 4 | 8 / 1 | 6 / 2 |
| en | 2 / 23 | 5 / 15 | 6 / 11 |

v4 makes the fewest errors of the three. It still leans a little towards Positive (297 predicted against 282 true), but less than v3 on neutral comments. On v2's hand-typed errors, v4 fixes:

| error type | fixed by v4 | v3, for comparison |
|---|---|---|
| emoji-carried | 10 of 12 | 7 |
| romanised slang | 7 of 11 | 5 |
| implicit praise | 11 of 23 | 9 |
| laughter / banter | 4 of 9 | 4 |

It adds 34 new errors (v3 added 41), 18 of them neutral → positive.

## 4. Positive bias on v4 (option A again)

Tuned only on v4's own YouTube validation rows (4,716), as for v3:
- The best bias is **+0.15**, which makes v4 slightly *more* positive. The curve is flat: every value from −1 to +0.5 scores 0.803–0.808.
- The extra bias for Roman Nepali gave no gain on validation, so it was not used.

On gold the bias changes 1 dev label and 3 test labels. Test overall moves from 0.769 to 0.768, and v4 + bias vs v2 is +0.022 with P 0.85. It fails the rule in the same way as plain v4. The bias adds nothing, so it should not be used.

## 5. Recommendation: by the rule, keep v2 for now (no switch made)

The switch rule was fixed before any v3 or v4 numbers were read.
- (a) Clear overall gain: **just misses.** Test P(v4 better) is 0.87 against the 0.9 needed; dev points the same way (+0.015).
- (b) No language clearly drops: passes. No paired CI is entirely below 0.
- (c) Quantization, speed, RAM: passes. Agreement is 99.3 %, and speed and RAM are the same as v2.

In plain words, v4 is the best model so far:
- It makes 98 mistakes on gold against v2's 115.
- It is better on Hinglish (+0.09 test, +0.11 dev), Nepali-English mix and English.
- It reads emojis and romanised slang much better.
- It is clearly better than v3.

Two things hold it back. Its overall lead over v2 is still small enough that it could partly be luck. And Roman Nepali is a little lower than v2 on both sets (−0.06 to −0.07, not significant, about 70–90 comments per set).

So the strict answer is to keep v2. If you are happy with "probably better, with Roman Nepali to watch", plain v4 (without the bias) is the one to switch to. That would be the same kind of call as the v1 → v2 switch, which had test P 0.86. That choice is yours; nothing has been switched.
