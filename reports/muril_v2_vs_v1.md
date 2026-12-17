# MuRIL v2 vs v1 (2026-12-18)

v1 is `models/stage4/muril` (the app's default). v2 is `models/stage4/muril_v2`: the same recipe, plus about 8,700 relabelled SemEval-2020 Hinglish tweets. Both are scored as they are served, from `model.w8_a8_e8.onnx`, using the server's code with the current cleaning.

Scripts: `scripts/train/quantize.py`, `scripts/train/quant_check.py --write-meta` and `eval/muril_v2_gold.py`.
Data: `stage4_quant_muril_v2.json` and `muril_v2_vs_v1_2026-12-18.json`.

## 1. Quantization of v2

The same method and selection rule as v1 picked `w8_a8_e8` again, and it is now stored as `serve_file`.

| | v1 w8_a8_e8 | v2 w8_a8_e8 |
|---|---|---|
| agreement with own fp32, quant_check val (4,531 rows) | 99.5 % | 99.5 % * |
| agreement with own fp32, v2's held-out val (5,403 rows) | – | 99.4 % (hi_rom 98.9 %) |
| agreement with own fp32, gold-test | – | 99.3 % |
| val macro-F1, v2 held-out: fp32 → served | – | 0.814 → 0.813 |
| file size | 241 MB | 241 MB |
| s / 2,000 comments, 2 threads (median of 3, interleaved) | 46.5 | 48.2 |
| peak RAM | 742 MB | 742 MB |

\* 3,980 of these 4,531 rows are in v2's training split, because v2's trainset was re-split. That is why the v2 check was repeated on v2's own held-out validation split. Speed and RAM are the same within run-to-run noise, as expected for the same architecture.

## 2. Gold scores (primary = mean macro-F1 over ne_rom, ne_en_mix, hi_rom, en)

| | primary [95 % CI] | ne_rom | ne_en_mix | hi_rom | en |
|---|---|---|---|---|---|
| dev v1 (n = 129) | 0.730 [0.613, 0.829] | 0.800 | 0.677 | 0.639 | 0.803 |
| dev v2 | 0.740 [0.628, 0.831] | 0.800 | 0.657 | 0.770 | 0.735 |
| test v1 (n = 437) | 0.714 [0.659, 0.759] | 0.673 | 0.816 | 0.641 | 0.726 |
| test v2 | 0.738 [0.681, 0.781] | 0.741 | 0.782 | 0.669 | 0.760 |

Paired bootstrap, v2 − v1 [95 % CI], P(v2 better):

| | dev | test |
|---|---|---|
| primary | +0.010 [−0.081, +0.099], 0.59 | +0.024 [−0.020, +0.067], 0.86 |
| hi_rom | +0.131 [−0.032, +0.312], 0.93 | +0.028 [−0.071, +0.130], 0.71 |
| ne_rom | 0.000 (no labels changed) | +0.068 [−0.017, +0.160], 0.95 |
| ne_en_mix | −0.020 [−0.323, +0.282], 0.37 | −0.035 [−0.139, +0.070], 0.26 |
| en | −0.069 [−0.166, +0.007], 0.03 | +0.035 [−0.015, +0.087], 0.91 |

Gold-dev is small: 20–54 comments per language, and v2 changes only 13 dev labels in all. Gold-test is about 3 times larger.

## 3. Recommendation: switch to v2

The rule, fixed before the gold numbers were read: switch only if Hinglish improves and no other language clearly drops (no paired CI entirely below 0).

- **Hinglish improves.** On dev, v2 is better in 93 % of resamples (+0.13), and test points the same way (+0.03).
- **No language clearly drops.** No paired CI is entirely below 0.
- **English.** On dev it looked worse (−0.07): 5 of 54 comments changed, and the CI just touches 0. On the larger test set it is better (+0.035).
- **Nepali-English mix.** It is a little lower on both sets (−0.02, −0.035), but well within noise.
- **Overall.** On test, the overall score goes from 0.714 to 0.738. Speed, RAM and file size are unchanged.

In plain words: v2 is at least as good as v1 and probably a little better, mostly on Hinglish and romanised Nepali, and it costs nothing extra to run. The gains are small and the gold sets are small, so this is "probably better", not "proven better". The one language to keep an eye on is Nepali-English mix.
