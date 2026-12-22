# MuRIL v3 with a positive bias (option A, no retraining), 2026-12-22

v3 said Positive too often on gold: neutral → positive errors went from 16 to 35, mostly in Roman Nepali (`muril_v3_vs_v2.md`). Option A tries to fix that without retraining. It subtracts a fixed amount from v3's positive score before the label is picked.

Script: `eval/v3_positive_bias.py`. Data: `v3_positive_bias_2026-12-22.json` (no comment text). The procedure and the switch rule are in the script's docstring. Both were written before any tuned gold number was read.

## 1. Tuning (v3's own validation rows only)

- **Tuning data.** The YouTube rows of v3's held-out validation split: 4,716 rows (college YouTube set 4,521, v3 pool 191, older pool 4). The SemEval tweets and gold were not used.
- **Global bias.** The best value is **−1.40** on the positive logit. It raises the validation score only from 0.808 to 0.810, and the curve is almost flat between −2.0 and 0: every value scores 0.807–0.810.
- **Extra bias for Roman Nepali.** The group was chosen with the server's word-list language guess, since the server has no human language tags. It brought no gain on validation (best extra bias 0), so it was not used.
- **Why the signal is weak.** On validation, v3 is not clearly over-positive: it predicts 2,056 positive against 2,009 true positive. The lean shows up on real gold comments much more than on the validation rows. So validation has little to tune on.

## 2. Tuned v3 vs v2 on gold (both as served)

| | primary [95 % CI] | ne_rom | ne_en_mix | hi_rom | en |
|---|---|---|---|---|---|
| dev v2 (n = 129) | 0.740 [0.628, 0.831] | 0.800 | 0.657 | 0.770 | 0.735 |
| dev v3 | 0.713 | 0.744 | 0.566 | 0.844 | 0.698 |
| dev v3 + bias | 0.740 [0.636, 0.832] | 0.848 | 0.566 | 0.886 | 0.658 |
| test v2 (n = 437) | 0.745 [0.690, 0.786] | 0.737 | 0.793 | 0.683 | 0.768 |
| test v3 | 0.728 | 0.626 | 0.802 | 0.723 | 0.761 |
| test v3 + bias | 0.760 [0.707, 0.805] | 0.676 | 0.855 | 0.743 | 0.767 |

The bias changes 9 dev labels and 27 test labels.

Paired bootstrap, (v3 + bias) − v2 [95 % CI], P(v3 + bias better):

| | dev | test |
|---|---|---|
| primary | −0.001 [−0.082, +0.084], 0.52 | +0.015 [−0.025, +0.055], 0.77 |
| hi_rom | +0.116 [−0.038, +0.319], 0.91 | +0.060 [−0.024, +0.152], 0.92 |
| ne_rom | +0.048 [−0.138, +0.245], 0.67 | −0.061 [−0.173, +0.040], 0.12 |
| ne_en_mix | −0.091 [−0.287, +0.000], 0.00 | +0.062 [+0.011, +0.133], 0.99 |
| en | −0.077 [−0.209, +0.044], 0.10 | −0.001 [−0.049, +0.049], 0.47 |

**Error directions** (gold dev + test, the 531 rows in the four target languages):

| | v2 | v3 | v3 + bias |
|---|---|---|---|
| neutral → positive | 16 | 35 | 24 |
| positive → neutral | 46 | 25 | 33 |
| all errors | 115 | 114 | 108 |
| predicted positive (gold: 282) | 250 | 298 | 272 |
| Roman Nepali: neutral → positive / positive → neutral | 4 / 8 | 13 / 3 | 9 / 5 |

## 3. Result: fails the switch rule

- (a) Clear overall gain: **fails.** Tuned v3 is better on test in only 77 % of resamples (the rule needs 90 %), and on dev it is level (−0.001).
- (b) No language clearly drops: passes. No paired CI is entirely below 0, and Roman Nepali on test is now −0.06 with a CI that crosses 0.
- (c) Speed, RAM and quantization: passes, because the bias costs nothing.
- Hinglish: up on both sets (+0.12 dev, +0.06 test), though not significantly.

In plain words: the bias removes about a third of the extra "positive" mistakes, and tuned v3 ends up a little ahead of v2 on test. But the lead is small and could be luck, and Roman Nepali is still somewhat below v2. The bias was also tuned on data where v3 barely leans positive, so the value −1.4 is not well supported. **Keep v2.** Nothing was switched.

## 4. Next: v4

The v4 run keeps v3's DAPT and emoji tokens and adds the 2,000 new YouTube labels once instead of twice. The Colab steps are in `docs/COLAB_STAGE4.md` under "MuRIL v4". The notebook has a new `DAPT_FROM = '_v3'` setting, so v3's DAPT encoder is reused rather than trained again. v4 will be scored with the same scripts and the same switch rule.
