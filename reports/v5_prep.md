# v5 data round (no training yet), 2026-12-23

This file gives counts only. Comment text stays in gitignored files under `data/`.

## 1. Old labels brought in line with guide v0.6
The old training rows were labelled before `docs/LABELING_GUIDE.md` v0.6. `scripts/relabel/old_v06.py` looked for keyword matches for each v0.6 rule. It kept only rows whose current label differs from the rule's target. All 282 candidates were then read by hand. A keyword match alone changed nothing.

| rule | candidates read | changed | changes |
|---|---|---|---|
| prayers / wishes for someone's good | 88 | 22 | neutral→positive 17, mixed→positive 5 |
| tie-break: sadness + praise | 55 | 21 | mixed→positive 11, neutral→positive 10 |
| patriotic slogans | 28 | 10 | neutral→positive 9, negative→mixed 1 |
| real-disaster distress | 110 | 3 | neutral→negative 2, positive→neutral 1 |
| welcome to Nepal / our country | 1 | 0 | the one match was sarcastic |
| **total** | **282** | **56** | |

- **Where the changed rows come from:** own relabelling 26, API route 18, SemEval Hinglish 10, hard English 2.
- **How the rules were applied:**
  - Mocking or sarcastic "god bless" / "best of luck" stays negative.
  - Personal grief stays neutral unless it also states affection or praise.
  - A request that carries an explicit patriotic slogan becomes positive.
- **Files:** decisions are in `data/relabel/old_labels_v06.jsonl` (gitignored); the counts are in `reports/old_labels_v06.json`.
- **Gold:** not touched.
- **In the trainset:** 55 of the 56 changes are in the new trainset. The other row is dropped by the builder as a duplicate. The builder applies the changes only with `--old-v06`, so older trainsets rebuild unchanged (checked: the v4 CSV is byte-identical).

## 2. Round 2 labelling (`scripts/data/pool_v5.py`, `reports/pool_v5.json`)
- **Pool:** 106,045 unused YouTube comments from 158 videos.
- **Removed before selection:**
  - repeats: 15,260
  - comments already labelled for v3: 2,000
  - comments the app skips: 9,225
  - gold duplicates or near-duplicates: 76
  - exact copies of training rows: 771
- **Romanized Nepali, 1,500 comments:**
  - selected where v2 and v4 disagree, or where v4 is unsure (top probability below 0.6): disagree 766, unsure 170, both 170
  - least-confident fill: 394
  - 99 videos, at most 60 per video
- **Emoji-only, 300 comments:**
  - 243 different emoji sets, only 11 heart-only, at most 15 per video
  - the app's emoji lexicon would label 42 of them; the other 258 go to the model
- **Labelling:** in-session under guide v0.6, resumable in batches of 100 (`scripts/relabel/self_label.py`, pools `v5` / `v5check`).

| group | n | positive | neutral | negative | mixed (dropped) |
|---|---|---|---|---|---|
| Romanized Nepali pick | 1,500 | 779 | 455 | 248 | 18 |
| emoji-only | 300 | 204 | 87 | 9 | 0 |

- **Language of the 1,500 "Nepali" picks:** the language guess was not always right.

  | language | n |
  |---|---|
  | ne_rom | 1,222 |
  | hi_rom | 136 |
  | en | 102 |
  | ne_en_mix | 27 |
  | other | 10 |
  | ne_dev | 3 |

- **Uncertain labels:** 853 of 1,800 carry the "U" flag. This pool was picked for being hard.
- **Emoji lexicon check:** all 42 comments the lexicon would label got the same label by hand. The lexicon had no disagreements.
- **Second pass:** 150 items, in a new order, with first-pass labels hidden. It was done by the same annotator, so it is a self-consistency check, not a second annotator.
  - sentiment kappa 0.902 (agreement 94 %)
  - language kappa 0.987
  - emoji subset kappa 0.918
  - Nepali subset kappa 0.897
  - The 9 disagreements were mostly neutral vs positive (5 neutral→positive, 2 positive→neutral).
- **Owner spot-check:** 30 items you have not seen before (20 Nepali, 10 emoji-only), none of them from the second-pass sample.
  - File: `data/relabel/v5_spotcheck_items.jsonl`
  - Open it with `venv/bin/python labeling/label_server.py --mode spotcheck --items data/relabel/v5_spotcheck_items.jsonl --out data/relabel/v5_spotcheck_owner.jsonl`
  - Your "wrong" verdicts replace the label when the trainset is rebuilt.
  - **Result (2026-12-23):** 10 of 30 were marked wrong. The backup of your answers before the fix is `data/relabel/v5_spotcheck_owner.backup_20261223.jsonl`.
    - 8 had a sentiment change:
      - 4 became positive (from neutral 2, negative 1, mixed 1)
      - 2 neutral→negative
      - 2 became mixed (dropped from training)
    - 2 were language-only changes (ne_rom→ne_en_mix, ne_rom→ne_dev). 2 of the sentiment changes also changed the language.
    - The emoji-only items had 2 of 10 wrong.
    - One answer (an emoji-only-plus-text Nepali item) was missing from the session. It was added at your request as Positive, ne_rom. That matches the first-pass label, so it counts as correct.
  - **Your decisions under guide v0.7 (2026-12-23, later):** the answers were set to your final decisions. Backup: `data/relabel/v5_spotcheck_owner.backup_20261223b.jsonl`.
    - Now **6 of 30 are wrong**:
      - 1 plea for a person became positive and ne_en_mix.
      - 1 teasing comment became neutral.
      - 1 language-only change to ne_dev.
      - 1 became negative and en.
      - 1 milestone call became neutral.
      - 1 plain-smile emoji-only item became neutral under the v0.7 emoji rule.
    - The other items you had marked wrong now match the first-pass label, so they count as correct.

- **Spot-check 2 (2026-12-23):** 30 unseen items, showing labels after v0.7 (`data/relabel/v5_spotcheck2_items.jsonl`, answers in `v5_spotcheck2_owner.jsonl`).
  - **9 of 30 were marked wrong.** That is above the 4-of-30 bar.
    - 8 had a sentiment change:
      - 4 positive→neutral, 2 of them emoji-only
      - 2 neutral→positive, 1 of them emoji-only
      - 1 neutral→negative
      - 1 negative→neutral
    - 1 was a language-only change (ne_rom→ne_en_mix). 2 of the sentiment changes also changed the language.
    - 6 of the 9 had been flagged unsure (U).
    - By group: 3 of 10 emoji-only items wrong, 6 of 20 Nepali/mixed items wrong.
  - **Your fixes (2026-12-23, later).** Backup of the answers before the fixes: `data/relabel/v5_spotcheck2_owner.backup_20261223.jsonl`.
    - Two "laughter with ❤" emoji items went back to positive: your earlier answers were slips.
    - One language answer went back to ne_rom, because the comment has no English phrase of 2+ words.
    - 🎉 and 🥳 now count as love/praise in the guide and the app lexicon (celebration means approval). So the "laughter with 🎉" item is positive.
    - **Now 6 of 30 are wrong.** All 6 are sentiment changes, 2 of them with a language change too. 5 of the 6 had been flagged unsure.
  - Your answers are applied in the trainset: 12 owner corrections in total over both rounds.

## 2b. Guide v0.7 revision (all training rows)
`scripts/relabel/guide_v07.py` (candidates / next / save / report) → `data/relabel/labels_v07.jsonl`, counts in `reports/labels_v07.json`. Gold was not touched; your spot-checked items were left out.

- **Emoji-only rule:** the app lexicon (`emoji_only_label`) relabels automatically. **41 changed**, all v5 rows: 32 positive→neutral (laughter or smiles only), 2 negative→neutral, 7 neutral→positive.
  - 5 of the 7 neutral→positive came after spot-check 2, when 🎉 and 🥳 were added.
- **Keyword candidates:** 1,360 were read one by one; 367 changed. In total, 408 labels changed.

  | rule | read | changed | direction |
  |---|---|---|---|
  | mockery (😂 with text) | 452 | 200 | negative→neutral (no explicit insult) |
  | milestone / like / subscribe / trending calls | 838 | 154 | 153 positive→neutral, 1 →mixed |
  | plea for a named person | 40 | 10 | neutral→positive |
  | insult words (re-check of v5 Nepali rows for mockery taken as a joke, plus laughter elsewhere) | 30 | 3 | 1 →negative, 1 →neutral, 1 →mixed |

- **By source:**
  - SemEval Hinglish: 170 changed.
  - Old API rows: 86.
  - Old in-session rows: 60.
  - Old hard-English rows: 3.
  - v3 rows: 26.
  - v5 rows: 63 (41 of them from the emoji rule).
- **Kept as before:**
  - Criticism or complaints (prices, quality, "shame") stay negative.
  - Insults and abusive words aimed at someone stay negative.
  - Milestone comments that congratulate, wish, praise or show excitement ("insane", "legend") stay positive.
  - Fan roll-calls and support for a named person stay positive.

## 3. v5 trainset
`venv/bin/python scripts/train/build_trainset.py --semeval --old-v06 --guide-v07 --v3pool --v5pool` writes `data/train/stage4_new_include_semeval_r07_v3_v5_f1.csv`. This replaces the `_r06_` file; do not upload the old one.

- **Label order:** first pass, then the v0.7 revision, then your spot-check answers.
- **Size:** 52,290 train rows and 5,811 val rows. For comparison, v4 had 50,408 and 5,604.
  - It has more SemEval rows than the `_r06_` file. Fewer Hinglish negatives means the Hinglish negative cap drops fewer rows.
- **New rows:** 1,781 v5 rows (the 1,800 minus 19 mixed): 1,601 in train and 180 in val, after spot-check 2 and your fixes.
  - Each appears once in train; nothing is repeated (`v3_repeat` = 1).
  - The v3 rows are also once each, as in v4.
- **Validation split:** it is re-drawn with the same seed, so v5's validation rows are not v4's. Compare v5 and v4 on gold only.
- **Training label mix:**

  | | positive | neutral | negative |
  |---|---|---|---|
  | all | 41 % | 32 % | 27 % |
  | ne_rom (9,049 rows) | 40 % | 29 % | 31 % |

- **New rows by group:** the new rows are more positive (53 %) than the rest.
  - In the emoji group, 59 % are positive (68 % before v0.7).
  - In the Nepali group, 52 % are positive and 16 % negative.
  - v3 showed that extra positive rows can tip the model, so check neutral→positive errors on gold when v5 is scored.
