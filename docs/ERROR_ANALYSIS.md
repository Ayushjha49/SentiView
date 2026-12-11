# Error analysis: Stage-1b ensemble on gold v1 (Stage 2.4)

**Model:** `v1_ensemble` (0.3 × ML + 0.7 × BiLSTM, each with its own cleaner). This is the configuration the app uses.
**Data:** gold v1 (662 items). Scope is the 566 Latin-script rows that are not "mixed". Devanagari rows are discussed separately.
**Source:** `data/gold/preds_v1_ensemble.csv` (item IDs and predictions; gitignored like the text). Metrics: `reports/eval_v1_ensemble_2026-12-11.json`.
Comment text is not reproduced here; examples are cited by gold item ID.

## 1. Where the errors are (all 216 Latin-script errors)

| Gold → predicted | Count | Share |
|---|---|---|
| positive → neutral | 75 | 35% |
| neutral → negative | 47 | 22% |
| negative → neutral | 32 | 15% |
| positive → negative | 30 | 14% |
| neutral → positive | 25 | 12% |
| negative → positive | 7 | 3% |

Precision and recall by class (Latin-script rows, n = 566):
- **Positive:** precision 0.86, recall 0.66.
- **Neutral:** precision 0.43, recall 0.53.
- **Negative:** precision 0.46, recall 0.63.

The model is too cautious about positive comments and too quick to call neutral comments negative.
Language groups:

| Group | n | Accuracy | Macro-F1 |
|---|---|---|---|
| ne_en_mix | 93 | 0.753 | 0.633 |
| en | 235 | 0.655 | 0.594 |
| ne_rom | 93 | 0.624 | 0.603 |
| hi_rom | 110 | 0.536 | 0.538 |
| other | 35 | 0.257 | 0.297 |

## 2. Categorised sample (80 errors, random, seed 0)

Each error has one primary category. The sample's confusion cells are close to the full distribution above.

| # | Category | n | Typical direction | Item IDs |
|---|---|---|---|---|
| 1 | **Implicit praise**: approval without sentiment words (comparisons, "you are a gift to…", "always hit the mark", welcome, wishes) | 18 | pos → neu | g001 g032 g060 g125 g148 g158 g171 g197 g209 g347 g366 g399 g426 g460 g524 g527 g623 g627 |
| 2 | **Negative-keyword trap**: negative words inside a neutral or positive comment ("worst tier list" as a joke, "can't go back" to another phone, "criticize", "hate… but like brothers", long-time-user remarks) | 11 | neu/pos → neg | g009 g053 g070 g096 g192 g230 g256 g355 g487 g493 g500 |
| 3 | **Implicit negative**: criticism, boycott calls, threats or complaints without strong negative words | 11 | neg → neu | g062 g071 g097 g202 g207 g212 g342 g480 g556 g577 g578 |
| 4 | **Definition mismatch (strict positive rule)**: gold neutral under guide rule 7 (religious phrase, joke, request, greeting, suggestion), model says positive | 8 | neu → pos | g069 g136 g167 g300 g407 g494 g633 g642 |
| 5 | **Romanized vocabulary**: Nepali/Hindi sentiment words or slang the models do not know ("babal", "suvakamana", "dar lagdo", "op"), or politeness particles read as negative | 8 | mixed | g196 g211 g215 g301 g395 g398 g464 g647 |
| 6 | **Laughter / joke read as negative**: 😂-heavy banter or quoted jokes in Hinglish | 7 | neu → neg | g077 g090 g208 g229 g285 g413 g588 |
| 7 | **Emoji lost in cleaning**: affection carried mainly by ❤ or 😢 (see §3) | 6 | pos → neg/neu | g050 g100 g354 g364 g375 g401 |
| 8 | **Non-target language** (Spanish, Portuguese) | 5 | pos → neu/neg | g261 g530 g539 g551 g559 |
| 9 | **Sarcasm / complex negative** ("love-story movies" used as an insult, moralising, argument) | 3 | neg → pos | g149 g161 g329 |
| 10 | **Label ambiguity**: gold label debatable (both annotators flagged it unsure) | 3 | — | g242 g271 g450 |
| | **Total** | **80** | | |

The task list asked for negation as a category. In this sample, no error was primarily a missed negation. The Stage-1b fix that keeps *xaina/chaina* (MC-02) means negation tokens now reach the ML model. Negation shows up only inside category 2, where a negative word does not make the comment negative.

## 3. Finding: bare ❤ and 😢 are deleted before the models see them

`TextCleaner._emoji_map` maps `❤️` (U+2764 + U+FE0F) to " love ". YouTube mostly sends the bare heart `❤` (U+2764), which is not in the map, so the punctuation step removes it. 😢 is not in the map either.
- 134 of 662 gold comments contain a bare ❤.
- 25 contain the ❤️ form.

For example, three positive comments that are just a name or a phone model followed by ❤❤❤ (g354, g364, g375) clean to the name alone. The model then predicts negative.

The training CSV contains no emoji at all; it was cleaned before it reached this repo. So adding the missing forms to the map changes only inference, with no train/test mismatch.
- It is a candidate fix for Stage 3 or 4.
- Measure it on a held-out split before claiming any gain. The gold set is the test set, so tuning on it would leak.

## 4. Definition mismatch, quantified

Guide rule 7 is stricter than the training labels (see DATA_CARD, "strict positive rule").
- An upper bound on its effect: treat every gold-neutral / predicted-positive error (25 of 216) as correct. The primary metric then rises from **0.592 to 0.651**.
- So at most about 0.06 of the gap comes from the label definition rather than model errors. In the sample, 8 of the 9 neutral → positive errors were this kind (category 4).
- The rest of the gap (about 0.35 below a perfect score) is real model error. It is dominated by categories 1–3: implicit praise, keyword traps and implicit criticism.

## 5. Devanagari and "other"

- **Devanagari (ne_dev 62, hi_dev 26 scored):** the app skips 67% of these rows as `devanagari`, so the user sees no prediction for them.
  - On the model output for all of them, macro-F1 is 0.35. Nearly every row is predicted positive, because the cleaner deletes the Devanagari letters and leaves only emoji words or stray Latin tokens.
  - Supporting Devanagari needs a model trained on it; that is outside the Stage 3 relabelling.
- **Other languages (35):** accuracy 0.26. These languages are outside the training data, so this is expected. The group is reported, but it is not part of the primary metric.

## 6. Implications for Stage 3+

1. Errors cluster in implicit sentiment, not in noisy tokens. Relabelling the training data with the strict rule (Stage 3) fixes at most the definition share of about 0.06 primary F1. A large gain needs a model that reads context, such as a multilingual transformer; that is a later stage.
2. Romanized Hindi is the weakest primary group (macro-F1 0.54): joke/banter → negative, and complaints → neutral. Its training share should be checked in Stage 3.
3. The emoji-map fix (§3) is cheap, inference-only and independent of retraining. Measure it on a non-gold split first.
4. The bootstrap CIs are about ±0.05. On this gold set, differences between configurations smaller than about 0.05 are not distinguishable.
