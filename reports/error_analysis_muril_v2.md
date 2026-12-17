# Error analysis: MuRIL v2 (served file) on gold-dev + gold-test (2026-12-18)

**Model:** `models/stage4/muril_v2`, `model.w8_a8_e8.onnx` (the app's default). No retraining was done.

**Scope:** gold-dev + gold-test, 566 Latin-script comments that are not "mixed". "other" (Spanish, Portuguese, Punjabi) is listed but is not part of the primary metric.

**Scripts:**
- `eval/error_analysis_v2.py` → `error_analysis_muril_v2_2026-12-18.json` (counts, item IDs, emoji tables).
- `eval/v2_serving_tweaks.py` (the two no-retraining tests in §3).

Comment text is not reproduced here, because the gold text is not published. Examples are cited by gold item ID. Each error has **one** main type, assigned by reading all 141 errors.

## 1. Where the errors are

141 errors in 566 comments, which is 75 % correct.

| Language | Errors / scored | Error rate |
|---|---|---|
| en | 48 / 235 | 20 % |
| ne_rom | 22 / 93 | 24 % |
| ne_en_mix | 15 / 93 | 16 % |
| hi_rom | 34 / 110 | 31 % |
| other (not a target language) | 22 / 35 | 63 % |

Direction of the errors (gold → predicted):

| Gold → predicted | Count | Share |
|---|---|---|
| positive → neutral | 63 | 45 % |
| neutral → negative | 22 | |
| negative → neutral | 22 | |
| neutral → positive | 18 | |
| positive → negative | 12 | |
| negative → positive | 4 | |

The model is still too cautious about positive comments, as v1 and the old app were.

## 2. Error types

| Type | n | en | ne_rom | ne_en_mix | hi_rom | other | Main direction | Item IDs |
|---|---|---|---|---|---|---|---|---|
| **Implicit praise:** approval, nostalgia, wishes, welcome, "on loop", "new subscriber" with no plain sentiment word | 25 | 11 | 3 | 3 | 8 | – | pos → neu (24) | g025 g050 g056 g081 g089 g101 g116 g127 g151 g158 g160 g162 g168 g174 g183 g230 g260 g331 g370 g388 g415 g460 g482 g527 g623 |
| **Not a target language** | 22 | – | – | – | – | 22 | pos → neu/neg | g061 g068 g075 g084 g240 g261 g308 g318 g503 g505 g506 g510 g530 g532 g546 g549 g551 g559 g566 g573 g575 g593 |
| **Implicit negative:** criticism, complaint, boycott call, threat with no strong negative word | 15 | 8 | 1 | 3 | 3 | – | neg → neu (14) | g092 g093 g114 g121 g161 g202 g225 g241 g315 g329 g377 g445 g480 g528 g556 |
| **Romanized slang / spelling:** "babal", "op", "ek no", "dar lagdo", "hawa", "mankhusi", "hajir", misspellings | 13 | – | 8 | 2 | 3 | – | pos → neu (8) | g006 g030 g049 g142 g196 g211 g212 g255 g269 g294 g395 g434 g522 |
| **Emoji-carried positive:** the sentiment is mainly ❤ or other emojis | 12 | 10 | 1 | – | 1 | – | pos → neu (12) | g148 g155 g197 g199 g343 g375 g418 g453 g467 g475 g524 g592 |
| **Negative-word trap:** "underrated", "criticize", "only", "dislike", "aaudaina" in a neutral or positive comment | 10 | 4 | 3 | 1 | 2 | – | neu → neg (8) | g029 g058 g086 g096 g126 g135 g217 g246 g281 g570 |
| **Neutral-vs-positive rule:** gold neutral by the guide (request, greeting, "love from \<place\>", suggestion), but warm words or ❤ | 10 | 1 | 1 | 6 | 2 | – | neu → pos (10) | g043 g238 g600 g601 g633 g637 g641 g642 g654 g660 |
| **Mixed / comparison:** the gold label follows the overall stance | 10 | 5 | 1 | – | 4 | – | pos → neu (5) | g001 g357 g416 g426 g451 g452 g463 g493 g520 g569 |
| **Sarcasm, mockery, gloating** (e.g. happy about dislikes) | 9 | 7 | – | – | 2 | – | neg → neu (6), neg → pos (3) | g046 g062 g239 g278 g349 g431 g466 g485 g561 |
| **Laughter / banter** (😂 🤣 hahaha) read as negative | 9 | 1 | 1 | – | 7 | – | neu → neg (7) | g090 g167 g189 g268 g285 g309 g323 g410 g414 |
| **Gold label debatable** (both annotators unsure) | 6 | 1 | 3 | – | 2 | – | – | g232 g242 g271 g283 g468 g555 |

Surface features cut across these types:

| Feature | Errors / scored | Error rate | Error rate without |
|---|---|---|---|
| very short (≤ 3 words) | 11 / 38 | 29 % | 25 % |
| long (≥ 40 words) | 11 / 49 | 22 % | 25 % |
| emoji-only | 0 / 0 | – | – |
| emoji-heavy (≥ 3 emojis) | 24 / 113 | 21 % | 26 % |
| emoji glued to a word | 23 / 115 | 20 % | 26 % |

Length and emoji count on their own do **not** predict errors. The errors come from *what* is said (the types above), not from how long the comment is.

## 3. Emoji check (v2 tokenizer)

**Result:** the MuRIL vocabulary (197,258 entries) contains **no emoji at all**. Every emoji becomes `[UNK]`, and a run such as ❤❤❤ collapses into a single `[UNK]`.

The tokenizer does not split an emoji off the word it is attached to, so that **whole word** becomes `[UNK]`. For example, "babal❤" loses "babal" ("awesome"), and "vlog❤" loses "vlog".

| | Gold (662) | v2 trainset (54,045) |
|---|---|---|
| comments with an emoji | 335 (51 %) | 1,650 (3 %; 1,630 of them SemEval tweets, 0 from the original YouTube rows) |
| emoji occurrences | 1,036 | 4,862 |
| emoji occurrences that become `[UNK]` | **100 %** | **100 %** |
| comments that lose a real word to a glued emoji | 129 (19 %) | 137 (0.3 %) |

The original 45,249 YouTube training rows were stored as lowercase ASCII with emojis removed (`docs/DATA_CARD.md`, DA-04). So v2 learned from text with no emojis but is served on text where half the comments have them.

**Top 20 emojis:** none is known to the tokenizer.

| Gold | Count | Known | Trainset | Count | Known |
|---|---|---|---|---|---|
| ❤ | 304 | no | 😂 | 1,032 | no |
| 🎉 | 113 | no | 🙏 | 301 | no |
| 😂 | 94 | no | 🤣 | 265 | no |
| 😠 | 44 | no | ❤ | 211 | no |
| 🇳🇵 | 41 | no | 😍 | 175 | no |
| 😊 | 37 | no | 😭 | 152 | no |
| 🙏 | 35 | no | 😘 | 110 | no |
| 😍 | 20 | no | 😊 | 87 | no |
| 😅 | 19 | no | 🌹 | 86 | no |
| 😢 | 19 | no | 🇮🇳 | 73 | no |
| 🤣 | 18 | no | 😁 | 63 | no |
| 😭 | 17 | no | 💕 | 60 | no |
| 😡 | 17 | no | ✌ | 59 | no |
| 😮 | 12 | no | 😜 | 59 | no |
| 👍 | 12 | no | 🎂 | 59 | no |
| ♥ | 9 | no | 👏 | 54 | no |
| 👏 | 8 | no | 👍 | 49 | no |
| ☺ | 8 | no | 😆 | 48 | no |
| 🧐 | 8 | no | 💐 | 41 | no |
| 🤘 | 7 | no | 😎 | 40 | no |

### Tweaks that need no retraining (`eval/v2_serving_tweaks.py`)

All rows are paired bootstrap against v2 as it is served now.

| Tweak | gold-dev | gold-test |
|---|---|---|
| Spaces around emojis, so glued words come back | +0.000 (1 label changed) | +0.007 [−0.005, +0.019] (6 changed) |
| Spaces, plus common emojis turned into words (❤ → love, 😂 → haha, …) | −0.050 [−0.126, +0.016] | −0.009 [−0.050, +0.030]; ne_en_mix −0.041 |
| Shift toward positive (b = +0.5 on log p(positive), tuned on v2's YouTube val rows) | −0.028 [−0.078, 0.000] | −0.008 [−0.024, +0.003] |

None of the tweaks helps. Emoji words without retraining hurt: by the guide, "love from \<place\>", greetings and laughter-only banter are neutral, so an emoji is not a reliable label on its own, and the model has never learned what each emoji means in context.

## 4. Recommendations

Constraints: the app stays at MuRIL-base speed, training uses free Colab T4 only, and there is no paid labelling.

1. **Label about 1,500–2,000 real YouTube comments from the unlabelled pool, aimed at the biggest error types, then retrain on a T4.**
   - **Free path:** owner and in-session labelling, as was done for the SemEval tweets.
   - **The pool is unused:** `pool_texts()` has 10,393 real comments (5,419 with emojis), and only 59 of them are in the trainset.
   - **How to choose comments:** pick ones where v2 is unsure (top probability < 0.6) or where v1 and v2 disagree.
   - **Language mix:** weight the sample toward hi_rom and ne_rom.
   - **What to cover:** these comments contain the forms the model gets wrong: implicit praise, "love from \<place\>" and requests, laughter banter, Romanized slang, and complaints without strong words.
   - **Why it should help:** these types together cover about 80 of the 119 target-language errors. The training data today has almost none of them in real YouTube form.
   - **Cost:** model size and speed are unchanged.
2. **Teach the model emojis, as part of the retrain in step 1.**
   - **Keep emojis** in the new training rows.
   - **Put spaces around emojis** at training and serving time, using the same cleaning function for both.
   - **Add the ~150 most common emojis as new tokens** to the MuRIL tokenizer (`add_tokens`, then `resize_token_embeddings`). That adds about 115 k parameters out of 237 M, so speed and RAM don't change.
   - **Why:** this fixes the 100 % `[UNK]` rate and the 19 % of gold comments that lose a word to a glued emoji. It mainly targets the 12 emoji-carried errors and the laughter and neutral-rule errors.
   - It only works together with step 1, because the 45 k old rows have no emojis to learn from.
3. **Flag non-target languages instead of guessing** (cheap, no retraining).
   - **What it fixes:** 22 of the 141 errors (63 % error rate) are Spanish or Portuguese comments that the model labels mostly as neutral or negative, while they are mostly positive.
   - **The fix:** a small Latin-script language check, such as a stop-word list for es/pt, that marks them "unsupported" and leaves them out of the summary, as is already done for Devanagari.
   - **Effect on metrics:** this does not change the primary metric, but it removes about 16 % of the wrong labels users see.

Not recommended for now: emoji-to-word mapping or a class bias at serving time (both measured above, no gain), ensembling v1 + v2 (doubles the time), and a bigger model (too slow).
