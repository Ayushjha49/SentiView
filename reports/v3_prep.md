# MuRIL v3 preparation (Dec 2026)

Data and code changes for the next fine-tune. No model was trained here. Gold item IDs only, no comment text.

## 0. Casing (no retraining)
- The hypothesis was that the old YouTube training rows are lowercase while served text keeps capitals. That is not the case: the server already lowercases. `OnnxSentimentModel.proba` calls `normalise()` = `clean().lower()`, and `build_trainset.py` uses the same function.
- Lowercasing gold before scoring (537 of 662 gold comments contain capitals) changed 0 labels; the largest probability change was 0.0. The paired difference is therefore exactly 0 on dev and on test.
- 0 trainset rows contain capitals.
- **Rule for v3:** keep one rule. Everything goes through `backend/src/onnx_model.normalise` (clean, then lowercase), both for training and for serving. No change is needed.

## 1. Raw copies of the old YouTube rows with emojis
None were found. Nothing changed.
- `data/raw/` contains only `.gitkeep`.
- `data/processed/comments_cleaned.csv` (125,519 rows) is lowercase ASCII.
- The git history never held the data, only gold labels and splits, plus the synthetic flags.
- Three older CSVs in the owner's Downloads folder (4,989, 20,006 and 63,711 rows) contain almost no emojis. Of their rows that match training rows (433, 475 and 6,685), 2 have an emoji.
- The original data came from a college team project (docs/DATA_CARD.md), so there is nothing to restore.

## 2. 2,000 new labelled YouTube comments (`scripts/data/pool_v3.py`)
- **Source:** 50 new videos (`scripts/data/videos_v3.json`). No video or channel overlaps with gold. They were found with about 2,525 search quota units, and 14,943 comments were fetched.
- **Filtering:**
  - dropped Devanagari and other non-Latin scripts, spam and empty comments: 1,897
  - dropped exact and near duplicates of gold comments: 37
  - dropped comments that exactly match a training row: 13
  - dropped repeats: 1,212
  - eligible after filtering: 11,784
- **Selection:**
  - Candidates are comments where v2 was unsure (top probability < 0.6) or where v1 and v2 disagreed. Quotas by guessed language: hi_rom 700, ne_rom 500, ne_en_mix 300, en 350, unknown 150. Each quota was filled with the least-confident other comments when candidates ran out. At most 90 comments come from one video.
  - Selected by reason: disagree 616, unsure 367, both 325, least-confident fill 692.
- **Labels (guide v0.5, emojis kept):**
  - by sentiment: pos 936, neu 689, neg 335, mixed 37, skip 3
  - by language: en 723, hi_rom 720, ne_rom 453, ne_en_mix 49, ne_dev 23, other 22, hi_dev 10
  - flags: 420 marked unsure (U), 9 marked sarcasm (X)
  - The language guesser was often wrong: it agreed with the labelled language on 67 % of comments. Many comments guessed as ne_en_mix are English or plain Roman Nepali.
- **Second pass on 200 random rows** (new order, first-pass labels hidden):
  - sentiment κ 0.87 (91.5 % agreement); language κ 0.97
  - by language: en 0.79 (n 64), hi_rom 0.88 (n 79), ne_rom 0.93 (n 48)
  - Disagreements are mostly neutral → positive (9 of 17).
  - Both passes were done by the same annotator, so this is a self-consistency check, not agreement between two people.
- **Owner spot-check:** 30 items are in `data/relabel/v3_spotcheck_items.jsonl`. Open them with
  `venv/bin/python labeling/label_server.py --mode spotcheck --items data/relabel/v3_spotcheck_items.jsonl --out data/relabel/v3_spotcheck_owner.jsonl`.
  Then `scripts/data/pool_v3.py report` adds the results.
- Numbers: `reports/pool_v3.json`.

## 3. Emojis
- **Cleaning:** the shared `clean()` now puts spaces around emojis. Before, an emoji glued to a word turned the whole word into `[UNK]`. Skin tones, variation selectors and ZWJ are dropped. A flag stays one token. Runs of the same emoji are capped at 3. The server, the gold scorer and the trainset builder all use this function.
- **Effect on the current v2 model** (paired bootstrap, without spacing → with spacing):
  - gold-dev: 0.740 → 0.740 (1 label changes)
  - gold-test: 0.738 → 0.742, +0.004 [−0.007, +0.015] (5 labels change)
  - The change is harmless for v2.
- **New tokens:** `scripts/train/emoji_vocab.py` counts emojis in the training rows plus the unlabelled pools, with gold excluded. It writes the 150 most common to `scripts/train/emoji_tokens.json`; these cover 96.3 % of the 557 distinct emojis' occurrences. `finetune.py --emoji-tokens` adds them as new tokens. Each new embedding starts as the mean embedding of the emoji's name (❤ from "red heart"). The exported `tokenizer.json` carries the new tokens, so serving needs no change.
- **Export check:** a local smoke run on MiniLM, with the vocabulary growing by 149, passed all steps:
  - ONNX export gave the same output as the trained model.
  - `quantize.py w8_a8_e8` worked.
  - `quant_check.py` agreed with fp32 on 99.3 %.
  - The served model loaded and produced the same results.

## 4. Training set
- **Command:** `build_trainset.py --semeval --v3pool` writes `data/train/stage4_new_include_semeval_v3_f1.csv`: 50,402 train + 5,603 val rows.
- **New rows:** 1,960 v3 rows (mixed and skip dropped).
- **Emojis:** 5.0 % of rows now have an emoji (was about 3 %).
- **Hinglish balance:** the negative share stays capped at 45 %. The new non-negative Hinglish rows let a few more SemEval negatives stay in.
- Counts: `reports/trainset_stage4_new_include_semeval_v3_f1.json`.
- Colab steps: `docs/COLAB_STAGE4.md`, section "MuRIL v3".
