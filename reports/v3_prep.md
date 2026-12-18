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

## 5. Owner spot-check and guide v0.6 (2026-12-18)
- **Round 1 of the owner's spot-check:** 10 of 30 labels were wrong, 7 of them on sentiment. On review:
  - 4 were annotator mistakes: misread Nepali praise, praise with a mild suggestion labelled Mixed, and an English phrase missed by the language rule.
  - 2 were the owner's labels departing from the written guide.
  - 4 were cases the guide did not cover: prayers for people's safety, distress about a real flood, and a show title.
- **Guide v0.6** (`docs/LABELING_GUIDE.md`, change log):
  - A prayer or wish for someone's good is Positive. A bare religious slogan is Neutral. A patriotic slogan is Positive.
  - Distress about a real disaster is Negative.
  - Neutral parts don't cancel a positive part; only criticism makes a comment Mixed.
  - Names and titles don't count as English phrases.
  - "Welcome to Nepal/our country" is Positive goodwill (as in gold); a plain greeting (hi, hello bro, namaste) stays Neutral.
- **Gold:** every gold item was checked against v0.6. One changed: g242 (test), Neutral → Positive, by owner decision (`scripts/gold/overrides_v06.json`). Gold-test primary moves by +0.003 for MuRIL v2, MuRIL v1 and MiniLM alike (all three predict Positive), so the model ranking is unchanged. The README table still shows the pre-v0.6 numbers.
- **The 2,000 v3 labels:** I re-checked every prayer, wish, slogan, disaster and Mixed label, every Nepali Negative, and the Neutrals with praise words, for v0.6 and for the two annotator mistake patterns.
  - 115 rows were revised, each with the rule recorded (`data/relabel/v3_labels_v06.jsonl`). Mostly neutral → positive (87: prayers and wishes, and 31 welcomes); mixed → positive (10); neutral → negative (6, real disaster).
  - The welcome alignment (owner decision after round 1) moved 31 Neutral rows to Positive. One of them was confirmed Neutral by the owner in round 1 under the old reading; it now follows the rule like the flood prayer did. Two welcome rows stay as they are: one uses "swagat" inside a complaint (Negative), one asks the creator to welcome the commenter (Neutral). Plain greetings labelled Positive were checked; all of them carry hearts or praise, so none changed.
  - With the owner's corrections, 117 of 2,000 labels differ from the first pass: 115 on sentiment, 3 on language (was 86 before the welcome step).
  - Two of the owner's round-1 confirmations met a revision. One stays as confirmed (Mixed for "praise + make episodes longer", and a near-identical comment was left Mixed too). The other was a flood prayer confirmed Neutral under v0.5; it is now Positive under v0.6.
- **Trainset:** `build_trainset.py` now applies first pass < v0.6 revision < owner "wrong" verdict (`common.v3_final_labels`). The owner chose to keep the annotator's label on 2 items. Result: 50,410 train + 5,603 val; 1,968 v3 rows.
- **Round 2 of the spot-check:** 30 items the owner had not seen, showing the current labels (`pool_v3.py spotcheck --round 2`). **Passed: 3 of 30 wrong** (all sentiment; round 1 was 10 of 30). The owner's 3 corrections are applied like round 1's. With them, 120 of 2,000 labels differ from the first pass. Trainset rebuilt: 50,408 train + 5,604 val; 1,967 v3 rows (one correction is Mixed, which the trainset drops).
- **Welcomes now match gold:** gold labels a bare "Welcome to Nepal" Positive (g087, g311, g353); the v3 labels now do too.

## 6. Oversampling and DAPT (2026-12-18)
- **Round-2 corrections in the trainset:** rebuilt with the 3 round-2 corrections. 50,408 train + 5,604 val rows; 1,967 v3 rows.
- **Oversampling** (`build_trainset.py --v3-repeat 2`, file `stage4_new_include_semeval_v3x2_f1.csv`): the split is drawn on unique rows first, then the v3 rows of the train split are written twice.
  - Train: 52,184 rows (50,408 unique; 1,776 v3 rows ×2 = 3,552).
  - Val: 5,604 rows, unchanged, with no copies (191 v3 rows). No row is in both train and val.
- **DAPT corpus** (`scripts/data/dapt_corpus.py`, counts in `reports/dapt_corpus.json`, text gitignored in `data/dapt/`):
  - Sources: the 12,943 unlabelled comments of the v3 pool, plus 91,102 new comments from 108 new videos (`scripts/data/videos_dapt.json`, 80 Hindi or Nepali videos with 1,000+ comments and 28 Nepali videos with 300+). No gold video or channel, one video per channel, no v3 video. YouTube quota used: 3,737 units for discovery + 934 for comments.
  - Filters as for the v3 selection: comments the app skips (6,309 Devanagari), 76 gold duplicates or near duplicates, 771 comments equal to a training row (train or val), 15,260 repeats. 78,713 were eligible.
  - Mix: every non-English comment is kept; English is capped at 40 %. Result: **74,030 lines**, about 900k words, 17.6 MuRIL tokens per line on average. 28,048 lines are Hinglish or Roman Nepali by the word-list guess (hi_rom 20,000, ne_rom 5,371, ne_en_mix 2,677), 16,370 unknown (mostly short or emoji-heavy) and 29,612 English.
  - The corpus is under the ~100k target because few Nepali videos outside gold channels have many comments: round 1 found only 28 Nepali videos with 1,000+ comments, so round 2 lowered the minimum to 300.
- **DAPT step** (`scripts/train/dapt.py`, notebook cell 6, `DAPT = True`):
  - Steps: add the 150 emoji tokens as in `finetune.py`, then one epoch of masked-LM on MuRIL-base (15 % masking, lr 5e-5, batch 32, fp16). About 2,250 steps, roughly 20–40 minutes on a T4, with a hard stop at 55 minutes. The held-out masked-LM loss on 2,000 lines is measured before and after.
  - Output: the encoder with MuRIL's original pooler (masked-LM does not train it) plus the tokenizer. Fine-tuning starts from it via `finetune.py --init`.
  - Checkpoints stay on local disk; only the final files go to Drive.
- **Local checks (CPU, a few steps only):** DAPT ran and the held-out loss fell. The time budget stops training. Fine-tuning from the DAPT checkpoint found all 150 emoji tokens already known, and only the classifier layer was new. The CPU and ONNX export checks passed, and the exported tokenizer keeps emojis as single tokens. The notebook's DAPT cell was run with local paths, both fresh and resuming from Drive.
- **Fix after the first Colab run (out of GPU memory):** the first held-out eval crashed on the T4. It used batch 64 and scored every token against the 197k-word vocabulary (about 6 GiB in one step).
  - Now the loss is computed only on the masked positions, in training and in eval. Tests check that it equals BERT's own masked-LM loss.
  - Eval keeps only the loss, at batch 16.
  - fp16 stays. `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` is set.
  - A GPU check before training runs one pass on a worst-case batch (every row 128 tokens, 20 % masked), adds the optimizer memory, and picks the largest micro-batch that fits 12 GiB (32, else 16 or 8). Gradient accumulation keeps the effective batch at 32.
  - **Estimate for the T4 at micro-batch 32, worst case.** Activations were measured on CPU in fp32 on MuRIL; that is an upper bound, since fp16 is smaller.

    | Item | GiB |
    |---|---|
    | Weights (fp32) | 0.9 |
    | fp16 weight copies | 0.45 |
    | Gradients | 0.9 |
    | Adam state + temporaries | 2.7 |
    | Encoder activations | 2.7 |
    | Masked-token output layer, forward + backward | 2.4 |
    | Backward temporaries | 0.5 |
    | **Total** | **about 10.5** (plus about 0.4 CUDA context) |

  - That is under 12 GiB. Typical batches are much shorter (17.6 tokens per line on average), so the real peak should be well below. The old code needed about 9 GiB for the output layer alone.
  - The run records the measured peak in `dapt_metrics.json` (`gpu_memory`).
