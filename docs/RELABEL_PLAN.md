# Stage 2b: relabelling plan (guide v0.3)

Status (2026-12-15): **in-session stream done** (16,247 of 16,247). **API stream 11,240 of 40,040** (about 3 more daily runs).
Labellers are referred to only as *LLM annotators*.
- **API annotator:** a free-tier API model; no billing is linked or needed.
- **In-session annotator:** labels within the owner's subscription, with no API.

## Gold split
`scripts/gold/split_gold.py` → `data/gold/gold_v1_split.csv`, stratified by language × sentiment.
- **gold-dev:** 149 items, for tuning only (prompts, batch size, thresholds, emoji list).
- **gold-test:** 513 items, for final scores only.

Six gold items are quoted as examples in the labelling guide (g049, g136, g167, g210, g221, g223). They are left out of the annotator κ calculations. Five of them are in gold-test; they must not be used as few-shot examples.

## Scope (`scripts/relabel/build_scope.py` → `data/relabel/scope_v1.csv`, indices only)

| Step | Rows |
|---|---|
| Training rows | 125,519 |
| Exact duplicates after normalisation (dropped) | −1,590 |
| Matching a gold comment | 0 |
| **Unique training rows** | **123,929** |
| Routed to in-session annotator (Nepali/Hindi word evidence) | 16,227 |
| Routed to API annotator (English or unclear) | 107,702 → stratified sample **40,000** |
| Already-fetched comments from videos **not** in gold | 60 (20 in-session, 40 API) |

Only 4 fetched videos are outside the gold set, so the fetched pool adds just 60 rows. Every other fetched comment shares a video with gold.

**Router check on gold-dev:**
- English: 53 of 55 routed to the API annotator.
- Romanized Nepali / Hindi / mix: 58 of 67 routed to the in-session annotator.

The training text has no Devanagari (removed upstream) and no emoji. So the in-session stream is Romanized Nepali, NE-EN mix and Romanized Hindi only.

## Validation on gold-dev (κ vs the owner-reviewed gold labels)

### API annotator, English gold-dev (54 items; 2 repeats with different batch filler)
Reports: `reports/relabel_api_validation.json`. "Kept" = share of answers at or above the confidence threshold.

| Prompt | Batch | κ all | κ at confidence ≥ 0.9 | Kept (gold-dev) | Kept (training rows) |
|---|---|---|---|---|---|
| v1 guide | 25 | 0.706 | 0.841 | 78% | |
| v1 guide | 50 | 0.718 | 0.817 | 75% | 52% |
| v1 guide | 100 | 0.708 | 0.726 | 63% | |
| v2 + clarifications | 100 | 0.645 | | | |
| **v3 = v2 + short reason first** | **50** | 0.730 | **0.794** | **91%** | **81%** |

- **No configuration reaches κ 0.80 on all rows.** κ is about 0.71 at every batch size, so batch size is not the limit.
- **Confidence ≥ 0.9 lifts κ to about 0.80** at batch sizes 25 and 50, but not at 100.
- **Recommended: v3, batch 50, keep confidence ≥ 0.9.**
- Rows below the threshold are not used for training; more rows are labelled to replace them.
- **Caveats:**
  - The threshold was chosen on gold-dev with n = 54.
  - Gold English pass-A vs pass-B κ was 0.861, so 0.80 is close to the human-review ceiling.
  - Kept rows are the easier ones; the kept label distribution is compared with the dropped rows before training.
- **Language tags:** the API annotator tags many English comments that mention Nepal or Nepali names as `ne_en_mix`. Its language tag is used only to flag rows the router may have misrouted, never as a training label.

### In-session annotator, non-English gold-dev (93 items, text only, no title)
Report: `reports/relabel_self_validation.json`.

| Group | n | κ | Agreement |
|---|---|---|---|
| ne_rom | 22 | 0.860 | 0.909 |
| ne_en_mix | 20 | 1.000 | 1.000 |
| hi_rom | 24 | 0.873 | 0.917 |
| ne_dev | 14 | 0.466 | 0.643 |
| hi_dev | 5 | 1.000 | 1.000 |
| other | 8 | 1.000 | 1.000 |
| **All non-English** | 93 | **0.847** | 0.903 |
| Not previously shown with a gold label | 80 | 0.818 | 0.887 |
| Owner-decided gold items only | 24 | 0.746 | 0.833 |

- **Not fully independent:** the gold labels partly come from pass A by the same kind of annotator. The owner-decided subset (κ 0.746) is the most independent check.
- **ne_dev disagreements:** all five are comments urging people to watch the film or roll-calls of fans. Gold calls these positive (support); the in-session annotator said neutral. That reading is adopted for the full run.
- ne_dev does not occur in the training rows.

## Time estimate
**API annotator:**
- The free tier allows 300 requests/day, of which 280 are planned and 20 kept for retries.
- Batch 50 → 40,040 rows = 801 requests ≈ **3 days**. That yields about 32k kept labels (81%).
- Topping up to 40k kept labels needs about 50k rows = 1,000 requests ≈ **4 days**.
- **Overload risk:** during validation the service returned many 503 (overloaded) errors. Since 2026-12-15 only requests that get a real answer count against the local daily budget; overload and network errors are retried with exponential backoff (15 s doubling, capped at 5 min, up to 10 attempts, then up to 3 five-minute cool-downs).

**In-session annotator:**
- 16,247 rows in batches of 100: about 163 batches.
- Throughput is not yet measured on training rows (93 gold-dev items took one batch). At an estimated 2,000–3,000 rows per session, that is **about 6–8 sessions**.
- Re-estimate after the first session.

## Running it (after the owner's go)
**API annotator:**
```
cd ~/youtube-comment-sentiment-analysis && venv/bin/python scripts/relabel/api_annotate.py run   # once per day; resumes, prints rows done
venv/bin/python scripts/relabel/api_annotate.py status
```
- Vendor details live only in gitignored `data/relabel/annotator_config.json`; the key is read from `backend/.env`.
- The script stops cleanly at 280 requests/day, when the service reports its daily quota used up, or after repeated overload errors.
- Labels are appended after every batch.

**In-session annotator:**
```
venv/bin/python scripts/relabel/self_label.py next --n 100
venv/bin/python scripts/relabel/self_label.py save <batch> <answers.tsv>
```
Each batch is saved on its own, so an interrupted session loses at most the batch in progress.

## Hard-English sample (2026-12-15)
`self_label.py sample-hard` drew 2,000 of the 3,422 API rows below the 0.9 confidence bar, stratified by API label × old label. The in-session annotator labelled them blind (guide v0.4). Report: `reports/relabel_hard_en.json`.
- My labels vs the API's low-confidence labels: κ 0.445 (agreement 0.70). Dropping those rows was right.
- My labels vs the old training labels: κ 0.177 (agreement 0.47).
- 1,297 neutral, 361 negative, 302 positive, 40 mixed; 369 (18 %) flagged unsure. These are genuinely hard rows.
- In the training set (Stage 4) these labels replace the API label for the same rows.
