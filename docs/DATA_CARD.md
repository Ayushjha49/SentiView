# Data card — `data/processed/comments_cleaned.csv` (training data)

_Status: notes (Stage 2). Completed in Stage 3 (DA-06). The dataset itself is not in git._

## Summary
- 125,519 rows × 2 columns (`comment_text`, `sentiment`); labels: neutral 35.0%, negative 33.5%, positive 31.6%.
- Text is already lowercased ASCII (0 uppercase, 0 non-ASCII, 0 emoji, 0 Devanagari), so live comments differ (DA-04).
- Language mix (lexicon estimate, ±a few points; see AUDIT §6): English 78.2%, unclear 13.4%, Romanized Nepali 3.8%, Nepali-English 3.2%, Hinglish 0.7%, Romanized Hindi 0.7%.

## Provenance (from the project owner, 2026-12-11)
- **Origin:** a college team project. Collected and labelled by the original team.
- **Labels: mixed sources.**
  - Many rows were **labelled manually** by the team.
  - Many rows were **labelled by a model**; which model is unknown.
  - Rows cannot currently be told apart by label source. Original source files may exist (owner is checking).
- **Synthetic text:** **some Nepali comments were generated with an LLM chatbot.** They are not real YouTube comments. How many, and which rows, is unknown.

## Known issues
| Issue | Evidence | Plan |
|---|---|---|
| Label noise | ≈18% clear mislabels in a 90-row manual sample (95% CI ≈10–27%); 4.7% confident model–label disagreement (AUDIT DA-03) | Stage 3.3 confident-learning review; model-labelled rows prioritised (3.1c) |
| Synthetic Nepali rows | Owner statement | Stage 3.1b: flag by heuristics/source files; train with vs without, compare on gold |
| Language–label confounding | Hindi rows 54.8% negative, 7.2% positive (AUDIT DA-02) | Stage 3.4 rebalance; per-language gold metrics |
| Narrow domains | Trailers, gaming, Nepali news dominate (AUDIT DA-07) | Gold set spans categories; measure |
| Duplicates after cleaning | 657 groups with conflicting labels (AUDIT EV-08) | Stage 3.2 |

## Consequences for evaluation
- The validation split is drawn from this data, so it inherits the label noise and synthetic rows. **Validation numbers are not a quality claim.**
- The **gold set (Stage 2) contains only real comments fetched from YouTube**, labelled under `docs/LABELING_GUIDE.md` with measured agreement (Cohen's κ). Model selection uses the gold set only.

## Licence
Unknown; to be confirmed by the owner before any public release of the data (the data is not published; only models trained on it).

## Gold evaluation set v1 (Stage 2.1)
- **Source:** 500 real top-level YouTube comments from 45 videos (`scripts/gold/videos_v1.json`), fetched 2026-12-11 with order=relevance. No synthetic or training-set text: comments identical (after normalisation) to a training row were excluded.
- **Storage:** only `comment_id, video_id`, labels and flags are committed (`data/gold/gold_v1_labels.csv`, once final). Comment text stays in gitignored files and can be re-fetched by ID. No author names are stored.
- **Sampling:** stratified by a heuristic language guess, ≤25 comments per video and ≤40 per channel. **Negative oversampling:** up to 35% of each Latin-script stratum was drawn from comments the v1 ML ensemble predicted as negative. Class proportions in the gold set therefore do **not** reflect real YouTube comment sections; use macro-F1, not accuracy, as the headline metric.
- **Labelling method:** two independent passes over all 500 items following `docs/LABELING_GUIDE.md`: pass A by an LLM annotator, pass B by a separate subagent that saw only the guide and the comments (not pass A, its reasoning, model predictions or the sampling metadata). Agreement: Cohen's κ = 0.812 for sentiment (5 labels), 0.945 for language; lowest for Hinglish (0.615). The project owner resolves every disagreement and spot-checks 30 agreed items weighted to Romanized Nepali and Hinglish; if more than 4 of 30 are wrong, the guide is revised and that language group relabelled.
- **Owner review:** all 73 v1 disagreements resolved by the owner; spot-check 3/30 wrong. Top-up of 107 items (same method, guide v0.2) has κ = 0.915.
- **Final v1 (2026-12-11, `scripts/gold/finalize.py`):** 662 items = 500 + top-up 107 + NE-EN mix top-up 55 (new fetch, 15 videos, ~30 quota units; κ = 0.901, 18 disagreements resolved by the owner). Language rule v0.3 (an English phrase of 2+ words makes a Nepali comment `ne_en_mix`) re-tagged 37 items ne_rom → ne_en_mix. By language: en 240, hi_rom 110, ne_en_mix 94, ne_rom 93, ne_dev 62, other 35, hi_dev 28. By sentiment: positive 351, neutral 176, negative 127, mixed 8. Precedence: agreed two-pass label < owner resolution < owner spot-check correction < v0.3 language re-tag (never overriding a tag the owner chose).
- **Known limitation:** both passes are model judgements and may share blind spots; the owner's review is the human check. ne_rom (93/100) is now slightly below target because of the v0.3 re-tag; other stays at 35/50 (owner decision).

### Label definition: strict positive rule (gold set v1, guide v0.2 rule 7)
The gold set uses a **strict positive rule**: a comment is Positive only when it states an explicit positive attitude (praise, approval, thanks, affection, excitement, agreement). Jokes, memes and banter marked only by laughter emoji, fear/shock reactions, greetings, requests, religious phrases, tags, and nostalgia or personal stories without stated approval are **Neutral**, whatever emoji they carry.

The training labels were not made with this rule: the Stage 3.3 audit of 2,788 positive→neutral suspects estimated that roughly 60% would be Neutral under it. **Stage 3 relabelling must use the same rule.** Otherwise models trained on the old labels are penalised on the gold set for a definition mismatch (e.g. predicting Positive for "😂😂" banter) rather than for real errors, and before/after comparisons mix the two effects. Until the training labels are aligned, gold-set errors of the type "gold Neutral, predicted Positive" should be read with this in mind (reported separately in `docs/ERROR_ANALYSIS.md`).
