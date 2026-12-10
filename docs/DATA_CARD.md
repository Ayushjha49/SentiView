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
- **Synthetic text:** **some Nepali comments were generated with ChatGPT.** They are not real YouTube comments. How many, and which rows, is unknown.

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
