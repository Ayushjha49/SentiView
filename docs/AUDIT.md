# Audit — YouTube Comment Sentiment Analyzer
_Audit date: 2026-12-10 · commit `583d17c` + uncommitted changes · read-only audit (no code changed)_

## 1. Executive summary — the 10 most important problems

1. **SC-01 (Critical): the YouTube API key can leak to any client.** On YouTube HTTP errors, `requests` puts the full request URL (including `key=…`) into the exception text, and the API returns that text to the browser (`app.py:284`, `app.py:191`). Verified: `400 Client Error: Bad Request for url: …&key=FAKE_KEY_123`.
2. **MC-01 (Critical): the default "ensemble" mode feeds the BiLSTM the wrong preprocessing.** It gets ML-cleaned text (stopwords removed, 17-emoji map) instead of its own training cleaner (no stopword removal, 44-emoji map) (`predictor.py:327,336`).
3. **EV-01/EV-02 (Critical/High): no measured accuracy exists.** The only numbers are on a 1% validation set (1,256 rows) that was also used for model selection: ML ensemble 82.8%, BiLSTM 83.0%. The README's 85–92% claims are not backed by anything.
4. **DA-03 (High): label noise is large.** In a random sample of 90 rows I judged ≈18% clearly mislabelled (95% CI ≈10–27%) and ≈13% more ambiguous. A 5-fold word-LR reaches 80.7% out-of-fold, so the current models are already near the label-noise ceiling.
5. **DA-01/DA-02 (High): the data doesn't match the pitch.** About 78% is English (mostly movie-trailer/gaming comments), about 7% Romanized Nepali (incl. code-mixed) and about 1.4% Romanized Hindi. Hindi rows are 55% negative and 7% positive, so the model can learn "Hindi ⇒ negative".
6. **MC-02 (High): stopword removal deletes negations.** "yo video ramro xaina" ("this video is not good") becomes "video ramro" ("video good") for the ML model. This affects 1,000+ training rows.
7. **MC-06 (High): the sample-comment filter hides most Romanized Nepali/Hindi.** langdetect labels them `id`/`so`/`tl`…; only 24.8% of Nepali and 20.2% of Hindi rows pass the en/ne/hi filter. It's also nondeterministic and costs 2.4 ms per comment.
8. **BE-01 (High): `/api/analyze` is `async def` but fully blocking.** One analysis freezes the whole server, `/api/health` included.
9. **MC-03/MC-04/BE-02/BE-05/FE-04 (High/Medium): the output misleads users.** "Confidence" is just the majority share. Spam and empty strings are classified and counted. A missing API key silently switches to mock comments labelled with the user's video ID. Truncated fetches aren't flagged. The progress steps are fake timers.
10. **TS-01/DO-02/EV-07 (High/Medium): nothing is reproducible.** No tests, CI, pinned versions or Docker. DL training is a broken Colab export.

## 2. Environment & artifacts (measured)

| Item | Value | Command |
|---|---|---|
| Machine | Apple M2, 16 GB RAM | `sysctl hw.memsize machdep.cpu.brand_string` |
| Free disk | **5.2 GiB of 228 GiB (98% used)** | `df -h .` |
| venv / node_modules | 1.7 GB / 345 MB | `du -sh venv frontend/node_modules` |
| Python / key libs | 3.11.14; scikit-learn 1.8.0, numpy 2.4.3, pandas 3.0.1, tensorflow 2.21.0, keras 3.13.2, xgboost 3.2.0, fastapi 0.135.1, pydantic 2.12.5, langdetect 1.0.9 | `venv/bin/pip list` |
| `saved_dl_models/` | dl_bilstm_final.keras **277 MB**, dl_tokenizer.pkl 2.7 MB, dl_text_cleaner.pkl 1.3 KB, dl_label_encoder.pkl 275 B | `ls -lh` |
| `saved_ml_models/` | ml_ensemble 27 MB, ml_svm 7.6 MB, ml_xgb 3.2 MB, ml_lr 2.5 MB, tfidf_word 2.7 MB, tfidf_char 1.3 MB, label_encoder 275 B | `ls -lh` |
| `.env` | in `.gitignore:2`, never committed (`git log --all -- backend/.env` empty); key present (length 39, value not printed); non-secret values: `MAX_COMMENTS=20000`, `FETCH_TIMEOUT_SECONDS=120`, `DEMO_MODE=false`, `ALLOWED_ORIGINS=http://localhost:3000`; also holds `NEXT_PUBLIC_API_URL` (a frontend var in the backend file) | `sed 's/=.*/=<redacted>/'` |
| Not present (contrary to leads) | `ml_rf.pkl`, `ml_knn.pkl`, `dl_bilstm_best.keras`, an untracked `outputs/` folder (listed in the session-start git status, absent at audit time), `notebooks/`, `.env.example`, `LICENSE`, `.eslintrc*` | `ls` |
| Working tree | modified `frontend/pages/index.js` (removes the hero badge/pills), modified `ml_model_comparison.png`; untracked `backend/ml_plots.py`, `ml_confusion_matrices.png`, `ml_perclass_f1.png` | `git status` |

## 3. Verification of prior findings

| # | Finding (lead) | Status | Evidence | Note |
|---|---|---|---|---|
| 1 | Ensemble passes ML-cleaned text to DL | **CONFIRMED** | `predictor.py:187` (ML cleaner = `TextCleaner(remove_stopwords=True)`), `:327`, `:336`; DL's own cleaner loaded `:208-209`, used only at `:263` when `cleaned is None` | Measured: DL cleaner has 44 emoji entries ("😭"→"emotional"); ML has 17 ("😭"→"sad") and removes stopwords. |
| 2 | Stopword list contains negations/intensifiers | **CONFIRMED** | `preprocess.py:24-32` (`xaina`, `chaina`, `please`, `dherai`, `ekdam`, `ekdamai`, also `ali`, `thora`, `kina`, `sabai`); applied `:145-148` | Rows affected: xaina 264, chaina 397, please 1,558, dherai 633, ekdam 128, ekdamai 30. "yo video ramro xaina" → "video ramro". |
| 3 | Empty cleaned text still classified/counted | **CONFIRMED** | `preprocess.py:125-126,154-155` return `''`; filters on raw text only `predictor.py:387,525` | "Please subscribe I love this" → `''`; "OK" → `''`; Devanagari-only → `''`. |
| 4 | overall_confidence = majority share | **CONFIRMED** | `predictor.py:426-428,573-574` (comment says "highest average probability") | Plurality ties resolve to `negative` (dict order). |
| 5 | top_comments surfaces confident errors; no margin; likes unused | **PARTIALLY TRUE** | `predictor.py:431-449,576-592` rank by own-class prob only; `likes` fetched (`youtube_fetcher.py:140`) but never used | The specific "Bad ass video…" example couldn't be reproduced without loading the models. The mechanism is confirmed. |
| 6 | TFIDFExtractor.load hardcodes 0.7/0.3 | **CONFIRMED (latent)** | `preprocess.py:297-298` vs `config.py:56-57` | Values are currently equal, so there's no live bug. |
| 7 | BiLSTM: no masking; position-specific attention bias; no pretrained embeddings; recurrent_dropout disables cuDNN | **CONFIRMED** | Embedding has no `mask_zero` `dl_model.py:99-105`; post-padding `predictor.py:273-278`; bias shape `(input_shape[1],1)` `dl_model.py:61-66`; `recurrent_dropout=cfg.LSTM_REC_DROP` (0.2, `config.py:94`) at `dl_model.py:114,125` | Impact: pads are attended to and run through the LSTMs; the bias ties weights to MAX_SEQ_LEN. cuDNN only affects GPU training speed, not CPU inference. Accuracy impact is not measured. |
| 8 | config.DLConfig doesn't match trained model | **CONFIRMED** | `config.py:88-91` (60k/150/128) vs `train_dl.py:121,124,223-225` (80k/auto/200); pickled tokenizer `num_words=80000`, `word_index` 69,981 | Inference survives because `predictor.py:268-271` reads `model.input_shape`. config.py is not a source of truth. The trained MAX_SEQ_LEN wasn't verified because the .keras file wasn't opened. |
| 9 | Pickles depend on import path | **CONFIRMED** | Cleaner pickle references module `preprocess`; loading with only `backend/` on the path → `ModuleNotFoundError: No module named 'preprocess'` | Also: tokenizer class is `keras.src.legacy.preprocessing.text` (legacy API); `dl_label_encoder.pkl` was pickled with sklearn 1.6.1 but the runtime is 1.8.0 (`InconsistentVersionWarning` observed). |
| 10 | No test set; tune+report on same val; README claims unbacked | **CONFIRMED** | `config.py:63`, `train_ml.py:121-126`, tuning `ml_models.py:144-155`, reporting `:235-239`; `logs/train_ml.log:100-116` | Val: LR 81.69%, SVM 82.80%, XGB 79.06%, Ensemble 82.80% (n=1,256). DL val = 1043/1256 = **83.0%** (`frontend/public/charts/dl_confusion_matrix.png`), also used for early stopping (`train_dl.py:410-421`). |
| 11 | XGBoost got weight 3 | **CONFIRMED** | `train_ml.log:105` | It's a tie artefact. The search uses strict `>` in `product` order (`ml_models.py:150-155`), and [1,1,3] equals SVM alone (0.8280). |
| 12 | VotingClassifier.fit refits all models (~20 min) | **CONFIRMED** | `ml_models.py:228-232`; log 21:53:14 → 22:12:57 (`train_ml.log:106-107`) = 19 m 43 s | XGB alone took 1,017.9 s (`:104`). |
| 13 | train_dl.py is a broken Colab export | **CONFIRMED** | No `drive.mount`; `/content/drive` paths `:47-49`; `files.download` with no import `:561`; monkey-patch `:288-346` is functionally the same as `dl_model.py:232-299`; no argparse, but `README.md:86` passes `--data` | |
| 14 | Unused huge files (RF 1.06 GB, KNN 212 MB, two 290 MB BiLSTMs) | **NOT TRUE (anymore)** | `ls -lh`: no RF/KNN/best files; one 277 MB `dl_bilstm_final.keras` | Estimated weights ≈14.5 M params ≈ 58 MB fp32 (69,982×200 embedding + LSTMs), so the 277 MB file very likely includes optimizer state. This is an estimate; the file wasn't opened. |
| 15 | Dataset lowercase/ASCII/no emoji → train/serve skew | **CONFIRMED (skew partially)** | 0 uppercase rows, 0 non-ASCII rows, 0 Devanagari; charset = 62 chars | The cleaner lowercases at serve time, so case isn't a skew. Emojis, accented letters and Devanagari are. |
| 16 | ~7.5% Nepali, ~2.3% Hindi | **PARTIALLY TRUE** | Own lexicon method (§6): Nepali 7.0% (3.8 pure + 3.2 code-mixed), Hindi 1.4%, English 78.2%, unclear 13.4% | The conclusion holds; my Hindi estimate is lower. |
| 17 | Label noise examples | **CONFIRMED** | `comments_cleaned.csv` line 121490 "wow looks abysmal. should never had been made." → positive; 56 rows start "i cried", e.g. lines 953, 1540, 1620, 7438 → negative | Rate estimated in DA-03. |
| 18 | No "mixed" class | **CONFIRMED** | Labels: neutral/negative/positive only | |
| 19 | Blocking `async def` endpoint | **CONFIRMED (code reading)** | `app.py:105-106` async; sync fetch/inference `:155-159,169-187`; `/api/health` also async on the same loop `:89-90` | Not exercised live (that would require loading the models). |
| 20 | Missing key → silent mock with real video ID | **CONFIRMED** | `app.py:145-149` | It also mutates the module-level `MOCK_METADATA` dict (`youtube_fetcher.py:416-431`). |
| 21 | order='time'; COMMENT_ORDER unused; replies ignored | **CONFIRMED** | Default `youtube_fetcher.py:264`; not passed `app.py:169-174`; `config.py:28` unused (grep); only `topLevelComment` read `:137` | |
| 22 | Timeout retry can loop forever; 403 guessed from message | **PARTIALLY TRUE** | Retry with no cap `youtube_fetcher.py:348-351` (and `:234-237`); 403 text matching `:149-153` | Bounded by `FETCH_TIMEOUT_SECONDS` (120 in .env); infinite only when it's 0. 403 parsing is confirmed. |
| 23 | MAX_COMMENTS 10000 vs 20000; schema clamps 20000 | **CONFIRMED** | `app.py:45` (and that variable is **unused**); effective value `config.py:27` via `app.py:127,140`; `schemas.py:17-19` | .env sets 20000; schema default 1000 (`schemas.py:14`); UI default 2000 (`index.js:415`); FETCH_TIMEOUT default 30 (`config.py:29`) vs .env 120. |
| 24 | ~100 duplicated lines | **CONFIRMED** | `predictor.py:367-470` vs `:475-617` | |
| 25 | Re-cleaning to fill unused `cleaned` | **CONFIRMED** | `predictor.py:403-414,552-564`; `comment_predictions` isn't in `AnalyzeResponse` (`schemas.py:41-55`) | Cost about 0.45 s per 20k comments (measured cleaner speed). |
| 26 | predict + ThreadPoolExecutor per 100-comment page | **CONFIRMED** | `predictor.py:532` → `:334` | `logs/timing.log` (Mar 2026): 689 page calls, avg predict_dl 0.214 s, predict_ml 0.026 s. |
| 27 | langdetect on every candidate; unbounded cache | **CONFIRMED (worse)** | `predictor.py:36,431-437,95-104` | 2.39 ms/call measured. It also rejects most Romanized NE/HI (MC-06). No `DetectorFactory.seed`, so results are nondeterministic. |
| 28 | batch_clean GIL comment false | **CONFIRMED** | `preprocess.py:167` | 20k rows: 0.449 s with 1 worker vs 0.459 s with 4 workers. |
| 29 | Pydantic v1 style; unused HttpUrl/CommentSample | **CONFIRMED** | `schemas.py:7,17,21,35-38`; `.dict()` `app.py:272,285` | |
| 30 | Generic handler returns `str(exc)` | **CONFIRMED (worse)** | `app.py:276-286` | This is the API key leak path (SC-01). |
| 31 | No per-comment data in response | **CONFIRMED** | `schemas.py:41-55` | `avg_scores` is computed and then dropped (`predictor.py:424,571`). |
| 32 | "Best accuracy"/"Best for code-mix" unmeasured | **CONFIRMED** | `index.js:148-152` | |
| 33 | Linear 50–20,000 slider, no estimate | **CONFIRMED** | `index.js:318-325` | |
| 34 | No subtitle/examples/progress; jargon tags | **CONFIRMED** | `index.js:376-392,333` | The uncommitted diff removed the hero badge and topbar pills. |
| 35 | % shown 3×; misleading "57% · Moderate confidence" | **CONFIRMED** | `SentimentChart.jsx:153,194,212`; `ResultsDashboard.jsx:35-38,142` | |
| 36 | Inline styles; deprecated images.domains; no abort; mobile/a11y | **CONFIRMED** | `next.config.js:4-6` (and `next/image` isn't used at all); `index.js:442` (no AbortController) | See FE-07…FE-12. |
| 37 | No tests/lint/CI/Docker; unpinned; sys.path hacks | **CONFIRMED** | `requirements.txt` (all `>=`); `app.py:31-32`, `predictor.py:27-28`, `train_ml.py:58`, `ml_plots.py:20` | |
| 38 | README: .env.example missing; structure outdated (ml_plots.py, notebooks/) | **PARTIALLY TRUE** | `README.md:51,72` reference `.env.example` (missing); "5-model ensemble" `:3,34` | The README never mentions `notebooks/`, and that folder doesn't exist. |
| 39 | ml_plots.py untracked, writes /tmp; untracked `outputs/` folder with a resume | **PARTIALLY TRUE** | `ml_plots.py:120,159,183` write `/tmp`; untracked per `git status` | That `outputs/` folder doesn't exist at audit time. |
| 40 | No model versioning / model card / data provenance | **CONFIRMED** | Nothing in the repo | `data/README.md` describes the format only. |

## 4. All problems by category
Severity: Critical / High / Medium / Low · Effort: S (<½ day), M (½–2 days), L (>2 days)

### 4.1 Model correctness (MC)
| ID | Title | Sev | Evidence | Impact | Fix | Eff |
|---|---|---|---|---|---|---|
| MC-01 | Ensemble feeds DL with ML-cleaned text | Critical | `predictor.py:327,335-336`; ML cleaner `:187`; DL cleaner `:208-209` | The default mode runs the BiLSTM off-distribution (missing stopwords, different emoji words), so default-mode accuracy is unknown and probably below DL alone | Each model cleans with its own cleaner (`predict_ml(texts)`, `predict_dl(texts)`); drop the shared clean | S |
| MC-02 | Stopword list removes negations/intensifiers/"please" | High | `preprocess.py:24-32,145-148`; "yo video ramro xaina" → "video ramro"; 1,000+ affected rows (§6) | Negation flips sentiment for the ML model; intensifier signal lost | Remove negations/intensifiers/`please` (or drop stopword removal; TF-IDF `max_df` already handles frequent words); retrain ML | S + retrain |
| MC-03 | Spam/empty/too-short comments are classified and counted; spam regex too broad | High | `preprocess.py:125-126,154-155`; `predictor.py:387,525`; patterns `preprocess.py:35-43` drop any comment containing "please subscribe"/"first comment" | Distribution polluted by constant predictions on `''`; legitimate comments discarded as spam | Filter on cleaned text; report `skipped_count` by reason; narrow spam patterns | S |
| MC-04 | "overall_confidence" is the majority share; plurality verdict; tie → negative | High | `predictor.py:426-428,573-574` | 34/33/33 shows "Negative · 34% Low confidence", which is meaningless | Replace with net sentiment score (pos−neg)/N, a margin-based "clear/split" label and mean model confidence; rename the field | S |
| MC-05 | Sample comments ranked by own probability; no margin, mixed handling, likes | Medium | `predictor.py:431-449,576-592` | Shows confident errors; ignores what the audience endorses (likes) | Margin (p1−p2) threshold, minimum length, like-weighting, exclude likely-mixed | M |
| MC-06 | Display filter rejects most Romanized NE/HI; nondeterministic | High | `predictor.py:95-104`; langdetect on lexicon-Nepali rows: only 24.8% return en/ne/hi; Hindi 20.2% (§6); no `DetectorFactory.seed`; Rule 4 (≥4 words) `:83-86` | The app's headline languages almost never appear in the sample comments; samples change between runs | Replace langdetect with deterministic rules (script check + NE/HI/EN lexicon) or seed it and allow-list Romanized markers | S |
| MC-07 | TF-IDF weights hardcoded on load | Low | `preprocess.py:297-298` vs `config.py:56-57` | Latent: changing the config silently desyncs training and serving | Save the weights alongside the vectorizers (metadata JSON) | S |
| MC-08 | BiLSTM: no masking, position-tied attention bias, no pretrained embeddings, recurrent_dropout blocks cuDNN | Medium | `dl_model.py:61-66,99-105,114,125`; post-padding `predictor.py:273-278` | Pads attended to and run through the LSTMs; slower GPU training; weaker on rare romanized words. Accuracy impact unmeasured | If BiLSTM is kept: `mask_zero=True` + masked softmax, scalar bias, `recurrent_dropout=0`, optional fastText init. Likely superseded by a transformer (Stage 4) | M |
| MC-09 | config.py isn't the source of truth for the DL model | Medium | `config.py:88-91` vs `train_dl.py:117-129,223-225`; tokenizer `num_words=80000` | Retraining from config gives a different model; docs mislead | Write `model_meta.json` (vocab, seq_len, embed, cleaner config, metrics, data hash) at training time; read it at inference | S |
| MC-10 | Pickled artifacts tied to module paths and library versions | Medium | Pickle → `preprocess` module; `ModuleNotFoundError` without `src/` on the path; legacy Keras Tokenizer; sklearn 1.6.1→1.8.0 warning | Refactoring imports or upgrading libs breaks loading | Store cleaner config and tokenizer as JSON; pin versions; load via the package path | M |
| MC-11 | ML/DL blend weights 0.3/0.7 never validated | Medium | `config.py:110-111`; ML and DL val sets differ (different cleaners → different surviving rows → different split) | The default model is an untested combination | Tune on a dev split (not gold); keep the blend only if it beats the best single model by more than the CI | M |

### 4.2 Evaluation (EV)
| ID | Title | Sev | Evidence | Impact | Fix | Eff |
|---|---|---|---|---|---|---|
| EV-01 | No held-out test set; selection and reporting on the same 1% val | Critical | `config.py:63`; `train_ml.py:22-26,121-126`; `ml_models.py:144-155,235-239`; `train_dl.py:117-118,410-421,482-494` | All reported numbers are optimistic; there's no basis for choosing models | Gold test set of real comments (Stage 2) + a separate dev split for tuning | L |
| EV-02 | Unmeasured accuracy claims in README, docstrings and UI | High | `README.md:104-108`; `ml_models.py:16-21`; `dl_model.py:16-18`; `predictor.py:332-333,492`; `index.js:149-151,474` | Portfolio credibility risk | Replace every claim with eval-script numbers or remove it | S |
| EV-03 | Val set too small/unstable to rank models | Medium | n=1,256 → 95% CI ≈ ±2.1 pp; LR scored 79.35% vs 81.69% on two runs with different val sets (`train_ml.log:73,100`) | Model differences (SVM 82.8 vs LR 81.7) aren't significant | Report CIs (bootstrap); use 5-fold CV or a 10% dev split | S |
| EV-04 | XGBoost: weakest (79.1%), 17 min to train, weight 3 by tie | Medium | `train_ml.log:104-105,113-116`; `ml_models.py:148-155` | Adds about 37 min of training and 3 MB for no measured gain | Decide by numbers in Stage 4 (likely drop it, or tune on log-loss) | S |
| EV-05 | VotingClassifier refits all sub-models | Medium | `ml_models.py:228-232`; 19 m 43 s (`train_ml.log:106-107`) | Doubles training time | Prefit soft-vote wrapper that averages `predict_proba` of the already-fitted models | S |
| EV-06 | Weighted F1 only; no macro-F1, per-language metrics or calibration | Medium | `ml_models.py:202,238`; `train_dl.py:491` | Can't see minority-language or neutral-class failures; probabilities used for ranking are uncalibrated | Eval script: accuracy, macro-F1, per-class, per-language, confusion matrix, ECE/reliability | M |
| EV-07 | DL training isn't reproducible | High | `train_dl.py:41-66,288-346,561`; `README.md:85-87` | No one (including you) can retrain or audit the BiLSTM | Real script/notebook with argparse, `drive.mount`, config dump, saved metrics; or replace (Stage 4) | M |
| EV-08 | Duplicates after cleaning leak across splits; conflicting labels | Low | Dedupe on raw text only `train_ml.py:99`; after cleaning: 3,373 rows in 1,673 groups, 657 groups with conflicting labels; 27/1,256 val rows identical to a train row | Slight inflation; label inconsistency | Dedupe on normalized text; resolve conflicts by vote or drop | S |

### 4.3 Data (DA)
| ID | Title | Sev | Evidence | Impact | Fix | Eff |
|---|---|---|---|---|---|---|
| DA-01 | Language mix contradicts README framing | High | §6: EN 78.2%, NE 7.0%, HI 1.4%, unclear 13.4% | Weak romanized coverage; misleading pitch | Document honestly; collect more NE/HI (Stage 3) | M |
| DA-02 | Language–label confounding | High | Hindi rows 54.8% neg / 7.2% pos; Hindi+EN 53.5 / 12.5; Nepali 44.8% pos (§6); Hindi samples dominated by one controversy | Model may predict by language or topic, not sentiment | Per-language eval (Stage 2); rebalance and add data (Stage 3) | M |
| DA-03 | High label noise; provenance unknown | High | Manual 90-row judgment: 16 clear errors (pos 4/30, neg 7/30, neu 5/30) ≈18% (95% CI ≈10–27%), about 12 more ambiguous; OOF word-LR 80.67%; 5,910 rows (4.7%) where the model confidently disagrees with the label; about half of a 25-row sample of those are true label errors | Caps achievable accuracy near 80%; trains wrong behaviour (e.g. "RIP/miss you" ⇒ negative) | Confident-learning relabel pass, labelling guide, provenance doc | L |
| DA-04 | Train/serve skew | Medium | Dataset: 0 uppercase, 0 non-ASCII, 0 emoji, 0 Devanagari; merged-word artefacts ("godif", "stunnedthere"); serving: raw text; `[^\w\s]` keeps accented letters (`preprocess.py:135`); Devanagari dropped (`:119`) | Emoji and accented tokens are out of distribution; Devanagari comments vanish | Normalize live input the same way as training data, or augment training data with emojis/case (Stage 3); transliterate Devanagari | M |
| DA-05 | No "mixed" class | Medium | 3 labels only | Mixed comments forced into one pole | Annotate "mixed" in gold; decide by data whether to add an output or an aggregation flag (Stage 4) | M |
| DA-06 | No data card / provenance | Medium | `data/README.md` has format only | Can't judge licence, bias or legal use | DATA_CARD.md (sources, labelling method, licence, known issues) | S |
| DA-08 | Devanagari comments are deleted, then classified as empty strings | High | `preprocess.py:71,119` strips all Devanagari; training data has 0 Devanagari rows (§6); Stage 0 smoke check: ~19–20% of top-100 comments on two Nepali videos are Devanagari (Kale Keta Le 19%, Sandip Chhetri podcast 20%) | A large share of Nepali audiences' comments is silently turned into `''` and counted with a constant prediction (MC-03) | Interim (Stage 1a): skip as "unsupported script" and report the count. Proper support: Devanagari stratum in the gold set (Stage 2); multilingual model or transliteration, decided by numbers (Stage 4) | M |
| DA-07 | Narrow domain (trailers/gaming/Nepali news) | Medium | Qualitative, from random samples (§6); not quantified | Unknown generalization to tutorials, vlogs, product reviews | Gold set stratified by video category; measure | M |

### 4.4 Backend / API (BE)
| ID | Title | Sev | Evidence | Impact | Fix | Eff |
|---|---|---|---|---|---|---|
| BE-01 | Blocking work inside `async def` | High | `app.py:105-106,155-159,169-187`; health `:89-90` | One analysis at a time; health and other requests hang 30–90 s | Short term: plain `def` (runs in threadpool). Long term: job queue (Stage 5) | S |
| BE-02 | Missing key → silent mock with real video ID; global mutated | High | `app.py:145-149`; `youtube_fetcher.py:416-431` | Users see fake results for their video | Mock only when `DEMO_MODE=true`; missing key → 503 with a clear message; `is_demo` flag in the response; copy the metadata dict | S |
| BE-03 | Newest-first order; COMMENT_ORDER unused | High | `youtube_fetcher.py:264`; `app.py:169-174`; `config.py:28` | Non-representative sample (latest comments only) | Pass `order=config.COMMENT_ORDER` ('relevance'); make it user-selectable later | S |
| BE-04 | Fetcher error handling | High | No retry cap `youtube_fetcher.py:348-351,234-237`; 403 by message `:149-153`; quota 403 → ValueError → HTTP 400 (`app.py:177-178`); metadata `raise_for_status` (`:113`) not handled in `app.py:168-180`; producer blocks forever on `put` (`:364`) if the consumer stops early (`predictor.py:508-511,521-522`) | Wrong status codes, leaked threads, confusing errors | Parse `error.errors[0].reason` (commentsDisabled, quotaExceeded, forbidden, videoNotFound); bounded retries with backoff; typed exceptions → clear status codes; stop event + `put(timeout)` in the producer | M |
| BE-05 | Partial results not flagged | Medium | Fetch timeout `youtube_fetcher.py:318-323`; consumer timeout `predictor.py:508-511` | User can't tell 2,000 of 20,000 were analysed due to a timeout | `partial: true` + `stop_reason` in the response; UI notice | S |
| BE-06 | MAX_COMMENTS / timeout config inconsistent; dead var | Low | `app.py:45` (unused), `config.py:27,29`, `schemas.py:14,17-19`, `index.js:415`, .env | Confusing limits | One settings object; clamp to configured max | S |
| BE-07 | analyze_video vs analyze_video_pipelined duplicated | Medium | `predictor.py:367-470` vs `475-617` | Fixes must be made twice (they already drift: comments differ) | Single `aggregate(comments, proba)` used by both | S |
| BE-08 | Second cleaning pass for an unused field | Low | `predictor.py:403-414,552-564` | ~0.45 s per 20k wasted | Drop `cleaned`, or reuse the model's cleaned text | S |
| BE-09 | Pydantic v1 idioms; unused models/imports | Low | `schemas.py:7,17,21,35-38`; `app.py:272,285` | Deprecation warnings; future break | `field_validator`, `model_dump()`, remove unused | S |
| BE-10 | No per-comment data in API | Medium | `schemas.py:41-55`; `avg_scores` dropped `predictor.py:424,571` | No explorer, likes, trends or export possible | Paginated per-comment results (Stage 6) | M |
| BE-11 | `/api/health` 500s instead of "degraded" when models fail | Low | `app.py:92` → `predictor.py:233-234`; singleton never set `:626-628` | Health check misleads; each call retries loading | Catch errors in health; cache load state | S |
| BE-12 | URL parsing gaps | Low | `youtube_fetcher.py:62-97`: no `/live/`, `/embed/`, `/v/`, `youtube-nocookie`; extracted ID not validated as 11 chars; any host containing "youtube" accepted | Valid links rejected; odd input passed to the API | Regex per pattern + ID validation; unit tests | S |
| BE-13 | Replies never fetched | Low | `youtube_fetcher.py:137,212-219` (`part='snippet'`) | Misses discussion threads (optional feature) | Optional `comments.list` per thread with quota guard (Stage 6) | M |
| BE-14 | No max text length; huge comments returned as-is | Low | `PreprocessConfig.MAX_TEXT_LEN` unused (`config.py:35`) | Wasted compute; layout issues | Truncate for inference; ellipsize in UI | S |
| BE-15 | `order=relevance` returns far fewer comments than requested | Medium | Found in Stage 1a: Rick Astley, 3,000 requested → 1,200 fetched; the API returned no next page (no timeout) (`baselines/stage1a_health`) | Large requests silently get a smaller sample | Report `partial` + `stop_reason`, or continue with `order=time` and dedupe (decision in Stage 1b) | S |

### 4.5 Performance (PF)
| ID | Title | Sev | Evidence | Impact | Fix | Eff |
|---|---|---|---|---|---|---|
| PF-01 | Inference per 100-comment page; new thread pool per call; Keras `predict` overhead | Medium | `predictor.py:334,532`; `timing.log`: ~0.24 s per page → ~48 s per 20k comments | Inference likely dominates wall time | Micro-batch (e.g. 1,000) or predict once after fetch; reuse one executor; call the model directly instead of `.predict` for small batches. **Benchmark first** | M |
| PF-02 | langdetect per candidate + unbounded cache | High | 2.39 ms/call measured; `predictor.py:36,431-437` | ~10–20 s extra per large video; memory grows forever | Only check the top-N after sorting; deterministic cheap filter (MC-06); bounded LRU | S |
| PF-03 | Threaded `batch_clean` gives no speedup | Low | 0.449 s (1 worker) vs 0.459 s (4 workers) on 20k rows | Complexity with no gain; false comment | Remove threading | S |
| PF-04 | Model size, cold start and RAM unmeasured | Medium | 277 MB .keras (≈58 MB of weights estimated); `load_all` 2.8–4.6 s (`timing.log`) plus TF import; docstring suggests `--workers 4` (`app.py:16`), i.e. 4 model copies | Free hosting tiers have 512 MB–16 GB RAM; unknown fit | Measure RSS and cold start (Stage 0); save without optimizer; ONNX/int8 (Stage 4) | M |

### 4.6 Security & compliance (SC)
| ID | Title | Sev | Evidence | Impact | Fix | Eff |
|---|---|---|---|---|---|---|
| SC-01 | API key leaks in error responses and logs | Critical | `requests` HTTPError text includes the full URL with `key=` (verified with a synthetic Response); paths: `youtube_fetcher.py:113` → uncaught → `app.py:276-286` returns `detail=str(exc)`; `youtube_fetcher.py:352-353` → `predictor.py:521-522` → `app.py:190-191` returns it in the 503 body | Anyone triggering an API error (bad ID, quota exceeded) gets the key; it also lands in logs | Send the key via the `X-Goog-Api-Key` header (not the URL); never echo exception text; scrub logs; restrict the key in Google Cloud Console (API + referrer/IP). Rotate if a deployed instance ever returned errors | S |
| SC-02 | Generic handler leaks internals | High | `app.py:284` | Stack details exposed | Generic message + request ID; details only in server logs | S |
| SC-03 | No rate limiting; quota exhaustion | High (if deployed) | Max request = 20,000 comments ≈ 200 `commentThreads` calls + 1 `videos` call ≈ 201 units; default 10,000 units/day ⇒ ~49 max-size analyses/day | One user can exhaust your quota in minutes | Per-IP rate limit, lower public max, per-video result cache with TTL, daily quota budget guard | M |
| SC-04 | YouTube API Services policy compliance | Medium (if deployed) | No privacy policy, no YouTube attribution, comments shown without author; future caching | Possible policy violation on public deploy | Before deploying, check the current Developer Policies: privacy policy, link back to the video, author attribution, cache-retention limits (believed to be about 30 days; verify) | S |
| SC-05 | CORS `allow_credentials=True` + wildcard methods/headers | Low | `app.py:79-85` | No cookies are used; unnecessary surface | `allow_credentials=False`; explicit methods | S |
| SC-06 | Pickle loading executes code | Low | `predictor.py:183-209` | Only risky if model files come from untrusted sources | Mostly removed by MC-10 (JSON + ONNX/safetensors); document trust | S |

### 4.7 Frontend / UX (FE)
| ID | Title | Sev | Evidence | Impact | Fix | Eff |
|---|---|---|---|---|---|---|
| FE-01 | Unmeasured model labels | Medium | `index.js:148-152` | Dishonest; the "best accuracy" mode is the buggy one (MC-01) | Labels from Stage 4 numbers, or hide model choice | S |
| FE-02 | Linear 50–20,000 slider, no time estimate | Low | `index.js:318-325` | Hard to choose; no expectation | Presets (200 / 1k / 5k / max) with measured time estimates | S |
| FE-03 | Landing lacks explanation, examples; jargon tags | Medium | `index.js:376-392,333`; meta `:474` | Visitors don't know what to do or why to trust it | Subtitle, example-video buttons, plain-language tags | S |
| FE-04 | Fake timer-based progress | Medium | `LoadingAnimation.jsx:110-122` (steps flip at 15/25/55/75 s regardless of the server); `videoUrl` prop unused | Shows "done" while still working; erodes trust | Real progress via SSE (needs Stage 5) | M |
| FE-05 | Each percentage shown 3× | Low | `SentimentChart.jsx:153,194,212` | Clutter | Show once | S |
| FE-06 | Misleading confidence pill | High | `ResultsDashboard.jsx:35-38,142` | Same as MC-04 | Show the new net-score / agreement metrics | S |
| FE-07 | No timeout/abort; non-JSON errors crash parsing | Medium | `index.js:442-451` | Hangs indefinitely; "Unexpected token <" on proxy errors | AbortController + timeout + cancel button; safe JSON parse | S |
| FE-08 | Accessibility | Medium | No label/aria-label on the URL input `index.js:178-187`; icon-only "×" buttons without labels `:119-125,189-203`; clickable logo `div` not keyboard-accessible `:29-39`; toggles without `aria-pressed` (`:274-283`, `SentimentChart.jsx:50-70`); no `aria-live` for loading/errors; contrast #9CA3AF on white ≈2.5:1 (11.5 px tags), #D97706 ≈3.2:1 for small text (AA needs 4.5:1) | Fails WCAG AA | Labels, roles, focus styles, live regions, contrast tokens | M |
| FE-09 | Mobile layout risks | Low | Non-wrapping 3-button model row `index.js:273`; input + button row `:160` | Cramped under ~400 px (not yet checked in a browser) | Responsive stack; test at 360 px | S |
| FE-10 | Inline styles everywhere; Tailwind configured but unused | Low | All components; `tailwind.config.js:14-20` tokens unused; keyframes duplicated in `globals.css:78-97` | Hard to maintain | Move to Tailwind classes and components | M |
| FE-11 | next.config: deprecated `images.domains` (and no `next/image`); redundant `env` | Low | `next.config.js:4-9` | Build warnings, confusion | Remove or switch to `remotePatterns` | S |
| FE-12 | SEO/meta/fonts | Low | No OG/Twitter tags; `/favicon.ico` referenced (`index.js:477`) but missing in `public/`; render-blocking Google Fonts `@import` (`globals.css:1`) | Poor link previews, 404, slower first paint | `next/font`, OG tags, favicon | S |
| FE-13 | Only 3 of 5 samples shown; no likes or context | Low | `ResultsDashboard.jsx:365` | Less insight | Explorer (Stage 6) | S |
| FE-14 | "Coverage" compares top-level analysed vs total incl. replies | Low | `ResultsDashboard.jsx:192-194`; `commentCount` `youtube_fetcher.py:130` | Understated, misleading % | Label correctly, or count top-level threads | S |
| FE-15 | Training charts in `public/charts` unused by the UI; val-set only | Low | No references in pages/components (grep) | Dead assets; misleading if shown | Move to `docs/` with measured gold-set charts | S |

### 4.8 Code quality (CQ)
| ID | Title | Sev | Evidence | Impact | Fix | Eff |
|---|---|---|---|---|---|---|
| CQ-01 | sys.path hacks; modules imported under two names | Medium | `app.py:31-32`, `predictor.py:27-28`, `train_ml.py:58`, `ml_plots.py:20`; `from config import` (`preprocess.py:227`, `dl_model.py:195,201,345`) vs `from src.config import` (`app.py:127`, `predictor.py:155`) | Duplicate module objects; fragile pickles; only runs from `backend/` | Proper package (`pyproject.toml`, `sentiview/…`), absolute imports | M |
| CQ-02 | Dead code / unused config | Low | `fetch_comments` (`youtube_fetcher.py:162-253`), `comments_to_texts` (`:397`), `build_cnn_bilstm`, `texts_to_padded`, `COMMENT_ORDER`, `CONFIDENCE_THRESHOLD`, `LABEL_MAP`, `PreprocessConfig`, `RAW_DATA`; `/api/demo` unused by the frontend | Noise | Delete or use | S |
| CQ-03 | config.py creates directories on import | Low | `config.py:20-22` | Side effects in tests and deploy | Create lazily in training scripts | S |
| CQ-04 | Mixed print/logging, unstructured logs | Low | `preprocess.py:254-288`, `dl_model.py` prints; emoji log lines | Hard to parse in production | Structured logging (JSON), request IDs | S |
| CQ-05 | ml_plots.py: untracked, writes /tmp, re-implements split, hardcodes 0.01/42 | Low | `ml_plots.py:52-59,120,159,183` | Unreproducible charts | Replace with the eval script (Stage 2) | S |
| CQ-06 | Partial type hints, no type checking | Low | Throughout | Bugs slip through | Add hints + mypy/pyright on the package | M |
| CQ-07 | No ESLint config (`next lint` prompts interactively) | Low | No `.eslintrc*` in `frontend/` | No frontend linting | Add ESLint + Prettier config | S |

### 4.9 Testing (TS)
| ID | Title | Sev | Evidence | Impact | Fix | Eff |
|---|---|---|---|---|---|---|
| TS-01 | No tests at all | High | No test files; pytest commented out in `requirements.txt:32` | Every refactor is risky | pytest unit + API tests (YouTube mocked) | M |
| TS-02 | No regression guard on model quality | High | — | Silent accuracy regressions | Gold-set regression test with a threshold | S (after Stage 2) |
| TS-03 | No lint/format/pre-commit/CI | Medium | No config files, no `.github/` | Inconsistent code; no automation | ruff + black, eslint + prettier, pre-commit, GitHub Actions | S |

### 4.10 DevOps / deployment (DO)
| ID | Title | Sev | Evidence | Impact | Fix | Eff |
|---|---|---|---|---|---|---|
| DO-01 | No Docker/compose/deploy config | Medium | — | Can't deploy reproducibly | Dockerfiles + compose; deploy targets | M |
| DO-02 | Unpinned dependencies; version skew already present | Medium | `requirements.txt` all `>=`; sklearn 1.6.1 pickle on 1.8.0 | Fresh installs may fail to load models | Pin to the versions in the venv (lock file); separate train/serve requirements | S |
| DO-03 | Model artefacts unversioned; DL pickles tracked in git, ML ignored | Medium | `git ls-files backend/saved_dl_models` shows 3 pkl tracked; `.gitignore:18-23` | Inconsistent; can't reproduce a given deploy | HF Hub (or LFS) with versioned releases + registry metadata | M |
| DO-04 | Disk nearly full | High (operational) | 5.2 GiB free (98% used) | Blocks installs, transformers, Docker builds | Free space outside the repo (pip/npm/HF caches, Docker images) before Stages 4/9; inside the repo nothing large is unused (§2) | S |
| DO-05 | `.env.example` missing | Medium | `README.md:51,72` | Setup fails for anyone else | Add `.env.example` (backend) and `frontend/.env.local.example` | S |
| DO-06 | Dev server settings in entrypoint; `--workers 4` advice | Low | `app.py:15-16,289-297` | 4× RAM; reload in production | Settings-driven entrypoint; one worker + job queue | S |

### 4.11 Docs (DC)
| ID | Title | Sev | Evidence | Impact | Fix | Eff |
|---|---|---|---|---|---|---|
| DC-01 | README outdated and inaccurate | Medium | "5-model ML ensemble" `README.md:3,34`; `cd youtube-sentiment` `:61`; `.env.example` `:51,72`; local DL training `:85-87`; structure omits `ml_plots.py`, `utils.py`, `logs/` | New users fail; misleading claims | Rewrite with measured numbers (Stage 9) | S |
| DC-02 | No model card / data card / architecture doc | Medium | — | Can't assess limitations | MODEL_CARD.md, DATA_CARD.md, architecture diagram | M |
| DC-03 | Repo hygiene: uncommitted UI change, untracked script and charts | Low | `git status` | Baseline is ambiguous | Decide commit or discard before tagging (Stage 0) | S |
| DC-04 | README says MIT but there's no LICENSE file | Low | `README.md:146` | Licence unclear | Add a LICENSE (and check the dataset licence) | S |

## 5. Edge cases checked (by code reading)
- **Comments disabled:** 403 from commentThreads; detected via message text (BE-04). It happens to work because the message contains "disabled".
- **Private / deleted / invalid ID:** `videos.list` returns no items → `ValueError('Video not found')` → 400. OK.
- **Quota exceeded:** on `videos.list` → `raise_for_status` → uncaught HTTPError → 500 with the key in the body (SC-01). On commentThreads → "API quota exceeded or forbidden" → 400 (wrong class).
- **Shorts:** supported (`/shorts/<id>`). **Live:** `/live/<id>` URLs rejected (BE-12). Live chat isn't comments (out of scope).
- **0 valid comments:** `ValueError` → 404 "No valid comments to analyze." OK, but empty-after-clean comments are still counted (MC-03).
- **Very long comments:** no cap (BE-14); DL truncates at seq_len; TF-IDF fine.
- **Consumer error mid-stream:** fetch thread blocks forever on the full queue (BE-04).
- **Age-restricted:** not verified; the API usually returns comments with an API key. Uncertain.

## 6. Measured dataset facts (`data/processed/comments_cleaned.csv`)
All computed in memory with `venv/bin/python` + pandas; nothing written. Scripts will be added as `scripts/data_profile.py` in Stage 2 for reproducibility.

| Fact | Value |
|---|---|
| Shape / columns | 125,519 × 2 (`comment_text`, `sentiment`) |
| Labels | neutral 43,869 (35.0%), negative 42,007 (33.5%), positive 39,643 (31.6%) |
| Nulls / exact duplicate texts / conflicting duplicates | 0 / 0 / 0 |
| Uppercase rows / non-ASCII rows / Devanagari rows | 0 / 0 / 0 |
| Character set | 62 chars: a–z, 0–9, space, ASCII punctuation (no emoji) |
| Rows with digits / punctuation | 26,732 / 41,789 |
| Words per comment | mean 15.8, median 12, p25 8, p75 19, max 111; 194 rows ≤2 words |
| Chars per comment | mean 81.9, median 63, min 8, max 450 |
| Empty after cleaning | 13 (ML cleaner), 12 (DL cleaner) |
| Duplicates after ML cleaning | 3,373 rows in 1,673 groups; 657 groups with conflicting labels |
| Val/train overlap (reproduced split, seed 42, 1%) | 27 of 1,256 val rows have an identical cleaned text in train |
| Rows containing stopword-list negations/intensifiers | xaina 264, chaina 397, please 1,558, dherai 633, ekdam 128, ekdamai 30 |

**Language mix** (lexicon method: ≥2 distinctive Romanized-Nepali or Romanized-Hindi marker words, or ≥1 in comments of ≤4 tokens; "code-mixed" if ≥40% of non-marker tokens are English dictionary words (`/usr/share/dict/words` + slang); "english" if ≥70% of tokens are dictionary words. Heuristic, ±a few points; "unclear" contains some missed NE/HI and misspelled English):

| Language | Rows | % | % neg / neu / pos |
|---|---|---|---|
| English | 98,093 | 78.15 | 33.4 / 34.9 / 31.7 |
| Unclear/other | 16,801 | 13.39 | 36.3 / 36.1 / 27.6 |
| Nepali | 4,766 | 3.80 | 28.4 / 26.8 / 44.8 |
| Nepali + English (code-mixed) | 3,970 | 3.16 | 20.2 / 39.8 / 40.0 |
| Hindi + English (code-mixed) | 918 | 0.73 | 53.5 / 34.0 / 12.5 |
| Hindi | 861 | 0.69 | 54.8 / 38.0 / 7.2 |
| NE/HI ambiguous (± English) | 110 | 0.09 | — |

**langdetect cross-check** (`DetectorFactory.seed=0`): random 3,000 rows → en 2,495 (83.2%), id 133, so 73, af 54, tl 38, sw 37, … On 500 lexicon-Nepali rows only 24.8% → en/ne/hi; on 500 lexicon-Hindi rows 20.2% (mostly `id`, `so`, `sw`, `tl`). Both the app's display filter and langdetect are unusable for Romanized NE/HI.

**Label noise:**
- Manual: 30 random rows per class (seed 11), judged by me. Clear mislabels: positive 4/30 (e.g. "underwhelming trailer i hope the movie is better", "oscar nomination?"), negative 7/30 (e.g. "this movie is a masterpiece … goosebumps", "samdanriddle and pole walker my idols and i will always watch fast and furious"), neutral 5/30 (e.g. "this is called a real blockbaster", "endgame finally beats avatar we won"). Total 16/90 ≈ 18% (95% CI ≈10–27%), plus ≈12 ambiguous rows (RIP/nostalgia, sarcasm, mixed). This is one judge's opinion; your review is needed.
- Model-based: TF-IDF word 1–2-gram + LogisticRegression, 5-fold out-of-fold → accuracy 80.67%. Given-label probability <0.10: 4,702 rows (3.7%); confident disagreement (given <0.15 and max >0.70): 5,910 (4.7%). In a 25-row sample of those, about half are real label errors (e.g. "cancer sucks ass" → neutral; "i swear if this movie is not under the comedy genre i'm going to be pissed" → positive).
- Systematic patterns: sad-but-appreciative/RIP comments → negative; questions → positive; praise → neutral.

**Topic (qualitative, from ~250 sampled rows):** dominated by Avengers/Endgame, Joker, Fast & Furious/Paul Walker, GTA VI trailer comments (English); CarryMinati vs TikTok (Hindi); Nepali politics/news, songs (Nepali).

**Existing model numbers (validation only, n=1,256, also used for selection):** LR 81.69%, SVM 82.80%, XGB 79.06%, ML ensemble 82.80% (macro-F1 0.8285) — `logs/train_ml.log:100-133`; BiLSTM 83.0% (from `dl_confusion_matrix.png`, 1,043/1,256; early-stopped on the same val at epoch 6 of 13, `dl_training_history.png`). ML+DL ensemble: **never measured.**

