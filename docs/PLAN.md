# Staged Improvement Plan
Every AUDIT.md ID appears in exactly one stage (see the index at the end). Each stage runs on branch `stage-N-<name>`, with small commits, and stops for your review.

**Global rules:** no deletions, long jobs (>5 min), large installs (torch/transformers/cleanlab) or big disk use without your OK; never print or commit `.env`, data or model files; no claim without a number.

## Stage 0 — Safety & baseline (`stage-0-baseline`)
**Goal:** a frozen, reproducible reference point. **Why first:** later stages need a before/after comparison and a rollback point.
- [x] 0.1 Resolve working-tree state (DC-03): commit the `index.js` edits, `ml_plots.py` and the chart PNGs (decided: commit), then `git tag v0-baseline`.
- [x] 0.2 Pin dependencies to the exact installed versions (DO-02): `requirements.txt` → `requirements/serve.txt` + `requirements/train.txt` with `==` (from `pip freeze`, trimmed to direct deps).
- [x] 0.3 `.env.example` (backend) and `frontend/.env.local.example`, with no values (DO-05).
- [x] 0.4 `scripts/smoke_test.py`: calls `/api/health` and `/api/analyze` for 2 fixed videos (one English, one Nepali; I propose them and **you approve before they are used**) × 3 modes at 500 comments; saves JSON to `baselines/stage0/` (gitignored; stores distribution, verdict, timing, sample comment IDs only). Also records server RSS and cold-start time (baseline for PF-04).
- [x] 0.5 Disk report (DO-04): in-repo, **no large unused model files remain** (RF/KNN/best files already gone). Candidates are outside the repo (pip cache, npm cache, `~/.cache/huggingface`, Docker): I'll list sizes with `du` and **delete nothing without approval**.

**Acceptance:** tag exists; `pip install -r requirements/serve.txt` resolves in a fresh venv (dry run: `pip install --dry-run`); smoke JSON files exist. **Verify:** `git tag -l v0-baseline`; `venv/bin/python scripts/smoke_test.py --start-server --port 8011 --out baselines/stage0` (the script starts and stops its own server). **Risks:** smoke test uses ~30 quota units. **Effort:** S (2–3 h).

### Stage 0 — done
**Changed (branch `stage-0-baseline`):**
- `9885c8f` committed the pending `index.js` hero cleanup, `ml_plots.py` and the 3 chart PNGs; **tag `v0-baseline`** points here.
- `8464c24` added `docs/AUDIT.md` and `docs/PLAN.md`.
- `fd219d8` pinned dependencies (`requirements/serve.txt`, `requirements/train.txt`, `requirements.txt` → both); added `backend/.env.example`, `frontend/.env.local.example`; README setup lines point to them.
- `scripts/smoke_test.py` + `scripts/smoke_videos.json` (refuses to call `/api/analyze` until `"approved": true`); `baselines/` gitignored.

**Verification results:**
- `pip install --dry-run -r requirements.txt` in the working venv: nothing to install, no conflicts; `pip check`: no broken requirements. A fresh-venv resolve was skipped to avoid downloading TensorFlow (~600 MB) on a nearly full disk.
- Health-only smoke run (`--start-server --port 8011 --health-only`, 0 quota): cold start **4.34 s** to healthy; **idle RSS 988.8 MB** (uvicorn + TF + both model families); `/api/health` → `ok`, `['ml_ensemble', 'dl_bilstm']`, 3 ms.
- Startup warnings: Keras skips loading the **optimizer** state (44 vs 48 variables), so model weights load fine, and this confirms the 277 MB file carries optimizer state (PF-04). sklearn `InconsistentVersionWarning` for the DL label encoder (1.6.1 → 1.8.0) (MC-10).
- Video vetting: `DpVTOhrbUgs` (from a 2022 article) is deleted or private. Romanized-Nepali share in the top-100 relevance-ordered comments (lexicon heuristic, approximate): Kale Keta Le 11%, Man Magan 14%, **Buwa Chora Podcast (Sandip Chhetri) 18%**, so the podcast was chosen. Nepali-language videos attract mostly English and Devanagari comments.
- **Baseline smoke run** (`baselines/stage0/`, local only; 2 videos × 3 modes, max 500, server's default `order=time`):

| Video | Mode | n analysed | pos / neg / neu % | verdict (shown "confidence") | wall s |
|---|---|---|---|---|---|
| Rick Astley (EN) | ml | 412 | 10.0 / 10.2 / 79.9 | neutral (0.80) | 2.47 |
| Rick Astley (EN) | dl | 412 | 26.7 / 11.7 / 61.7 | neutral (0.62) | 2.61 |
| Rick Astley (EN) | ensemble | 412 | 21.6 / 14.6 / 63.8 | neutral (0.64) | 1.55 |
| Sandip Chhetri podcast (NE) | ml | 355 | 39.4 / 7.9 / 52.7 | neutral (0.53) | 2.31 |
| Sandip Chhetri podcast (NE) | dl | 355 | 73.2 / 11.0 / 15.8 | positive (0.73) | 1.35 |
| Sandip Chhetri podcast (NE) | ensemble | 355 | 71.8 / 10.4 / 17.7 | positive (0.72) | 1.43 |

  Server: cold start 5.89 s, idle RSS 1,021 MB, peak 1,027 MB. All 6 calls returned HTTP 200.
- **Observations:** (1) ML and DL disagree strongly: on the Nepali video ML says 39% positive (verdict neutral) and DL says 73% (verdict positive); the ensemble follows DL (0.7 weight). Only the gold set (Stage 2) can say which is right. (2) **New finding:** the fetcher got 500 Rick Astley comments but only 412 were analysed. The API returns some comments with empty `textDisplay` and `textOriginal` (16 of 100 in a check page; likely sticker/GIF/media-only). They're dropped silently; added to Stage 1a.3 (report as skipped). (3) Analyses of ~400 comments finish in 1.3–2.6 s, too short for the `/api/health` probe (fires every 2 s) to test BE-01. Stage 1a must verify BE-01 with a larger run (e.g. 3,000 comments on Rick Astley, ~31 units).
- **Quota used in Stage 0: 40 units** (metadata checks 3, Nepali share 3, smoke run 33, empty-text check 1).
- **Disk drop 5.2 → 4.3 GiB:** files I created total <1 MB (`logs/` 208 KB, scripts, docs, scratchpad 48 KB). The drop matches a new **1 GB macOS swap file** (`/System/Volumes/VM/swapfile6`, created 21:45 during the audit's in-memory dataset analysis; swap in use 5.8 of 7.2 GB). macOS reclaims swap files when memory pressure drops or after a restart. Free space is 9.9 GiB as of this report.

**Disk report (read-only; nothing deleted; free space now 4.3 GiB):**

| Location | Size | Notes |
|---|---|---|
| `~/Library/Containers/com.docker.docker` | 23 GB | Docker Desktop VM disk; `docker system prune` / resetting it frees the most |
| `~/.npm` | 3.4 GB | npm cache (`npm cache clean --force`) |
| `~/Library/Caches/Google` | 3.2 GB | browser cache |
| `~/.cache/huggingface` | 3.1 GB | includes `xlm-roberta-base` (1.1 GB), **useful for Stage 4, keep** |
| `~/Library/Caches/pip` | 2.5 GB | `pip cache purge` |
| `~/.cache/uv` | 2.0 GB | `uv cache clean` |
| `~/Downloads` | 1.8 GB | personal files; review manually |
| `~/Library/Caches/Firefox`, VSCode ShipIt, Homebrew, cpptools, JetBrains | ~3.2 GB combined | app caches |
| In repo: `venv` 1.7 GB, `node_modules` 345 MB, DL models 280 MB, ML models 44 MB | — | all in use; no unused model files remain |

**Left over:** none for Stage 0. Questions 1, 2 and 5 under "Still open" are still unanswered (the replies contained template placeholders).

## Stage 1a — Critical fixes, no retrain (`stage-1a-fixes`)
**Goal:** fix bugs that make current outputs wrong, unsafe or misleading, without touching trained models. **Why now:** cheap and high impact; keeping the retrain out of 1a means any change in smoke-test output comes from the code fixes alone.
- [x] 1a.1 SC-01 + SC-02: key via `X-Goog-Api-Key` header; typed errors; never return `str(exc)`; log scrubbing filter (`youtube_fetcher.py`, `app.py`).
- [x] 1a.2 MC-01: per-model cleaners in ensemble (`predictor.py:predict`).
- [x] 1a.3 MC-03 (+ DA-08 interim): count Devanagari-only (and other non-Latin-only) comments as `skipped: unsupported script` instead of classifying empty strings; filter empty-after-clean; `skipped` counts by reason (including comments the API returns with empty text, e.g. 88 of 500 for Rick Astley); narrow spam regex (`preprocess.py`, `predictor.py`). Note: narrowing the spam regex changes only serving-time filtering; the ML model is retrained in 1b.
- [x] 1a.4 MC-04 + FE-06: replace `overall_confidence` with `net_score`, `agreement` (share of majority) and `mean_model_confidence`; honest wording in `ResultsDashboard.jsx`; fix tie handling.
- [x] 1a.5 BE-01: make `/api/analyze` a sync `def` (threadpool) as an interim fix.
- [x] 1a.6 BE-02: mock only when `DEMO_MODE=true`; `is_demo` flag; copy metadata.
- [x] 1a.7 BE-03: `order=COMMENT_ORDER` ('relevance').
- [x] 1a.8 FE-05: show each percentage once in the bar chart (`SentimentChart.jsx`).
- [x] 1a.9 BE-07 + BE-08 (pulled forward from S5, because 1a rewrote aggregation anyway): one aggregation path for both analyse functions; no second cleaning pass.

**Acceptance:** (a) a forced error (bad key/ID) returns no `key=` in the body: `curl … | grep -c key=` → 0; (b) `/api/health` answers in <1 s while an analysis runs (tested with a run long enough to probe, e.g. 3,000 comments); (c) DL in ensemble receives DL-cleaned text (assert in a test); (d) the response no longer contains `overall_confidence`; empty/spam comments are reported as skipped, not counted; (e) smoke tests rerun and diffed against Stage 0. **Verify:** `scripts/smoke_test.py --out baselines/stage1a && scripts/compare_smoke.py baselines/stage0 baselines/stage1a`; `curl -m 2 localhost:8000/api/health` during an analysis. **Risks:** low; no model files change. **Effort:** S–M (½–1 day).

### Stage 1a — done
- **Branch:** `stage-1a-fixes` (from `stage-0-baseline`). Commits: `6fa6819` fetcher (key in header, safe errors, relevance) · `023062f` skip reasons + spam narrowing · `3ef36b8` predictor (per-model cleaners, single aggregation, new metrics) · `c53c445` API (sync endpoint, demo/no-key, safe errors, log scrubbing) · `506f9eb` UI · `bb51a60` tests · `10dc861` smoke scripts · plus this docs commit.
- **Tests:** `venv/bin/python -m pytest -q tests` → 35 passed (no real models or network). `npm run build` → compiled successfully.
- **Acceptance:**
  - (a) Server started with a fake key; `POST /api/analyze` → HTTP 502 `{"error":"YouTube API returned HTTP 400."}`. `key=` in body: 0; key in body: 0; key in server log: 0 (a deliberate `GET /api/health?key=…` is logged as `key=<redacted>`). 0 quota.
  - (b) BE-01: 3 of 3 health probes answered during analysis, max 0.004 s (1,200 comments, relevance, 6.2 s run) and max 0.066 s (1,800 comments, `COMMENT_ORDER=time`, 7.9 s run). In v0 the probes took ≈ wall − 2 s (0.30–0.60 s), so they had been waiting for the analysis to finish.
  - (c) `tests/test_predictor.py::test_ensemble_gives_each_model_its_own_cleaned_text` passes.
  - (d) `overall_confidence` removed from API, schema and UI. Response now has `fetched_count`, `skipped` (by reason), `verdict_strength`, `net_score`, `agreement`, `margin_pp`, `mean_model_confidence`, `comment_order`, `is_demo`.
  - (e) `baselines/stage1a` vs `baselines/stage0`: see the table below.
- **Smoke comparison (500 comments; pos / neg / neu %):**

  | Video | Mode | Stage 0 (order=time) | Stage 1a (order=relevance) |
  |---|---|---|---|
  | Rick Astley | ml | 412 classified · 10.0 / 10.2 / 79.9 · neutral | 500 fetched, 464 classified, 36 skipped · 15.3 / 11.4 / 73.3 · neutral (clear, net +0.04) |
  | Rick Astley | dl | 26.7 / 11.7 / 61.7 · neutral | 22.2 / 15.1 / 62.7 · neutral (clear, net +0.07) |
  | Rick Astley | ensemble | 21.6 / 14.6 / 63.8 · neutral | 20.5 / 14.2 / 65.3 · neutral (clear, net +0.06) |
  | Sandip podcast | ml | 355 classified · 39.4 / 7.9 / 52.7 · **neutral** | 336 fetched, 256 classified, **66 Devanagari** + 13 no text + 1 empty skipped · 50.8 / 9.4 / 39.8 · **positive** (clear, margin 10.9 pp) |
  | Sandip podcast | dl | 73.2 / 11.0 / 15.8 · positive | 67.6 / 12.1 / 20.3 · positive (clear, net +0.56) |
  | Sandip podcast | ensemble | 71.8 / 10.4 / 17.7 · positive | 66.0 / 12.5 / 21.5 · positive (clear, net +0.54) |

  - Rick Astley isn't a clean comparison: a different sample (newest vs most relevant comments).
  - The podcast is mostly a control (all its comments are fetched either way), but relevance returned 336 threads vs 356 with time order.
  - The ML verdict on the podcast flipped from neutral to positive. The 66 Devanagari comments had been cleaned to empty strings and classified, and they inflated "neutral". That is direct evidence for MC-03/DA-08.
  - Ensemble differences mix two effects (MC-01 and skipping); the smoke test can't separate them, and it can't say which output is more correct (needs gold, Stage 2).
  - Wall times are 1.5–2.8 s in both runs. No speed claim is made.
- **New finding (BE-15):** with `order=relevance` the API stops paging early. On Rick Astley it returned 1,200 comments when 3,000 were requested, with no timeout (the API returned no next page). Requests above ~1,200 now silently get fewer comments; `fetched_count` shows it, but the UI doesn't explain it yet. Added to Stage 1b as 1b.4b, which needs your decision.
- **Behaviour changes to know:** a missing API key now gives 503 (it used to silently analyse mock data); mock data only with `DEMO_MODE=true`, with a banner. Emoji-only comments whose emoji the cleaner maps to a word (e.g. 😂 → "funny") are still classified; unmapped emoji-only comments are skipped as `no_usable_text`.
- **Quota used in 1a:** (a) 0 · (b) 13 + 19 = 32 · (e) 33 → **65 units**.

## Stage 1b — Retrain-dependent and robustness fixes (`stage-1b-fixes`)
**Goal:** fix the preprocessing bug that needs a retrain, plus fetcher robustness and config consistency.
- [x] 1b.1 MC-02: remove negations/intensifiers/`please` from `NEPALI_ROMAN_STOPWORDS`; copy the v0 ML artifacts to `saved_ml_models/v0/` (+44 MB) for comparison; **retrain ML (~20 min CPU with XGB; approved)**.
- [x] 1b.2 EV-05: prefit soft-voting wrapper (no refit) in `ml_models.py`, used by the retrain.
- [x] 1b.3 MC-06 + PF-02: deterministic display filter (script + lexicon), applied only to the top-N after sorting; bounded LRU.
- [x] 1b.4 BE-04 + BE-05: reason-based 403 handling, capped retries with backoff, producer stop event, `partial`/`stop_reason` in the response.
- [x] 1b.4b BE-15 (found in 1a): `order=relevance` stops early (1,200 of 3,000 requested on Rick Astley). **Decided: option B.** Stop, return `partial: true, stop_reason: relevance_exhausted`, and tell the user clearly in the UI that the sample is partial and why.
- [x] 1b.5 BE-06, BE-11, BE-12, MC-07, MC-09: single settings source; resilient health; URL patterns + ID validation; persist TF-IDF weights + write `model_meta.json` describing the trained DL model (seq_len read from the loaded model at startup and logged).

**Acceptance:** (a) unit check: `clean("yo video ramro xaina")` keeps `xaina`; (b) retrained ML val metrics logged next to v0's (val only; real comparison happens on gold in Stage 2); (c) Nepali samples appear for the Nepali smoke video; (d) a simulated quota-exceeded 403 returns HTTP 429/503 with a clear message, and a consumer error leaves no blocked fetch thread; (e) smoke tests rerun and diffed against Stage 1a. **Verify:** `scripts/smoke_test.py --out baselines/stage1b && scripts/compare_smoke.py baselines/stage1a baselines/stage1b`. **Risks:** ML retrain changes outputs (expected; v0 kept for rollback). **Effort:** M (1 day + retrain: measured 47.5 min).

### Stage 1b — done
- **Branch:** `stage-1b-fixes`, from `stage-0-baseline` after a fast-forward merge of `stage-1a-fixes` (`main` untouched). Commits:
  - `c5005ba` decisions
  - `583c738` stopwords + frozen v0 settings + fixed split (MC-02, MC-07)
  - `fc00956` PrefitSoftVoter + retrain tooling (EV-05)
  - `cfe8cc9` language word lists (MC-06)
  - `1d8d2dc` fetcher (BE-04, BE-05, BE-12, BE-15, BE-06)
  - `86ebf5e` wiring: partial notice, ml_meta, lazy sample filter, health (PF-02, BE-11)
  - `468ca4d` + `31c4311` DL metadata and DLConfig (MC-09)
  - `c5c550a` + `7343150` tests
  - `57deda7` val report
  - `596267c` smoke scripts
  - plus this docs commit.
- **Tests:** `venv/bin/python -m pytest -q tests` → 79 passed. `npm run build` → compiled successfully.
- **Retrain:**
  - Took 47.5 min, not the estimated ~20. XGBoost alone took 46 min, against 17 min for v0. Likely cause: CPU contention, since I ran the frontend build and tests at the same time. LR 14 s, SVM 21 s; the old 20-min `VotingClassifier.fit` refit is gone (EV-05).
  - Models: v0 backed up in `saved_ml_models/v0/` (44 MB); v1 in `saved_ml_models/v1/` (31 MB) and copied to the live folder. Rollback: copy `v0/*` back; the server reads `ml_meta.json` and uses the v0 cleaner.
- **Acceptance:**
  - (a) `clean("yo video ramro xaina")` keeps `xaina` (`tests/test_ml_fixes.py`).
  - (b) v0 vs v1 on the **same 1,256 validation rows**. The split was rebuilt exactly: v0 reproduces its logged 0.8169 / 0.8280 / 0.7906 / 0.8280. `reports/ml_val_v0_vs_v1.json`:

    | Model | v0 acc | v1 acc | v0 macro-F1 | v1 macro-F1 |
    |---|---|---|---|---|
    | LR | 0.8169 | 0.8145 | 0.8171 | 0.8148 |
    | SVM | 0.8280 | 0.8304 | 0.8283 | 0.8306 |
    | XGB | 0.7906 | 0.7978 | 0.7915 | 0.7984 |
    | Ensemble | 0.8280 | 0.8296 | 0.8285 | 0.8301 |

    - The paired bootstrap 95% CI of the ensemble difference is [−0.96, +1.27] pp for accuracy (macro-F1 similar), so there is **no measurable overall change**. That is expected: 78% of val is English and few rows contain the restored words.
    - Val rows containing a restored word: n = 31, 77.4% → 80.6% (too few to conclude anything).
    - Ensemble weights: v0 1/1/3 → v1 1/3/2 (LR/SVM/XGB).
    - Illustrative probe (not a metric): "yo video ramro xaina" P(neg) 0.04 → 0.61; "gaana ramro chaina yaar" 0.06 → 0.32.
    - **Caveat:** this val set is 1% of the training distribution and is also used for weight tuning. It is not the gold set (Stage 2).
  - (c) Nepali podcast, ensemble: 5 of 10 samples contain Romanized-Nepali marker words, and 2 are clearly Nepali (≥3 markers); the positive samples are still mostly English. Stage 1a didn't record markers, so there's no numeric before/after. The smoke script now records marker counts per sample (no text).
  - (d) Simulated quota-exceeded 403 mid-fetch → HTTP 503 "The YouTube API quota for this server is used up…", with no Google text and no key. In both that case and a model error mid-stream, the fetch thread exits (`tests/test_acceptance_1b.py`).
  - (e) Stage 1a → 1b smoke (Rick Astley 500 + podcast, relevance):
    - Every verdict is unchanged.
    - ML distribution moved by ≤2.3 pp; DL is unchanged on the podcast (same model).
    - Rick shows 466 vs 464 classified, a slightly different relevance sample from the API (26 vs 28 empty).
    - Stop reasons: Rick `max_reached`, podcast `all_fetched`; none partial.
    - Health probes ≤0.22 s.
    - Idle RSS 996 MB (Stage 1a: 958 MB).
- **DL facts (MC-09, `saved_dl_models/dl_meta.json`):** seq_len **64** (config said 150), tokenizer num_words 80,000 (config said 60,000), embedding 69,982×200, 14.5 M params, `mask_zero=False`, recurrent_dropout 0.2. `DLConfig` corrected.
- **Quota used in 1b:** 33 units (smoke rerun). The quota acceptance test is simulated (0 units).
- **Disk:** 9.8 → 8.3 GiB free during 1b. The repo accounts for ~75 MB (v0 + v1 model folders); I couldn't find the rest in the repo.

## Stage 2 — Evaluation foundation (`stage-2-eval`)
**Goal:** trustworthy numbers. **Why here:** every later model/data decision depends on them.
- [x] 2.1 EV-01 + DA-07: build a **gold set of ~500 real comments**: ~40 videos across categories (music, trailers, vlogs, news, tutorials, comedy, product reviews); target strata (decided): **Romanized NE 100 · NE-EN code-mixed 75 · Hinglish/Romanized HI 100 · English 100 · Devanagari NE 50 · Devanagari HI 25 · emoji-heavy/other 50** (= 500); deliberately include slang, sarcasm, negation, emojis and mixed. Devanagari is reported separately (DA-08): Stage 0 showed ~20% of comments on Nepali videos are Devanagari. Fetch with `order=relevance` (~80–150 quota units). **Only real fetched comments**: no synthetic or dataset text; every gold row has a real `comment_id`. Labels: positive/negative/neutral/**mixed** + language tag + flags (sarcasm, negation). A labelling guide goes in `docs/LABELING_GUIDE.md`. **Labelling method (changed 2026-12-11, replaces the blind-100 plan):** (1) An LLM annotator labels all gold comments following `docs/LABELING_GUIDE.md` (pass A); (2) a fresh subagent that sees only the guide and the items file labels all of them independently (pass B), without access to pass A or the first annotator's reasoning; (3) Cohen's κ between the passes, overall and per language group (`scripts/gold/agreement.py` → `reports/gold_v1_agreement.json`); (4) the owner resolves only the disagreements on the labelling page (`--mode resolve`: both labels shown as A/B in random order per item; keys A, B, or a different label); (5) the owner spot-checks 30 random agreed items weighted to Romanized Nepali and Hinglish (`--mode spotcheck`: Y = correct, or type the right label). If more than 4 of 30 are marked wrong, we revise the guide and relabel that language group. **Negative oversampling:** within each Latin-script stratum up to 35% of the sample was drawn from comments the v1 ML ensemble predicts as negative; predictions are kept in `data/gold/sample_meta_v1.json` and never shown to any labeller.
  - ToS-friendly storage (approved): commit only `comment_id, video_id, label, lang, flags` (`data/gold/gold_v1_labels.csv`); comment text lives in gitignored `data/gold/gold_v1_text.csv` and can be re-fetched by ID.
- [x] 2.2 EV-06: `eval/evaluate.py` reporting the **primary metric** (macro-F1 averaged over the groups Romanized NE, NE-EN mixed, Hinglish/Romanized HI and English, each weighted equally), plus overall and Devanagari metrics reported separately; accuracy, macro-F1, per-class P/R/F1, per-language metrics, confusion matrix, bootstrap 95% CI, calibration (ECE), latency per 1k comments; mixed rows reported separately. Output: `reports/eval_<model>_<date>.json` + markdown summary.
- [x] 2.3 Baselines: v0 ML, v0 DL, v0 ensemble (buggy), Stage-1b ML, DL, ensemble (fixed).
- [x] 2.4 Error analysis: `docs/ERROR_ANALYSIS.md`, with ≥50 errors categorised (negation, sarcasm, romanized vocabulary, mixed, label ambiguity, emoji).
- [ ] 2.5 EV-03: CIs everywhere; dev split policy (5-fold CV or a 10% dev split) for future tuning.
- [x] 2.6 EV-02: remove or replace unmeasured claims in README table, docstrings and meta description with eval numbers.
- [ ] 2.7 CQ-05: replace `ml_plots.py` with eval-script plots (written to `docs/img/`, not `/tmp`).

**Acceptance:** gold set ≥450 reviewed rows with every stratum at ≥90% of its target; `python -m eval.evaluate --model all` prints the primary metric (and overall macro-F1) with CI for all 6 configurations; per-language table present; no unmeasured claim left (`grep -rn "85-9\|~8[0-9]-" README.md backend` is empty). Cohen's κ between the two independent passes is reported (overall and per language); every disagreement is resolved by the owner; the 30-item spot-check has ≤4 wrong (otherwise revise the guide and relabel that group). **Risks:** both passes are model judgements and may share blind spots; the owner's resolution and spot-check are the human safeguard. **Effort:** L. **Needs you:** video choices, label review.

### Stage 2.1 — progress (2026-12-11)
- Video list approved with changes: 45 videos (incl. 6 negative-leaning: NE, HI, EN; 4 extra English: music, tutorial, gaming, vlog; 3 Nepali vlog/podcast). `scripts/gold/videos_v1.json`.
- Fetched 8,387 top-level comments, order=relevance, ≤200/video, 90 quota units (Stage 2 total ≈113). `scripts/gold/fetch_pool.py`.
- Sample: dropped 599 duplicates, 270 no-usable-text, 60 >600 chars, 13 identical to a training row, 4 spam, 2 empty; sampled 500 with ≤25/video and ≤40/channel (`scripts/gold/build_sample.py`).
- Agreement (n=500): sentiment κ = 0.812 (raw 88.8%, 56 disagreements; most common: A neutral / B positive, 36); language tag κ = 0.945. Per language group: en 0.861 (n=222), ne_rom 0.763 (106), ne_dev 0.940 (63), hi_rom 0.615 (55), ne_en_mix 0.802 (25), hi_dev 0.692 (18), other: all 11 agreed.
- **Shortfall:** the pre-tagger used for stratification over-predicted Nepali/Hindi, so by labelled language the set has hi_rom 55 (target 100), ne_en_mix 25 (75), hi_dev 18 (25), other 11 (50) and en 222 (100). The ≥90%-of-target acceptance is not met yet; a top-up sample is needed after review (decision for the owner).
- Owner review ready: 73 items to resolve (56 sentiment + 17 language-only disagreements), 30 spot-check items.
- 3.3 detection: 5-fold OOF TF-IDF+LR (accuracy 81.1%); 8,595 suspects (6.85%) → `data/processed/label_noise_v1.csv` (indices and labels only), counts in `reports/label_noise_v1.json`. Largest flows: positive→neutral 2,788, neutral→positive 1,621, negative→neutral 1,416.

### Stage 2.1 — owner review and follow-ups (2026-12-11)
- Owner resolved all 73 disagreements (pass A chosen 54×, pass B 19×; A/B shown in random order). Spot-check: **3 of 30 wrong** (hi_rom 2/10, ne_rom 1/10, others 0) — within the ≤4 threshold, so no group is relabelled.
- Items g101–g200 check: their pass-A labels were first written before the text had been read, then rewritten from the text. A fresh independent pass C (guide v0.1) gives κ = 0.845 vs pass A (91/100 identical) and 0.892 vs pass B; A-vs-B κ per 100-item batch is 0.799 / **0.895** / 0.683 / 0.859 / 0.832, so that batch is not worse than the others: no relabel. `reports/gold_v1_passC_101_200.json`.
- Guide v0.2: new rule 7 (Neutral vs Positive) derived from the resolutions (owner chose Neutral in 33 of 36 "neutral vs positive" disagreements).
- Rule 7 applied to the 2,788 positive→neutral noise suspects with a word list of explicit positive markers (`scripts/data/recheck_pos_to_neu.py`). Manual audit (seed 23, 40+40 rows): "no marker → neutral" correct 25/40, "marker → keep positive" correct 23/40. Estimated ≈ 60% of these suspects are neutral under rule 7, but the word list cannot tell which ones, so **no correction is applied automatically**; these rows need per-row relabelling in Stage 3.
- Top-up from the already-fetched pool (0 quota units), stricter tagging plus the video's language category, same caps and negative oversampling: 107 items. Two-pass agreement (guide v0.2): κ = 0.915, language κ = 1.0, 6 disagreements sent to the owner. By label: hi_rom +55, hi_dev +10, other +24, en +18, ne_en_mix +0.
- Totals after top-up (before the owner resolves the 6): en 239, ne_rom 104, ne_dev 62, hi_rom 110, ne_en_mix 29, hi_dev 28, other 35. **Still short:** ne_en_mix 29/75 (the pool's NE-EN comments sit on videos already at the 25-per-video cap) and other 35/50.

### Stage 2.2–2.4 — results (2026-12-11)
- Gold v1 final: 662 items (see DATA_CARD). `python -m eval.evaluate --model all` runs the 6 configurations in ~50 s on the M2 and writes `reports/eval_<config>_2026-12-11.json` and `reports/eval_baselines_2026-12-11.md`. Per-item predictions go to gitignored `data/gold/preds_<config>.csv`.
- Primary macro-F1 [95% CI]: v0 ML 0.579 [0.526, 0.624] · v0 DL 0.593 [0.543, 0.636] · v0 ensemble 0.585 [0.537, 0.626] · v1 ML 0.571 [0.520, 0.613] · v1 DL 0.593 [0.543, 0.636] · v1 ensemble 0.592 [0.541, 0.632]. **All six are inside each other's CIs**: the Stage-1 fixes did not measurably change accuracy on gold (they fixed correctness and reliability, not model quality). v0 DL = v1 DL exactly (same weights; the spam-rule change touches no gold row).
- Error analysis: `docs/ERROR_ANALYSIS.md`. Main finding: errors are mostly implicit praise/criticism. The strict-positive definition mismatch accounts for at most ~0.06 primary F1. Bare ❤ (U+2764) and 😢 are deleted by the cleaner (134/662 gold comments contain a bare ❤); this is an inference-only fix candidate.
- 2.6: README accuracy table and the `dl_model.py` docstring now cite gold numbers; the acceptance grep is empty.

### Stage 2b — relabelling for transformer fine-tuning (branch `stage-2b-relabel`, 2026-12-11)
- Emoji fix (plain ❤ U+2764, 😢 and 45 other forms; inference only). Paired bootstrap, v1 ensemble: dev −0.032 [−0.081, +0.009], test +0.010 [−0.023, +0.044]; no measurable effect either way. Kept as a correctness fix.
- Zero-shot multilingual transformer (XLM-R sentiment, no fine-tuning) vs app default (v1 ensemble), primary macro-F1: test 0.613 vs 0.582 (paired diff +0.031 [−0.033, +0.097]); dev 0.520 vs 0.619. Much better on English (0.708 vs 0.603) and Devanagari (0.703 vs 0.372), weaker on Romanized Hindi; ~58 s per 1k comments on CPU fp32 vs ~1 s.
- Gold split dev 149 / test 513; relabelling scope, validation and time estimate: `docs/RELABEL_PLAN.md`.

## Stage 3 — Data quality (`stage-3-data`)
**Goal:** cleaner, more representative training data. **Why after Stage 2:** gains must be measured on gold; the gold set must be excluded from training.
- [ ] 3.1 DA-06: complete `docs/DATA_CARD.md` (provenance answered: see Decisions → Labels).
- [ ] 3.1b *(first-pass heuristic 2026-12-15: `scripts/data/flag_synthetic.py` flags 1,038 rows → `reports/synthetic_flags_v1.csv`, row ids only; recall not measured yet)* **Synthetic rows:** some Nepali comments were generated with an LLM chatbot. Identify them with heuristics (e.g. template-like phrasing, unusually clean grammar/spelling, near-duplicate sentence frames, length/punctuation profile, vocabulary not seen in fetched comments) plus any original source files you can find; flag them in a side file (row index → flag), never by editing the CSV. **Measure training with vs without the flagged rows on the gold set** (primary metric ± CI) and keep whichever is better.
- [ ] 3.1c **Model-labelled rows are suspect:** where provenance can be traced (source files), mark rows as team-labelled vs model-labelled; prioritise model-labelled rows in the confident-learning review (3.3); report metrics with vs without them as in 3.1b.
- [ ] 3.2 EV-08: normalized-text dedupe; resolve 657 conflicting groups; guarantee no gold `comment_id`/near-duplicate text in training (MinHash or normalized match).
- [ ] 3.3 DA-03 *(detection done 2026-12-11, run in parallel with Stage 2 as requested; no retrain until the gold set is final)*: confident-learning pass (cleanlab, ~1 MB pure Python, **install needs OK**) on OOF probabilities; I review the top ~2,000 suspects and propose fixes, you spot-check 200; relabelled file kept as a new versioned CSV (original untouched).
- [ ] 3.4 DA-01 + DA-02: more Priority-1 data. **Hinglish:** look for public labelled datasets (e.g. SemEval-2020 Task 9 SentiMix) and check each licence before use (recorded in the data card). **Nepali / NE-EN:** our own YouTube collection + labelling (model-assisted proposal + your review). Rebalance labels within each language.
  - *(2026-12-18, branch `semeval-hinglish`)* SemEval-2020 Hinglish added: `build_trainset.py --semeval` → `data/train/stage4_new_include_semeval_f1.csv`, counts in `reports/trainset_stage4_new_include_semeval_f1.json`.
    - Owner spot-check of 30 relabels: 2 wrong (comparison tweets → Mixed; guide v0.5).
    - Cleaning shared with serving (`onnx_model.clean`: URLs, @mentions, "#", leading RT, trailing "…"); 7 of 662 gold comments change text, 0 change MuRIL's label.
    - Hinglish negative share capped at 45 % (was 57 % with all tweets): the whole "keep" group and 127 relabelled negatives dropped. Hinglish rows 1,990 → 9,527.
- [ ] 3.5 DA-04: training-time augmentation matching live input (case, emojis, repeated letters) **or** a serving normalizer that mirrors the dataset (decide by gold numbers); Devanagari handling decision (transliterate vs model support).

**Acceptance:** data card committed; overlap check reports 0 gold items in training; retrained ML on cleaned data evaluated on gold with CI; per-language label skew reduced (Hindi positive share reported before/after). **Risks:** relabelling is slow; diminishing returns. **Effort:** L. **Needs you:** provenance, review time, API quota.

## Stage 4 — Model upgrade (`stage-4-models`)
**Goal:** the best model **by gold-set numbers** at an acceptable CPU latency. **Why after Stage 3:** fine-tuning needs cleaned data and the gold set.
- **Latency constraint (owner, 2026-12-11):** zero-shot XLM-R base measured ~58 s per 1k comments on CPU (fp32, M2), far over the budget of ≤30 s per 2,000 comments (≤15 s per 1k). Stage 4 must include smaller/distilled multilingual models (e.g. DistilmBERT, multilingual MiniLM) and ONNX/int8 speed-ups, and choose the model by accuracy **and** latency, both measured.
- [ ] 4.1 Zero-shot benchmark on **Colab** (no local disk): `cardiffnlp/twitter-xlm-roberta-base-sentiment` (and one multilingual alternative) on gold.
- [ ] 4.2 Fine-tune on Colab GPU: XLM-R base, MuRIL, IndicBERT (and DistilmBERT for speed) on Stage-3 data; 5-fold or a dev split; save configs, metrics and seeds. **Needs Colab (free or Pro)**.
- [ ] 4.3 EV-04 + MC-11: decide ML ensemble members (likely drop XGB) and any blend weights on the dev split; keep the blend only if it beats the best single model by more than the CI.
- [ ] 4.4 MC-08 + EV-07: if BiLSTM stays, fix masking/attention/recurrent_dropout and make training a reproducible script; otherwise retire it (decision by numbers).
- [ ] 4.5b DA-08: proper Devanagari support. Compare (a) multilingual models on raw Devanagari, (b) transliteration to Roman script + the romanized model, on the gold Devanagari stratum; adopt the better one if it meets the latency/RAM goals, and stop skipping Devanagari comments.
- [ ] 4.5 DA-05: using gold "mixed" rows, decide between a 4th output class, a margin-based "mixed" flag, or nothing.
- [ ] 4.6 PF-04: export the chosen model to ONNX + int8 quantization; benchmark latency per 1k comments and RAM on your M2 and on a target free tier; save without optimizer state. **Local install of onnxruntime (~30–50 MB) needs OK; torch/transformers stay on Colab unless you approve ~2–3 GB locally.**
- [ ] 4.6b *(prep done 2026-12-15)* Pipeline:
  - `scripts/train/build_trainset.py` builds the training set: in-session labels, API labels at confidence ≥ 0.9, and the hard-English sample. Flags choose synthetic include/exclude, old/new labels and a fraction. The validation split comes from training data.
  - `scripts/train/finetune.py` trains one model, used both locally and on Colab. It resumes after a disconnect, uses class-weighted loss when a class is under 20 %, and exports ONNX + int8.
  - `notebooks/stage4_finetune.ipynb` runs the models on Colab (instructions in `docs/COLAB_STAGE4.md`).
  - `eval/onnx_predict.py` scores on gold and measures speed and RAM on the M2.
  - Pilot: `reports/stage4_pilot.md`.
- [ ] 4.6c *(2026-12-17: M2 done, container pending)* Quantization fix and gold comparison: `reports/stage4_models.md`.
  - **Quantization:** the default int8 export broke MuRIL (39 % agreement with fp32) and was lossy for XLM-R (93.5 %). `scripts/train/quantize.py` builds gentler variants; `scripts/train/quant_check.py` picks one per model on the training validation split and records it as `serve_file` in `onnx_meta.json`, which the server loader honours.
  - **Picks:**
    - MiniLM per-channel int8: 11 s per 2,000 comments, 714 MB.
    - MuRIL and XLM-R 8-bit weights with an int8 embedding table: 42 s and 47 s per 2,000, which is **over the 30 s budget** on the M2.
  - **Gold-test:** all three beat the v1 ensemble by +0.12 to +0.13 primary (significant) and do not differ from each other overall.
  - **Recommended:** MiniLM. MuRIL if the budget can be ~45 s.
  - **Still to do:** the 2-CPU / 2 GB container measurement and `docs/MODEL_SELECTION.md`.
  - **Decision (owner, 2026-12-18):**
    - MuRIL (`serve_file` = `model.w8_a8_e8.onnx`) is the app's default.
    - New budget: ≤ 45 s per 2,000 comments, ≤ 2 GB RAM; the default preset is 1,000 comments.
    - MiniLM stays as a fallback; the old ML + BiLSTM models are the last fallback.
    - Wired in on `stage-5-backend`: `ONNX_MODEL=muril,minilm`, tried in order.
    - The container measurement is deferred to deployment.
    - The comment limit is capped at 5,000 (`MAX_COMMENTS`; Latest presets 500 / 1,000 / 2,000 / 5,000). This replaces the 20,000 limit in 7.2 and BE-15.
  - **Decision (owner, 2026-12-23): Latest comments go up to 20,000 again** (`MAX_COMMENTS=20000`, `FETCH_TIMEOUT_SECONDS=300`), chosen with a slider (Latest 100 to 20,000, Top 100 to 1,200, step 100, default 1,000) that shows a time estimate per model.
    - The fetch buffer holds a whole run (one page per 100 comments), so fetching no longer waits for the model. Before, only 5 pages were buffered and the 120 s limit would have stopped a MuRIL run near 6,000 comments.
    - Finished jobs keep at most 100,000 comment rows in all (`MAX_STORED_COMMENTS`; oldest first, never the newest), besides the 50-job limit.
    - Measured on the M2 (20,000 latest comments, 17,823 analyzed, `max_reached`): MiniLM 95 s in all (fetch 72 s), peak RSS 892 MB; MuRIL v4 327 s in all (fetch 43 s), peak RSS 543 MB.
    - Disk cleanup: only the served files remain locally (plus MuRIL's `model.onnx`). XLM-R and the pilot are deleted; their scores are in `reports/`.
  - **Decision (owner, 2026-12-18, later): MuRIL v2** (v1 + relabelled SemEval Hinglish, same `w8_a8_e8` quantization) is the default: `ONNX_MODEL=muril_v2,muril,minilm`. Gold-test primary 0.738 vs 0.714 (not significant; Nepali-English mix −0.035); `reports/muril_v2_vs_v1.md`.
  - **Decision (owner, 2026-12-22): MuRIL v4** (v2 + DAPT on 74k unlabelled YouTube comments, 150 emoji tokens, 2,000 new YouTube labels once) is the default: `ONNX_MODEL=muril_v4,muril_v2,minilm`. Gold-test primary 0.769 vs v2 0.745 (P 0.87, just under the 0.9 bar of the pre-written rule, so not confirmed); 98 vs 115 errors on gold dev + test; Romanized Nepali −0.06 (n.s.). v3 (new rows ×2) was over-positive and rejected; a positive-logit bias did not help v3 or v4. `reports/muril_v4_vs_v2.md`.
  - **v5 data round (2026-12-23, not trained yet):**
    - 56 old training rows were relabelled to guide v0.6 by hand, out of 282 keyword candidates. Gold was not touched.
    - 1,800 new labels: 1,500 Romanized Nepali comments where v2 and v4 disagree or v4 is unsure, and 300 emoji-only comments. Second-pass kappa 0.90 (same annotator).
    - Owner spot-check of 30: 10 wrong at first, which was too high to train on.
    - **Guide v0.7** (owner decisions, 2026-12-23):
      - Mockery is negative only with an explicit insult.
      - Pleas for a named person are positive.
      - Like, subscribe and milestone calls are neutral.
      - Emoji-only: love or praise is positive, laughter or smiles are neutral, a mix of feelings is neutral, anger is negative. Same rule in the app lexicon.
      - Gold unchanged.
    - v0.7 applied to all training rows: 408 changed (41 by the emoji rule, 367 of 1,360 keyword candidates read by hand); `reports/labels_v07.json`.
    - Spot-check answers set to the owner's decisions: 6 of 30 wrong.
    - Trainset: `stage4_new_include_semeval_r07_v3_v5_f1.csv` (52,290 train / 5,811 val), new rows once. Older trainsets rebuild byte-identical.
    - Second spot-check of 30 unseen items (20 ne_rom, 10 emoji-only): 9 wrong at first. After the owner's fixes, 6 are wrong: 2 emoji slips and 1 language answer were corrected, and 🎉 🥳 were added to the love/praise emojis (guide and app lexicon). Applied in the trainset.
    - Colab steps: `docs/COLAB_STAGE4.md` (MuRIL v5). Details: `reports/v5_prep.md`.
    - **Result (2026-12-23): v5 not kept.** Gold-test 0.746 vs v4 0.769 (P 0.11). Romanized Hindi was −0.094, with the paired CI below 0; Romanized Nepali was +0.027 (n.s.). The switch rule failed (a) and (b). Owner decision: keep v4 as the app model; model work is paused. `models/stage4/muril_v5` was deleted locally. Report: `reports/muril_v5_vs_v4.md`.
- [ ] 4.7 **Learning curve** (after the full fine-tune): retrain the best model on `--frac 0.5` of the relabelled training part and compare with `1.0`.
  - Same seed and the same validation split; scored on gold-test with a paired bootstrap (`eval/paired.py`).
  - If going from 50 % to 100 % gains less than the CI, more labelling is not the bottleneck: stop relabelling and spend effort on the model or the data mix.
- [ ] 4.8 **Self-training** (after 4.7):
  1. The best model predicts the ~68k API-route training rows that were not relabelled (`in_sample = 0` in the scope).
  2. Keep predictions above a confidence threshold. Choose the threshold on the **training validation split, never gold**: the lowest threshold whose validation precision is at least that of the relabelled labels, per class.
  3. Add the kept pseudo-labels to the training set and retrain with the same seed.
  4. Compare with the model without pseudo-labels on gold-test (paired bootstrap). Keep self-training only if the gain is above the CI and English does not regress.
- [ ] 4.9 **Seed variance** (final comparison, not the pilot): re-run the top 2 models with a second seed (43). Bootstrap CIs cover only the sampling of the test set, not training randomness. Report both seeds and their mean. Call one model better only if it wins on both seeds and the gap exceeds the seed-to-seed spread.

**Acceptance:** comparison table on gold (primary metric ± CI, overall macro-F1, per-language F1 incl. Devanagari, English no worse than the Stage 2 baseline beyond the CI, latency/1k, RAM, size) for every candidate; default model chosen and justified in `docs/MODEL_SELECTION.md`; chosen model fits the deployment budget: **CPU-only, ≤2 GB RAM, ≤30 s for 2,000 comments** measured on a CPU-only environment limited to 2 GB (e.g. a Docker container with `--memory=2g --cpus=2`), since the host is chosen in Stage 9. **Risks:** transformer CPU latency may be too high for 20k comments, so cap the public max or use a hybrid (fast model for bulk, transformer for samples), decided by numbers. **Effort:** L. **Needs you:** Colab, RAM/latency budget, disk.

## Stage 5 — Backend architecture & performance (`stage-5-backend`)
**Goal:** maintainable, concurrent, observable backend. **Why here:** model interface from Stage 4 is known; it can run in parallel with Stage 3/4 if preferred. **Scope (decided): lightweight.** Only what the free live demo needs; no extra infrastructure (no Redis, no separate worker or DB). Items below are trimmed to that when we get there.
- [ ] 5.1 CQ-01 + CQ-03: proper package (`backend/sentiview/…`, `pyproject.toml`), no sys.path hacks, no import side effects.
- [ ] 5.2 MC-10: model registry: `models/<name>/<version>/` holding the model, cleaner config JSON, tokenizer JSON and `model_meta.json` (metrics, data hash, library versions); no pickled custom classes.
- [ ] 5.3 BE-09: Pydantic v2 throughout (+ `pydantic-settings` only if it stays simple). (BE-07/BE-08 were done in Stage 1a.)
- [ ] 5.4 Progress for the demo: in-process only (e.g. one SSE endpoint fed by the existing fetch job), and only if the demo needs it; no Redis or queue service.
- [ ] 5.5 PF-01, PF-03: micro-batched inference with one long-lived executor; remove the useless threading; benchmark before/after.
- [ ] 5.6 SC-03 + SC-05: per-IP rate limit (e.g. `slowapi`), daily quota budget guard, per-video result cache (TTL ≤ policy limit, results only, no raw comments beyond what's needed), tightened CORS.
- [ ] 5.7 CQ-04 + DO-06: structured JSON logging with request IDs; settings-driven entrypoint, one worker.
- [ ] 5.8 BE-14: text length cap for inference.

### Stage 5 — progress (2026-12-16, branch `stage-5-backend` from `stage-7a-frontend`)
- **Transformer serving:** `backend/src/onnx_model.py` loads any `models/stage4/<name>/` folder (`model.int8.onnx` + `tokenizer.json` + `onnx_meta.json`) with onnxruntime + tokenizers only. Chosen by the `ONNX_MODEL` setting. The request model `auto` (new default) uses it when loaded; otherwise, or if loading fails, the old ML + BiLSTM models are used. When the transformer loads, the old models are loaded only if a request asks for them.
- Padding uses the tokenizer's real pad token. With the fp32 model, batched output equals one-by-one output exactly; the int8 model changed about 2 % of labels between batch 32 and one-by-one (activations are quantized per batch), hence batch size 1 below.
- **5.4 Progress:** `POST /api/jobs` starts a job; `GET /api/jobs/{id}/events` streams `started`, `fetched`, `classified`, then `done` / `failed` / `cancelled` (SSE, replay with Last-Event-ID); `DELETE` cancels; `MAX_CONCURRENT_JOBS` (default 2) → 429 when full. In-process only (`backend/jobs.py`). The landing page's loading screen shows real counts, a progress bar and a Cancel button instead of the fake timer.
- **6.1 Per-comment results:** `GET /api/jobs/{id}/comments` (text, likes, date, label, confidence, scores, `language_approx`; `page`, `page_size` ≤ 200, filters `label`, `language_approx`, sort `original` / `likes` / `confidence`). `POST /api/analyze` also returns a `job_id` for this.
- **Language tags are approximate and not shown in the UI (owner, 2026-12-16).** `language_approx` is a word-list guess (`lang_markers.guess_language`) that matches the gold tags for en 46 %, hi_rom 88 %, ne_en_mix 69 %, ne_rom 58 %. Use it only for filters and analysis. Anywhere it is shown, label it "approx.".
- **Same inference for gold and users:** `eval/onnx_predict.py` and the server both use `backend/src/onnx_model.py` (same normalisation, tokenizer pad token, truncation) with batch size 1. Batch 1 makes each comment's scores independent of how comments are grouped, and on the pilot it was as fast as batch 32 (10.9 s per 2,000 comments, 2 threads).

**Acceptance:** two concurrent analyses complete, and health stays <200 ms during them; SSE stream shows monotonic progress; inference time per 1k comments improved vs the Stage 4 benchmark (number reported); 429 returned after the configured limit; `python -c "import sentiview"` works from the repo root. **Effort:** L.

## Stage 6 — Better results & features (`stage-6-features`)
**Goal:** richer, more honest insights.
- [ ] 6.1 BE-10: per-comment predictions (paginated) with text, likes, published date, label, scores, language.
- [ ] 6.2 MC-05: margin-based sample selection (no low-margin or likely-mixed), like-aware ranking, minimum length.
- [ ] 6.3 Like-weighted distribution and net sentiment score alongside the raw ones.
- [ ] 6.4 Comment explorer (filters: sentiment, language, min likes, search); sentiment over time; top keywords per sentiment (from TF-IDF or attention-free counts); language breakdown; CSV export (with author attribution per policy).
- [ ] 6.5 Compare two videos.
- [ ] 6.6 BE-13: optional reply analysis with a quota guard.
- [ ] 6.7 FE-13, FE-14: show all samples with likes; correct coverage metric.

**Acceptance:** API returns per-comment data for 2,000 comments in <2 MB; explorer filters work; CSV opens in Excel; tests cover aggregation math. **Effort:** M–L.

## Stage 7 — Frontend UX (`stage-7-frontend`)
- [ ] 7.1 FE-03: subtitle, how-it-works line, example-video buttons, plain-language tags.
- [ ] 7.2 FE-02 + BE-15: the UI offers two sample types: **"Top comments (most relevant, up to ~1,200)"** and **"Latest comments (up to 20,000)"**, each with its own presets and time estimates from the Stage 4/5 benchmarks.
- [ ] 7.3 FE-04: real progress bar from SSE; cancel button.
- [ ] 7.4 FE-01: simplified model choice (default and "fast"), labels from measured numbers only.
- [ ] 7.5 FE-07: AbortController + timeout + safe error parsing; URL validation as you type (same patterns as BE-12).
- [ ] 7.6 FE-08, FE-09: accessibility (labels, roles, focus, aria-live, contrast ≥4.5:1) and mobile at 360 px.
- [ ] 7.7 FE-10: move inline styles to Tailwind and components.
- [ ] 7.8 FE-11, FE-12: next.config cleanup, `next/font`, OG/Twitter meta, favicon.

**Acceptance:** Lighthouse (mobile) accessibility ≥95, SEO ≥90; axe DevTools shows no serious issues; manual check at 360 px and 1440 px; `npm run build` has no warnings. **Effort:** M.

### Stage 7a — model-independent part (branch `stage-7a-frontend`, 2026-12-16)
- Done: 7.1 (subtitle, how-it-works line, example videos EN/NE/HI, plain tags); 7.2 without time estimates (API takes `order`; Top 200/500/All ~1,200, Latest 500/2,000/5,000/20,000); 7.5 URL check as you type (shared test cases with the backend) and safe error parsing; 7.6 on the landing page (labels, keyboard, focus, `lang`, skip link, reduced motion, contrast, 360 px).
- axe (360 px and 1440 px): no issues on the landing page except low-contrast subtitles in the model selector, left for 7.4.
- Waiting for Stage 4/5: model choice and labels (7.4), time estimates (7.2), progress bar (7.3). Not started: 7.7, 7.8, Lighthouse run.

## Stage 8 — Testing & code quality (`stage-8-quality`)
- [ ] 8.1 TS-01: pytest unit tests (cleaner incl. negation/spam/emoji, URL parsing, aggregation, sample selection, error mapping) and API tests with YouTube mocked (`respx`/`responses`); target ≥80% coverage on the package.
- [ ] 8.2 TS-02: gold-set regression test: fails if macro-F1 drops >1 pp below the recorded value (marked `slow`, runs on demand/CI with cached model).
- [ ] 8.3 TS-03 + CQ-07: ruff + black, eslint + prettier, pre-commit, GitHub Actions (lint + unit tests on PRs; no model download in default CI).
- [ ] 8.4 CQ-02: remove dead code.
- [ ] 8.5 CQ-06: type hints + mypy on the package.

**Acceptance:** `pytest -q` green; `ruff check . && black --check .` clean; `npm run lint` clean; CI green on a PR. **Effort:** M.

### Stage 8 basics (branch `stage-7a-frontend`, 2026-12-16)
- 8.3 partly done: ruff + black (`pyproject.toml`, line length 110), eslint + prettier, `.github/workflows/ci.yml` (lint + tests on every push; installs `requirements/ci.txt`, no models). Whole repo formatted in one commit; before merging another branch, run `ruff check --fix . && black .` on it to avoid format conflicts. Not done: pre-commit, 8.1/8.2/8.4/8.5.

## Stage 9 — Deployment & docs (`stage-9-deploy`)
- [ ] 9.1 DO-01: Dockerfiles (slim CPU backend with ONNX runtime; Next.js standalone) + docker-compose. **Docker images need ~2–4 GB of disk, so free space first (DO-04).**
- [ ] 9.2 DO-03: models on Hugging Face Hub (versioned), downloaded at start; no models in git (stop tracking `saved_dl_models/*.pkl`, after asking).
- [ ] 9.3 Choose a free backend host (check current free-tier limits of HF Spaces, Render, Railway, Fly.io, etc. against the ≤2 GB RAM goal) and deploy; frontend on Vercel (free); env config; key restrictions.
- [ ] 9.4 SC-04: privacy policy page, YouTube attribution and links, author display, cache-retention policy, all checked against the current YouTube API Services policies.
- [ ] 9.5 SC-06: document model trust/provenance (remaining pickles, if any).
- [ ] 9.6 DC-01, DC-02, DC-04: honest README for job/internship applications: live demo link, measured metrics (from `reports/`), a **"What I audited and fixed"** section (from AUDIT/PLAN, with before/after numbers), **credit to the original college team**, architecture diagram, MODEL_CARD.md, DATA_CARD.md link (incl. synthetic/model-labelled data caveats), demo GIF, LICENSE; FE-15: move training charts into docs.

**Acceptance:** `docker compose up` works from a clean clone; public URL works end to end; README numbers match `reports/`; model card lists the gold-set metrics per language and known limitations. **Effort:** M.

## Dependency graph
```
S0 ─▶ S1a ─▶ S1b ─▶ S2 ─▶ S3 ─▶ S4 ─┐
              │       │              ├─▶ S7 ─┐
              │       └────────▶ S8  │       ├─▶ S9
              └──▶ S5 ─▶ S6 ─────────┘       │
                          S8 ────────────────┘
```
(S5 can start after S1b and run in parallel with S3/S4; S7 needs S4's numbers for model labels and S5's SSE for progress; S8's regression test needs S2.)

## Quick wins (<1 h each)
SC-01 key header + no `str(exc)` · MC-01 per-model cleaners · BE-03 relevance order · BE-02 honest mock · BE-01 `def` instead of `async def` · MC-04/FE-06 rename and recompute confidence · FE-05 remove repeated % · PF-03 remove threading · MC-06 seed langdetect (interim) · DO-05 `.env.example` · FE-11 next.config cleanup · BE-06 one MAX_COMMENTS.

## ID → stage index
S0: DC-03, DO-02, DO-04, DO-05 · S1a: SC-01, SC-02, MC-01, MC-03, MC-04, FE-06, BE-01, BE-02, BE-03, FE-05, BE-07, BE-08 · S1b: MC-02, EV-05, MC-06, PF-02, BE-04, BE-05, BE-15, BE-06, BE-11, BE-12, MC-07, MC-09 · S2: EV-01, EV-02, EV-03, EV-06, DA-07, CQ-05 · S3: DA-01, DA-02, DA-03, DA-04, DA-06, EV-08 · S4: MC-08, MC-11, EV-04, EV-07, DA-05, DA-08, PF-04 · S5: MC-10, BE-09, BE-14, PF-01, PF-03, SC-03, SC-05, CQ-01, CQ-03, CQ-04, DO-06 · S6: MC-05, BE-10, BE-13, FE-13, FE-14 · S7: FE-01, FE-02, FE-03, FE-04, FE-07, FE-08, FE-09, FE-10, FE-11, FE-12 · S8: TS-01, TS-02, TS-03, CQ-02, CQ-06, CQ-07 · S9: DO-01, DO-03, SC-04, SC-06, DC-01, DC-02, DC-04, FE-15. Won't fix: none.

## Decisions (answered 2026-12-10)
- **Hardware:** Colab free tier only; you'll free ~10 GB of disk before Stage 4.
- **Deployment:** free hosting only; frontend on Vercel. **Backend host undecided** (HF Spaces' free tier may now require PRO for compute Spaces), decided in Stage 9. Design goals: CPU-only, ≤2 GB RAM, ≤30 s per 2,000 comments.
- **Key:** never publicly deployed, so no rotation needed; you're restricting the key to YouTube Data API v3 yourself.
- **Mixed class:** decided by Stage 4 numbers.
- **BiLSTM:** dropped if a transformer beats it on the gold set beyond the confidence interval.
- **Smoke-test videos:** I choose and show you before use.
- **Baseline:** commit the pending `index.js` changes, chart PNGs and `ml_plots.py`, then tag `v0-baseline`.
- **Gold set:** 150–300 quota units approved; commit only comment IDs + labels. *Changed 2026-12-11:* instead of the owner labelling a blind 100, two independent model passes label all items; the owner resolves disagreements and spot-checks 30 agreed items (method in 2.1).
- **Retrain:** ML retrain approved (Stage 1b), v0 models kept as backup; report val numbers before vs after (val is not the gold set).
- **Relevance cap (BE-15):** option B. Stop at the API's relevance limit and tell the user the sample is partial and why. Stage 7 offers "Top comments (most relevant, up to ~1,200)" and "Latest comments (up to 20,000)".
- **Labels / data provenance (Q1, answered 2026-12-11):** mixed. Many rows were labelled manually by the original team, many by an unknown model, and **some Nepali comments were generated with an LLM chatbot** (synthetic text, not real YouTube comments). Consequences: Stage 3 identifies synthetic rows (heuristics + any original source files), measures training with vs without them on gold, and treats model-labelled rows as suspect; the gold set contains only real fetched comments. Details in `docs/DATA_CARD.md`.
- **Goal (Q2, answered 2026-12-11):** originally a college team project; now a **portfolio project for job/internship applications**. Priorities: a free live demo; an honest README with measured numbers, a "what I audited and fixed" section and credit to the original team; clean, tested code. Stage 5 stays lightweight (no infrastructure beyond what the demo needs).
- **Languages (answered 2026-12-10):** support English, Nepali, Hindi and code-mixed (Hinglish, Nepali-English).
  - Priority 1 (the project's differentiator): Romanized Nepali + Nepali-English code-mixed; Hinglish (Romanized Hindi + Hindi-English code-mixed).
  - Priority 2: English (must not regress); Devanagari Nepali and Hindi (low priority: handle gracefully, don't optimize for it).
  - Gold set (~500): Romanized NE 100, NE-EN mixed 75, Hinglish/Romanized HI 100, English 100, Devanagari NE 50, Devanagari HI 25, emoji-heavy/other 50.
  - **Primary model-selection metric:** macro-F1 averaged across the Priority-1 groups + English, each weighted equally (not overall accuracy). Overall and Devanagari metrics reported separately.
  - Data: Hinglish from public labelled datasets (e.g. SemEval-2020 SentiMix) after licence checks; Nepali from our own collection + labelling (Stage 3).

## Still open
None at the moment.
