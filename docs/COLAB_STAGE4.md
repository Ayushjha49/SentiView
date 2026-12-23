# Running the Stage 4 fine-tune on Colab

The notebook `notebooks/stage4_finetune.ipynb` fine-tunes three models on a free T4 GPU, one after another:
- `minilm`: Multilingual-MiniLM-L12-H384, the small distilled model
- `xlmr`: xlm-roberta-base
- `muril`: MuRIL base

All three use seed 42 and the same data. Training checkpoints stay on Colab's local disk (`/content/ckpt/<name>`); when a model finishes, only its final files (`model.onnx`, `model.int8.onnx`, `tokenizer.json`, `onnx_meta.json`, `metrics.json`, `train.log`, `done.flag`) go to your Google Drive and the local checkpoints are deleted. Expect about 3 hours in total; a disconnect loses the progress of the model that was training.

## One-time setup (about 5 minutes)
1. **Build the training file.** On your Mac, in the project folder, run:
   `venv/bin/python scripts/train/build_trainset.py`
   This writes `data/train/stage4_new_include_f1.csv`. The file contains comment text, so it stays out of git.
2. **Create the Drive folder.** Open drive.google.com, then New → Folder → `SentiView`. Inside it, create another folder named `stage4`.
3. **Upload two files to `SentiView/stage4`.** Drag them in from Finder:
   - `data/train/stage4_new_include_f1.csv`
   - `scripts/train/finetune.py`
4. **Upload the notebook to the same folder.** Drag in `notebooks/stage4_finetune.ipynb`.

## Running it
1. In Drive, **double-click `stage4_finetune.ipynb`**. If it opens as text, choose **Open with → Google Colaboratory** instead. If Colab isn't listed, click "Connect more apps", search for "Colaboratory", install it, and try again.
2. In the Colab menu, choose **Runtime → Change runtime type**, select **T4 GPU**, then **Save**.
3. Choose **Runtime → Run all**.
4. When Colab asks to **connect to Google Drive**, click **Connect to Google Drive**, pick your account and click **Allow**. Cell 3 continues after that.
5. Cell 2 installs the tested versions and prints them (python, torch, transformers, …, GPU). It stops with **VERSION CHECK FAILED** if a version is wrong, the `kernels` package is still there, or torch can't see the GPU.
6. Keep the tab open; you don't need to watch it. Each model prints `=== name ===`, then its output appears live in cell 7 (also saved as `train.log` in the model's Drive folder). At the end of each model you should see `CPU check passed` and `ONNX check passed`.
7. **If it disconnects** (free Colab stops after a few hours or when idle): click **Reconnect**, then **Runtime → Run all** again. Finished models are skipped and the unfinished one starts again from the beginning (its checkpoints were on the disconnected machine).
8. When cell 8 shows the comparison table, it's done. The table is also saved as `SentiView/stage4/comparison.csv`.

**Optional pilot first.** In cell 4, set `PILOT = True` before Run all. That trains 1 epoch of `minilm` only, which takes about 10 minutes.

## MuRIL v3 (new YouTube labels ×2, emoji tokens, optional DAPT)
Same Google account and Drive folder as v2: `MyDrive/SentiView/stage4_semeval`. v2's files there are not touched; v3 writes to new folders (`models/muril_v3/`, `dapt_v3/`).

1. **On your Mac**, in the project folder, build the two input files (both contain comment text, so they stay out of git):
   ```
   venv/bin/python scripts/train/build_trainset.py --semeval --v3pool --v3-repeat 2
   venv/bin/python scripts/data/dapt_corpus.py build
   ```
   The first writes `data/train/stage4_new_include_semeval_v3x2_f1.csv`: the 2,000 new YouTube labels appear twice in the train split, never in val. The second writes `data/dapt/dapt_corpus.txt`, about 74k unlabelled comments for DAPT. Both are already built; rerun them only if labels or comments change.
2. **Upload these 6 files to `MyDrive/SentiView/stage4_semeval`**, replacing older copies with the same name:
   - `data/train/stage4_new_include_semeval_v3x2_f1.csv` (about 7 MB)
   - `data/dapt/dapt_corpus.txt` (about 5 MB)
   - `scripts/train/finetune.py` (now has `--init`)
   - `scripts/train/dapt.py` (new)
   - `scripts/train/emoji_tokens.json`
   - `notebooks/stage4_finetune.ipynb` (now has a DAPT cell)
3. **Open the notebook from that folder** and set cell 4 to exactly this:
   ```
   DRIVE_DIR = '/content/drive/MyDrive/SentiView/stage4_semeval'
   LOCAL_CKPT = '/content/ckpt'
   DATA_FILE = 'stage4_new_include_semeval_v3x2_f1.csv'
   MODELS = ['muril']
   EPOCHS = 3
   SEED = 42
   PILOT = False
   RUN_TAG = '_v3'
   EMOJI_TOKENS = 'emoji_tokens.json'
   DAPT = True
   DAPT_CORPUS = 'dapt_corpus.txt'
   DAPT_MINUTES = 55
   DAPT_BS = 32
   ```
4. **Runtime → Change runtime type → T4 GPU, then Runtime → Run all.** Expect about 1¼ hours: about 5 minutes of installs, then DAPT (cell 6, about 20–40 minutes, never more than 55), then the fine-tune (cell 7, about 20 minutes plus export).
   - Cell 6 prints `emoji tokens: 150 added (0 already known)`, then a GPU check: `GPU check: micro-batch 32 x 128 tokens: {… 'estimated_peak_gib': …}` and `batch: 32 x 1 accumulation = 32 effective`. If 32 doesn't fit in 12 GB, it tries 16 (then `16 x 2 accumulation`), which is slower but trains the same way. Then come `held-out masked-LM loss before: …`, training progress, `… after: …` (the "after" value should be clearly lower) and `GPU memory: peak … GiB`.
   - Cell 7 prints `emoji tokens: 0 added (150 already known)`: the tokens came from DAPT, with their trained embeddings. A load report listing only `classifier.weight` and `classifier.bias` as MISSING is expected. At the end you should see `CPU check passed` and `ONNX check passed`.
5. **What lands on Drive:**
   - `stage4_semeval/dapt_v3/`: `final/` (DAPT encoder + tokenizer, about 1 GB), `dapt_metrics.json`, `dapt.log`, `done.flag`
   - `stage4_semeval/models/muril_v3/`: `model.onnx`, `model.int8.onnx`, `tokenizer.json`, `onnx_meta.json`, `metrics.json`, `train.log`, `done.flag`

   Checkpoints stay on Colab's local disk (`/content/ckpt/…`) and are deleted after each step. Drive needs about 2.5 GB free.
6. **If it disconnects:** Reconnect, then Run all again. If `dapt_v3/done.flag` exists, DAPT is skipped and its checkpoint is copied back from Drive; otherwise DAPT starts again. A finished model (`done.flag` in its folder) is skipped.
7. **Bring back:** download `model.onnx`, `tokenizer.json`, `onnx_meta.json`, `metrics.json` and `train.log` from `models/muril_v3/` into `models/stage4/muril_v3/` on the Mac. Also download `dapt_v3/dapt_metrics.json` into the same folder (its numbers go in the report). Then `scripts/train/quantize.py` makes the `w8_a8_e8` file as for v1 and v2.

**Without DAPT** (for a comparison): set `DAPT = False` and `RUN_TAG = '_v3nodapt'`. Everything else stays the same.

## MuRIL v4 (v3's DAPT + emoji tokens, new YouTube labels once)
v3 leaned too far towards Positive (`reports/muril_v3_vs_v2.md`, `reports/v3_positive_bias.md`). v4 changes one thing: the 2,000 new YouTube labels appear **once** in the train split, not twice. It reuses v3's DAPT encoder, which already has the emoji tokens, so DAPT does not run again. Use the same Drive folder, `MyDrive/SentiView/stage4_semeval`. v4 writes only to `models/muril_v4/`.

1. **Check Drive first.** `stage4_semeval/dapt_v3/` must still hold `final/` and `done.flag` from the v3 run. If it is gone, set `DAPT_FROM = None` in step 3: DAPT then runs again into `dapt_v4/` (about 7 minutes plus loading), with the same corpus and seed.
2. **Upload these 2 files to `MyDrive/SentiView/stage4_semeval`**, replacing older copies with the same name:
   - `data/train/stage4_new_include_semeval_v3_f1.csv` (about 6.8 MB): 50,408 train rows with the 1,776 new YouTube train rows once each, and the same 5,604 val rows as v3. It is already built, and rebuilding it with `venv/bin/python scripts/train/build_trainset.py --semeval --v3pool` gives the identical file.
   - `notebooks/stage4_finetune.ipynb`: it now has `DAPT_FROM`.

   Already on Drive from v3 and unchanged, so do not upload them again: `finetune.py` and `emoji_tokens.json`. `dapt.py` and `dapt_corpus.txt` are not needed when `DAPT_FROM = '_v3'`.
3. **Open the notebook from that folder** and set cell 4 to exactly this:
   ```
   DRIVE_DIR = '/content/drive/MyDrive/SentiView/stage4_semeval'
   LOCAL_CKPT = '/content/ckpt'
   DATA_FILE = 'stage4_new_include_semeval_v3_f1.csv'
   MODELS = ['muril']
   EPOCHS = 3
   SEED = 42
   PILOT = False
   RUN_TAG = '_v4'
   EMOJI_TOKENS = 'emoji_tokens.json'
   DAPT = True
   DAPT_FROM = '_v3'
   DAPT_CORPUS = 'dapt_corpus.txt'
   DAPT_MINUTES = 55
   DAPT_BS = 32
   ```
4. **Runtime → Change runtime type → T4 GPU, then Runtime → Run all.** Expect about 30 minutes: installs, then cell 6 copies v3's DAPT encoder back from Drive, then the fine-tune and export run.
   - Cell 6 prints `DAPT: already done, using …/dapt_v3/final`.
   - Cell 7 prints `emoji tokens: 0 added (150 already known)`. The load report should list only `classifier.weight` and `classifier.bias` as MISSING. It ends with `CPU check passed` and `ONNX check passed`.
5. **What lands on Drive:** `stage4_semeval/models/muril_v4/`, holding `model.onnx`, `model.int8.onnx`, `tokenizer.json`, `onnx_meta.json`, `metrics.json`, `train.log` and `done.flag`. `dapt_v3/` is only read.
6. **If it disconnects:** reconnect and Run all again. A finished `muril_v4` (with `done.flag`) is skipped.
7. **Bring back:** download `model.onnx`, `tokenizer.json`, `onnx_meta.json`, `metrics.json` and `train.log` from `models/muril_v4/` into `models/stage4/muril_v4/` on the Mac. Then run `scripts/train/quantize.py`, `scripts/train/quant_check.py --write-meta`, and `eval/muril_v2_gold.py --old muril_v2 --new muril_v4 --new-val data/train/stage4_new_include_semeval_v3_f1.csv --rule v3`.

## MuRIL v5 (v4's recipe + 1,800 new labels + all labels revised to guide v0.7)
*Done 2026-12-23. v5 scored below v4 and was not kept. The local folder is deleted, and the results are in `reports/muril_v5_vs_v4.md`.*

v5 trains exactly like v4. It reuses v3's DAPT encoder, the 150 emoji tokens and 3 epochs, and every new row appears once. Only the data file changes:
- 1,781 new labels: 1,500 hard Romanized Nepali comments and 300 emoji-only comments, minus 19 mixed, including your spot-check answers.
- 55 old rows relabelled to guide v0.6.
- 408 labels across all sources revised to guide v0.7.
- Both spot-checks are applied (12 corrections).

`reports/v5_prep.md` has the details. Use the same Drive folder, `MyDrive/SentiView/stage4_semeval`. v5 writes only to `models/muril_v5/`.

1. **Check Drive first.** `stage4_semeval/dapt_v3/` must still hold `final/` and `done.flag`. If it is gone, set `DAPT_FROM = None`: DAPT then runs again into `dapt_v5/`. Then `dapt.py` and `dapt_corpus.txt` must also be on Drive.
2. **Upload this 1 file to `MyDrive/SentiView/stage4_semeval`:**
   - `data/train/stage4_new_include_semeval_r07_v3_v5_f1.csv` (about 7.1 MB): 52,290 train rows and 5,811 val rows. Rebuild it with `venv/bin/python scripts/train/build_trainset.py --semeval --old-v06 --guide-v07 --v3pool --v5pool`.

   These are already on Drive from v4 and unchanged, so do not upload them again: `stage4_finetune.ipynb` (it already has `DAPT_FROM`), `finetune.py` and `emoji_tokens.json`.
3. **Open the notebook from that folder** and set cell 4 to exactly this:
   ```
   DRIVE_DIR = '/content/drive/MyDrive/SentiView/stage4_semeval'
   LOCAL_CKPT = '/content/ckpt'
   DATA_FILE = 'stage4_new_include_semeval_r07_v3_v5_f1.csv'
   MODELS = ['muril']
   EPOCHS = 3
   SEED = 42
   PILOT = False
   RUN_TAG = '_v5'
   EMOJI_TOKENS = 'emoji_tokens.json'
   DAPT = True
   DAPT_FROM = '_v3'
   DAPT_CORPUS = 'dapt_corpus.txt'
   DAPT_MINUTES = 55
   DAPT_BS = 32
   ```
4. **Runtime → Change runtime type → T4 GPU, then Runtime → Run all.** Expect about 30 minutes. The run should print:
   - cell 6: `DAPT: already done, using …/dapt_v3/final`
   - cell 7: `emoji tokens: 0 added (150 already known)`, then `CPU check passed` and `ONNX check passed`
5. **What lands on Drive:** `stage4_semeval/models/muril_v5/`, with the same files as v4. A finished `muril_v5` (with `done.flag`) is skipped if you Run all again.
6. **Bring back:** download `model.onnx`, `tokenizer.json`, `onnx_meta.json`, `metrics.json` and `train.log` from `models/muril_v5/` into `models/stage4/muril_v5/` on the Mac. Then run:
   - `scripts/train/quantize.py`
   - `scripts/train/quant_check.py --write-meta`
   - `eval/muril_v2_gold.py --old muril_v4 --new muril_v5 --new-val data/train/stage4_new_include_semeval_r07_v3_v5_f1.csv --rule v3`

   v5's validation split is not v4's (the split is drawn again with the new rows), so compare the two on gold only.

## Bringing the models back for scoring
For each model, open `SentiView/stage4/models/<name>/` in Drive. Download these four files into `models/stage4/<name>/` in the project folder (create the folders if needed):
- `model.int8.onnx`
- `tokenizer.json`
- `onnx_meta.json`
- `metrics.json`

`models/` is gitignored.

Then tell me, or run the scoring yourself:
```
venv/bin/python eval/onnx_predict.py models/stage4/<name>
venv/bin/python -m eval.evaluate --model none --split dev  --external <name>=data/gold/preds_<name>_raw.csv
venv/bin/python -m eval.evaluate --model none --split test --external <name>=data/gold/preds_<name>_raw.csv
```
- **Choosing the model:** model choice uses gold-dev. Gold-dev was also used to validate the annotators, so choices made on it are slightly optimistic. Gold-test is the only final number.
- **Speed and memory:** these are measured on your Mac (2 threads, the deployment target).

## Troubleshooting
- **A model fails:** cell 7 stops with "<name> failed" and the last lines of its output; the full output is in `train.log` in that model's Drive folder. If training had finished and the runtime is still connected (`/content/ckpt/<name>` has `trained.flag`), Run all again only redoes the export, not the training.
- **"EXPORT CHECK FAILED":** the trained model did not run correctly on CPU, so nothing was exported. Send me the message. (The Dec 2026 pilot failed this way: transformers 5 used a CUDA-only GELU "hub kernel" on the GPU. finetune.py now turns hub kernels off and cell 2 removes the `kernels` package.)
- **"VERSION CHECK FAILED … cannot see the GPU":** first check the runtime type (T4 GPU). If it still fails, the Colab GPU driver is too old for torch 2.15 (CUDA 13); send me the driver version that cell 1 prints.
- **"NO GPU" in cell 1:** do step 2 again (Runtime → Change runtime type → T4 GPU).
- **"missing …" in cell 5:** a file named in cell 4 (or `finetune.py`, `dapt.py`) isn't in the `DRIVE_DIR` folder, or its name doesn't match.
- **Out of GPU memory:** in the fine-tune (cell 7), add `'--bs', '16'` to the command list. DAPT (cell 6) picks its own micro-batch with gradient accumulation; if it still fails, send me the `GPU check` lines.
- **"DAPT failed":** the last lines of its output are shown and the full log is `dapt_v3/dapt.log` on Drive. Send me the message.
- **"You cannot currently connect to a GPU":** the free daily GPU quota is used up. Try again later (usually the next day). Finished models on Drive are kept.
