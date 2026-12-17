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
6. Keep the tab open; you don't need to watch it. Each model prints `=== name ===`, then its output appears live in cell 6 (also saved as `train.log` in the model's Drive folder). At the end of each model you should see `CPU check passed` and `ONNX check passed`.
7. **If it disconnects** (free Colab stops after a few hours or when idle): click **Reconnect**, then **Runtime → Run all** again. Finished models are skipped and the unfinished one starts again from the beginning (its checkpoints were on the disconnected machine).
8. When cell 7 shows the comparison table, it's done. The table is also saved as `SentiView/stage4/comparison.csv`.

**Optional pilot first.** In cell 4, set `PILOT = True` before Run all. That trains 1 epoch of `minilm` only, which takes about 10 minutes.

## MuRIL v3 (new YouTube labels + emoji tokens)
1. On your Mac: `venv/bin/python scripts/train/build_trainset.py --semeval --v3pool`
   (writes `data/train/stage4_new_include_semeval_v3_f1.csv`).
2. Upload to `SentiView/stage4` on Drive, replacing the older copies:
   - `data/train/stage4_new_include_semeval_v3_f1.csv`
   - `scripts/train/finetune.py` (now has `--emoji-tokens`)
   - `scripts/train/emoji_tokens.json`
   - `notebooks/stage4_finetune.ipynb` (now has `RUN_TAG` and `EMOJI_TOKENS`)
3. In cell 4 set:
   ```
   DATA_FILE = 'stage4_new_include_semeval_v3_f1.csv'
   MODELS = ['muril']
   RUN_TAG = '_v3'
   EMOJI_TOKENS = 'emoji_tokens.json'
   ```
   Leave `EPOCHS = 3`, `SEED = 42` and `PILOT = False`.
4. Runtime → Run all. The output goes to `SentiView/stage4/models/muril_v3/`. The log should say
   `emoji tokens: 150 added (0 already known)` (a few may be "already known" to MuRIL).
5. Download `model.onnx`, `tokenizer.json`, `onnx_meta.json`, `metrics.json` and `train.log` into
   `models/stage4/muril_v3/` on the Mac. `scripts/train/quantize.py` then makes the `w8_a8_e8` file as for v1 and v2.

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
- **A model fails:** cell 6 stops with "<name> failed" and the last lines of its output; the full output is in `train.log` in that model's Drive folder. If training had finished and the runtime is still connected (`/content/ckpt/<name>` has `trained.flag`), Run all again only redoes the export, not the training.
- **"EXPORT CHECK FAILED":** the trained model did not run correctly on CPU, so nothing was exported. Send me the message. (The Dec 2026 pilot failed this way: transformers 5 used a CUDA-only GELU "hub kernel" on the GPU. finetune.py now turns hub kernels off and cell 2 removes the `kernels` package.)
- **"VERSION CHECK FAILED … cannot see the GPU":** first check the runtime type (T4 GPU). If it still fails, the Colab GPU driver is too old for torch 2.15 (CUDA 13); send me the driver version that cell 1 prints.
- **"NO GPU" in cell 1:** do step 2 again (Runtime → Change runtime type → T4 GPU).
- **"missing …" in cell 5:** the CSV or `finetune.py` isn't in `MyDrive/SentiView/stage4`, or its name doesn't match.
- **Out of GPU memory:** in cell 6, add `'--bs', '16'` to the command list.
- **"You cannot currently connect to a GPU":** the free daily GPU quota is used up. Try again later (usually the next day). Finished models on Drive are kept.
