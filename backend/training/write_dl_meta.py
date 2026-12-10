"""
write_dl_meta.py — record the facts of the trained BiLSTM in saved_dl_models/dl_meta.json
(audit MC-09: config.DLConfig did not describe the trained model).

USAGE (from backend/):
    python training/write_dl_meta.py

Reads the model (input shape, layer sizes, parameter count), tokenizer,
label encoder and pickled cleaner. Prints the JSON; writes it next to the model.
"""
import json
import os
import pickle
import sys
from datetime import datetime, timezone

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from config import ModelFiles, DL_SAVE_DIR   # noqa: E402


def main():
    from src.dl_model import load_dl_model
    import keras

    model = load_dl_model(ModelFiles.DL_MODEL)
    with open(ModelFiles.DL_TOKENIZER, 'rb') as f:
        tok = pickle.load(f)
    with open(ModelFiles.DL_LABEL_ENCODER, 'rb') as f:
        le = pickle.load(f)
    with open(ModelFiles.DL_TEXT_CLEANER, 'rb') as f:
        cleaner = pickle.load(f)

    layers = []
    for layer in model.layers:
        cfg = layer.get_config()
        info = {'name': layer.name, 'class': layer.__class__.__name__}
        for key in ('input_dim', 'output_dim', 'mask_zero', 'units', 'rate', 'recurrent_dropout', 'dropout'):
            if key in cfg:
                info[key] = cfg[key]
        if 'layer' in cfg and isinstance(cfg['layer'], dict):      # Bidirectional wrapper
            inner = cfg['layer'].get('config', {})
            for key in ('units', 'dropout', 'recurrent_dropout', 'return_sequences'):
                if key in inner:
                    info[f'inner_{key}'] = inner[key]
        layers.append(info)

    meta = {
        'version'          : 'v0',
        'written_utc'      : datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'model_file'       : os.path.basename(ModelFiles.DL_MODEL),
        'max_seq_len'      : model.input_shape[1],
        'n_params'         : int(model.count_params()),
        'layers'           : layers,
        'tokenizer'        : {'num_words': tok.num_words, 'word_index_size': len(tok.word_index),
                              'oov_token': tok.oov_token, 'class': type(tok).__module__ + '.' + type(tok).__name__},
        'label_classes'    : [str(c) for c in le.classes_],
        'cleaner'          : {k: v for k, v in vars(cleaner).items()
                              if isinstance(v, (bool, int, float, str))},
        'padding'          : 'post (predictor.py)',
        'keras_version'    : keras.__version__,
        'val_metrics_note' : 'BiLSTM val accuracy 83.0% (1,043/1,256) from dl_confusion_matrix.png; '
                             'val also used for early stopping. Not a test set (audit EV-01).',
    }
    out = DL_SAVE_DIR / 'dl_meta.json'
    out.write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))
    print(f'saved → {out}')


if __name__ == '__main__':
    main()
