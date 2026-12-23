"""
onnx_model.py — serve a Stage 4 fine-tuned transformer with onnxruntime only
(no torch, no transformers).

A model folder (written by scripts/train/finetune.py) holds:
  model.onnx        fp32 graph: inputs input_ids + attention_mask, output logits
  model.int8.onnx   the export's default int8 graph (broken for MuRIL: 39 % label agreement with fp32)
  model.<variant>.onnx  gentler quantizations from scripts/train/quantize.py
  tokenizer.json    Hugging Face `tokenizers` file (adds the special tokens itself)
  onnx_meta.json    {"labels": [...], "max_length": N, "serve_file": "model.<variant>.onnx"}

The file served is, in order: the model_file argument; onnx_meta.json's
serve_file (written by scripts/train/quant_check.py, which picks it on the
training validation split); model.int8.onnx; model.onnx.

The folders are chosen with the ONNX_MODEL (main model) and MINILM_MODEL (faster
model) settings (src/config.py): a folder name under models/stage4/ or a path. Text gets the same light normalisation as the
training rows: clean() below (URLs, @mentions, "#", a leading RT and a trailing
"…" removed), then lowercase and single spaces.

This class is the single implementation used by both the server and the gold
scorer (eval/onnx_predict.py), so gold scores match what users get.

Emoji-only comments (no letter or digit left after clean()) are labelled from a
small lexicon instead of the model (emoji_only_label below), following
docs/LABELING_GUIDE.md rules 5 and 7: hearts, love and praise emojis and 🙏 =
positive, laughter alone (😂 🤣) = neutral, anger/dislike (😡 🤬 👎) = negative.
A comment mixing groups, or holding any emoji not in the lexicon, goes to the
model. No training row or gold item is emoji-only, so the model never learnt
these: v4 called a lone 💜 neutral and a lone ❤ positive.

Batch size 1 by default: the int8 model quantizes activations per batch, so
with batch > 1 a comment's scores depend on which comments share its batch
(about 2 % of labels changed with batch 32 on the pilot). With batch 1 every
comment gets the same scores however comments are grouped into pages, and
there is no padding. On the pilot (2,000 comments, 2 threads, M2) batch 1 was
as fast as batch 32 (10.9 s each), since short comments padded to the longest
in a batch waste as much work as batching saves.
"""

import json
import logging
import re
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np

logger = logging.getLogger(__name__)

LABELS = ['negative', 'neutral', 'positive']
MODEL_FILES = ('model.int8.onnx', 'model.onnx')  # first one found is used
PAD_TOKENS = ('<pad>', '[PAD]')


# Light cleaning, the same at training (scripts/train/build_trainset.py) and inference:
# URLs, @mentions (YouTube handles may hold . and -), a leading retweet "RT" and a
# trailing "…" are removed; hashtags keep their word without the "#". Spelling,
# repeated letters and punctuation are left alone (real comments vary the same way).
_URL = re.compile(r'(?:https?://|www\.)\S+', re.IGNORECASE)
_MENTION = re.compile(r'(?<![^\W_])@+\w(?:[\w.\-]*\w)?:?')  # not after a letter/digit (emails)
_LEADING_RT = re.compile(r'^\s*RT\b\s*:?')
_HASH = re.compile(r'#+(?=\w)')
_TRAILING_ELLIPSIS = re.compile(r'[\s…]*…[\s…]*$')

# Emoji (MuRIL v3 onwards): BERT tokenizers do not split an emoji off the word it touches,
# so "babal❤" became one [UNK] and the word was lost. Each emoji is put between spaces;
# skin tones, variation selectors (❤️ -> ❤) and zero-width joiners are dropped (the
# tokenizer removed joiners anyway); a flag (two regional indicators) stays one unit; a run
# of the same emoji is capped at 3 so emoji spam does not push words past max_length.
# Standard library only: a code-point range list instead of Extended_Pictographic.
_EMOJI_MODIFIERS = re.compile('[︎️‍\U0001f3fb-\U0001f3ff]')
EMOJI_PATTERN = (
    '[\U0001f1e6-\U0001f1ff]{2}'  # flag
    '|[\U0001f000-\U0001f1e5\U0001f200-\U0001faff'  # pictographs, emoticons, symbols
    '←-⇿⌀-⏿■-◿☀-➿⤴⤵⬀-⯿'
    '‼⁉™ℹⓂ〰〽㊗㊙©®]'
)
_EMOJI = re.compile(f'({EMOJI_PATTERN})')
_EMOJI_RUN = re.compile(f'({EMOJI_PATTERN})(?:\\s*\\1){{3,}}')


# Emoji-only lexicon (docs/LABELING_GUIDE.md rule 5, v0.7). Keys are stored without skin tones,
# variation selectors or joiners, as clean() leaves them. Emojis outside these groups are "unknown".
EMOJI_GROUPS = {
    'love': '❤ ♥ ❣ 💕 💖 💗 💓 💞 💘 💝 💜 💙 💚 💛 🧡 🤍 🤎 🩷 🩵 🫶 😍 🥰 😘 🔥 👏 👍 🙏 🎉 🥳',
    'laugh': '😂 🤣 😅 😆 😁 😀 😃 😄 😹 😊 🙂 ☺ 🤭',
    'sad_shock': '😢 😭 🥺 🥹 🥲 😔 😞 😟 ☹ 🙁 😥 😓 😪 😿 💔 😮 😯 😱 😲 😳 😦 😧 😨 😰 🫢',
    'anger': '😡 🤬 😠 👿 👎 🤮 🤢',
}
EMOJI_LEXICON_PROBA = 0.9  # probability given to the lexicon label (the rest split evenly)
_EMOJI_GROUP = {_EMOJI_MODIFIERS.sub('', e): g for g, es in EMOJI_GROUPS.items() for e in es.split()}


def emoji_only_label(text: str) -> Optional[str]:
    """Lexicon label for a comment that is only emojis (plus punctuation/space) after clean(),
    else None (the model decides). Guide v0.7, rule 5:
      anger/dislike with no other feeling            -> negative
      anger, sadness or shock mixed with other feelings -> neutral (a jumble)
      a love/praise emoji, no sad, shocked or angry one  -> positive
      only laughter and plain smiles                    -> neutral
    Anything else (unknown emojis only, sadness alone, laughter with unknown emojis,
    letters or digits, no emoji) returns None."""
    s = clean(text)
    if not s or any(ch.isalnum() for ch in s):
        return None
    emojis = _EMOJI.findall(s)
    if not emojis:
        return None
    groups = [_EMOJI_GROUP.get(e) for e in emojis]
    known = set(groups) - {None}
    unknown = None in groups
    if 'anger' in known:
        return 'negative' if known == {'anger'} else 'neutral'
    if 'sad_shock' in known:
        return 'neutral' if known & {'love', 'laugh'} else None
    if 'love' in known:
        return 'positive'
    if known == {'laugh'} and not unknown:
        return 'neutral'
    return None


def space_emoji(text: str) -> str:
    s = _EMOJI_MODIFIERS.sub('', text)
    s = _EMOJI_RUN.sub(lambda m: m.group(1) * 3, s)
    return _EMOJI.sub(r' \1 ', s)


def clean(text: str) -> str:
    s = _URL.sub(' ', str(text))
    s = _MENTION.sub(' ', s)
    s = _LEADING_RT.sub(' ', s)
    s = _HASH.sub('', s)
    s = _TRAILING_ELLIPSIS.sub('', s)
    s = space_emoji(s)
    return ' '.join(s.split())


def normalise(text: str) -> str:
    """What the model sees: clean() plus lowercase and single spaces."""
    return clean(text).lower()


def resolve_model_dir(setting: str, models_dir: Path) -> Optional[Path]:
    """ONNX_MODEL value → folder. A bare name is looked up under models_dir; '' means off."""
    setting = (setting or '').strip()
    if not setting:
        return None
    path = Path(setting).expanduser()
    if not path.is_absolute() and len(path.parts) == 1:
        path = models_dir / setting
    return path


def find_serve_file(model_dir: Path, model_file: Optional[str] = None) -> Path:
    """The file OnnxSentimentModel would load from model_dir, without loading it.
    Raises FileNotFoundError (message names the missing file) if the folder is incomplete.
    Cheap: used by /api/health to say whether a model can be loaded."""
    model_dir = Path(model_dir)
    if not model_dir.is_dir():
        raise FileNotFoundError(f'ONNX model folder not found: {model_dir}')
    meta_path, tok_path = model_dir / 'onnx_meta.json', model_dir / 'tokenizer.json'
    for p in (meta_path, tok_path):
        if not p.exists():
            raise FileNotFoundError(f'{p.name} missing in {model_dir}')
    meta = json.loads(meta_path.read_text())
    if model_file:
        names = (model_file,)  # force one file
    elif meta.get('serve_file'):
        names = (meta['serve_file'],)
    else:
        names = MODEL_FILES
    found = next((model_dir / f for f in names if (model_dir / f).exists()), None)
    if found is None:
        raise FileNotFoundError(f'no {" or ".join(names)} in {model_dir}')
    return found


class OnnxSentimentModel:
    """Loads one model folder; `proba(texts)` returns (N, 3) in LABELS order."""

    def __init__(
        self,
        model_dir: Path,
        threads: int = 2,
        batch_size: int = 1,
        model_file: Optional[str] = None,
        emoji_lexicon: bool = True,
    ):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        model_dir = Path(model_dir)
        model_file = find_serve_file(model_dir, model_file)
        meta = json.loads((model_dir / 'onnx_meta.json').read_text())
        tok_path = model_dir / 'tokenizer.json'

        labels = list(meta['labels'])
        if sorted(labels) != sorted(LABELS):
            raise ValueError(f'unexpected labels in onnx_meta.json: {labels}')
        # Column index of each LABELS entry in the model's output.
        self._col = [labels.index(lab) for lab in LABELS]
        self.max_length = int(meta.get('max_length', 128))
        self.batch_size = batch_size
        self.emoji_lexicon = emoji_lexicon

        self.tok = Tokenizer.from_file(str(tok_path))
        self.tok.no_padding()
        self.tok.enable_truncation(self.max_length)
        pad = next((t for t in PAD_TOKENS if self.tok.token_to_id(t) is not None), None)
        if pad is not None:
            self.tok.enable_padding(pad_id=self.tok.token_to_id(pad), pad_token=pad)
        else:
            self.tok.enable_padding()

        so = ort.SessionOptions()
        so.intra_op_num_threads = max(1, int(threads))
        so.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(str(model_file), so, providers=['CPUExecutionProvider'])
        self._inputs = {i.name for i in self.sess.get_inputs()}

        self.model_dir = model_dir
        self.name = model_dir.name
        self.file = model_file.name
        self.size_mb = round(model_file.stat().st_size / 2**20, 1)
        logger.info(f'[ONNX] loaded {self.name}/{self.file} ({self.size_mb} MB, {threads} threads)')

    def proba(self, texts: Sequence[str]) -> np.ndarray:
        """Probabilities in LABELS order. Batches are sorted by length (less padding).
        Emoji-only comments with a clear lexicon label get EMOJI_LEXICON_PROBA for it and
        skip the model (emoji_lexicon=True, the default)."""
        lex = [emoji_only_label(t) if self.emoji_lexicon else None for t in texts]
        texts: List[str] = [normalise(t) for t in texts]
        out = np.zeros((len(texts), len(LABELS)), dtype=np.float32)
        rest = (1 - EMOJI_LEXICON_PROBA) / (len(LABELS) - 1)
        for i, lab in enumerate(lex):
            if lab:
                out[i] = rest
                out[i, LABELS.index(lab)] = EMOJI_LEXICON_PROBA
        todo = [i for i, lab in enumerate(lex) if not lab]
        if not todo:
            return out
        order = np.array(todo)[np.argsort([len(texts[i]) for i in todo], kind='stable')]
        for i in range(0, len(order), self.batch_size):
            idx = order[i : i + self.batch_size]
            enc = self.tok.encode_batch([texts[j] for j in idx])
            feed = {
                'input_ids': np.array([e.ids for e in enc], dtype=np.int64),
                'attention_mask': np.array([e.attention_mask for e in enc], dtype=np.int64),
            }
            if 'token_type_ids' in self._inputs:
                feed['token_type_ids'] = np.zeros_like(feed['input_ids'])
            logits = self.sess.run(['logits'], feed)[0].astype(np.float32)
            e = np.exp(logits - logits.max(axis=1, keepdims=True))
            out[idx] = (e / e.sum(axis=1, keepdims=True))[:, self._col]
        return out
