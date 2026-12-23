"""Emoji-only comments that the emoji lexicon labels are classified, not skipped."""

from pathlib import Path

import pytest

import predictor as P
from src.onnx_model import EMOJI_GROUPS, OnnxSentimentModel, emoji_only_label
from src.preprocess import TextCleaner, skip_reason

CLEANER = TextCleaner()
LABELED = [
    (e, emoji_only_label(e)) for es in EMOJI_GROUPS.values() for e in es.split() if emoji_only_label(e)
]


def _lexicon_only_predictor():
    """A predictor whose main model is the real OnnxSentimentModel lexicon path.
    No model file is loaded: every text given to it must have a lexicon label."""
    model = object.__new__(OnnxSentimentModel)
    model.emoji_lexicon, model.name, model.file = True, 'muril_v4', 'model.onnx'
    model.model_dir = Path('/nonexistent/muril_v4')
    pred = P.SentimentPredictor()
    pred._main = model
    return pred


def test_lexicon_has_labeled_emoji():
    assert len(LABELED) > 40
    # The ones the old cleaner used to skip.
    for e in '🥳 🤎 🩷 🩵 😅 🙂 🤭 👿'.split():
        assert emoji_only_label(e) and skip_reason(e, CLEANER) == 'no_usable_text'


@pytest.mark.parametrize('emoji, label', LABELED)
def test_every_labeled_emoji_is_classified_with_its_label(emoji, label):
    assert P.app_skip_reason(emoji, CLEANER) is None
    r = _lexicon_only_predictor().analyze_video([{'text': emoji}], {'video_id': 'x'}, mode='muril')
    assert r.analyzed_count == 1 and sum(r.skipped.values()) == 0
    assert r.comment_predictions[0].sentiment == label


@pytest.mark.parametrize('text', ['10/10', '2:35', '???', '👑', '👑👑'])
def test_unlabeled_symbols_and_emoji_are_still_skipped(text):
    assert P.app_skip_reason(text, CLEANER) == 'no_usable_text'


@pytest.mark.parametrize(
    'text, reason',
    [('', 'empty_from_api'), ('sub4sub', 'spam'), ('यो राम्रो छ', 'devanagari'), ('മലയാളം', 'other_script')],
)
def test_other_skip_reasons_are_unchanged(text, reason):
    assert P.app_skip_reason(text, CLEANER) == reason == skip_reason(text, CLEANER)


def test_emoji_the_old_cleaner_keeps_are_classified_as_before():
    # 😭 has no lexicon label (sadness alone) but the old cleaner keeps it as a word:
    # classified by the model, as before.
    assert skip_reason('😭', CLEANER) is None and P.app_skip_reason('😭', CLEANER) is None


def test_preprocess_skip_reason_itself_is_unchanged():
    """The gold, DAPT and training-pool scripts call skip_reason directly."""
    assert skip_reason('🥳', CLEANER) == 'no_usable_text'
