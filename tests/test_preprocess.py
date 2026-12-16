"""Skip reasons and spam narrowing (audit MC-03, DA-08)."""

import pytest

from src.preprocess import SPAM_RE, TextCleaner, skip_reason

CLEANER = TextCleaner()


@pytest.mark.parametrize(
    'raw, expected',
    [
        ('', 'empty_from_api'),
        ('   ', 'empty_from_api'),
        ('sub4sub anyone?', 'spam'),
        ('Check out my channel!!', 'spam'),
        ('please subscribe', 'spam'),
        ('First!', 'spam'),
        ('यो भिडियो धेरै राम्रो छ', 'devanagari'),
        ('यो भिडियो राम्रो छ ❤️❤️', 'devanagari'),
        ('നല്ല പാട്ട്', 'other_script'),
        ('😂😂😂', None),  # mapped emoji → word 'funny', so it is classified
        ('🦒🦒', 'no_usable_text'),  # unmapped emoji → nothing left
        ('123', 'no_usable_text'),
        ('This song is great', None),
        ('yo video ramro xaina', None),
        ('Mixed भिडियो but mostly english words here', None),
    ],
)
def test_skip_reason(raw, expected):
    assert skip_reason(raw, CLEANER) == expected


@pytest.mark.parametrize(
    'text',
    [
        'first comment I have ever written, love this song',
        'please subscribe to the idea that kindness matters',
        'I subscribed after this video',
    ],
)
def test_spam_patterns_do_not_drop_real_comments(text):
    assert SPAM_RE.search(text) is None
    assert skip_reason(text, CLEANER) is None


# ── Emoji forms (Stage 2b, docs/ERROR_ANALYSIS.md §3) ────────────────────────
@pytest.mark.parametrize(
    'raw, expected',
    [
        ('Superstar ❤❤❤', 'superstar love'),  # plain U+2764, no variation selector
        ('love it ❤️', 'love it love'),  # with U+FE0F, as before
        ('miss you 😢', 'miss you sad'),
        ('great show ♥', 'great show love'),
        ('party 🎉', 'party happy'),
    ],
)
def test_emoji_forms_become_words(raw, expected):
    assert CLEANER.clean(raw) == expected


def test_own_emoji_map_wins_over_extras():
    c = TextCleaner()
    c._emoji_map = {'❤️': ' adore '}
    assert c.clean('nice ❤') == 'nice adore'


def test_emoji_cache_not_pickled():
    import pickle

    c = TextCleaner()
    c.clean('hi ❤')
    assert '_emoji_items_cache' not in pickle.loads(pickle.dumps(c)).__dict__
