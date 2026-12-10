"""Skip reasons and spam narrowing (audit MC-03, DA-08)."""
import pytest

from src.preprocess import TextCleaner, skip_reason, SPAM_RE

CLEANER = TextCleaner()


@pytest.mark.parametrize('raw, expected', [
    ('', 'empty_from_api'),
    ('   ', 'empty_from_api'),
    ('sub4sub anyone?', 'spam'),
    ('Check out my channel!!', 'spam'),
    ('please subscribe', 'spam'),
    ('First!', 'spam'),
    ('यो भिडियो धेरै राम्रो छ', 'devanagari'),
    ('यो भिडियो राम्रो छ ❤️❤️', 'devanagari'),
    ('നല്ല പാട്ട്', 'other_script'),
    ('😂😂😂', None),               # mapped emoji → word 'funny', so it is classified
    ('🦒🦒', 'no_usable_text'),       # unmapped emoji → nothing left
    ('123', 'no_usable_text'),
    ('This song is great', None),
    ('yo video ramro xaina', None),
    ('Mixed भिडियो but mostly english words here', None),
])
def test_skip_reason(raw, expected):
    assert skip_reason(raw, CLEANER) == expected


@pytest.mark.parametrize('text', [
    'first comment I have ever written, love this song',
    'please subscribe to the idea that kindness matters',
    'I subscribed after this video',
])
def test_spam_patterns_do_not_drop_real_comments(text):
    assert SPAM_RE.search(text) is None
    assert skip_reason(text, CLEANER) is None
