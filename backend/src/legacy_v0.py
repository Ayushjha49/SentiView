"""
legacy_v0.py — frozen preprocessing settings of the v0 ML models.

Used only to (1) rebuild the exact v0 train/val split, so v0 and later
models are compared on the same validation rows that neither trained on,
and (2) score the v0 backup models with the cleaner they were trained with.
Do not use for new models.
"""

import re

V0_STOPWORDS = frozenset(
    {
        'ko',
        'ka',
        'ki',
        'ma',
        'le',
        'lai',
        'bata',
        'sanga',
        'haru',
        'yo',
        'yो',
        'tyo',
        'ra',
        'ani',
        'pani',
        'nai',
        'ta',
        'ni',
        'ho',
        'cha',
        'chha',
        'chhe',
        'thiyo',
        'bhayo',
        'garyo',
        'garne',
        'garnuhos',
        'please',
        'garna',
        'garnu',
        'xa',
        'xaina',
        'chaina',
        'k',
        'kina',
        'kasari',
        'kahile',
        'kaha',
        'kun',
        'ke',
        'aaja',
        'hijo',
        'bholi',
        'aile',
        'sab',
        'sabai',
        'ali',
        'dherai',
        'thora',
        'ekdam',
        'ekdamai',
    }
)

V0_SPAM_RE = re.compile(
    '|'.join(
        [
            r'sub\s*4\s*sub',
            r'sub\s*back',
            r'check\s*out\s*my\s*channel',
            r'visit\s*my\s*channel',
            r'please\s*subscribe',
            r'first\s*comment',
            r'\b(?:f+i+r+s+t+|1st)\s+comment\b',
        ]
    ),
    re.IGNORECASE,
)

# Words that v0 removed and v1 keeps (audit MC-02).
RESTORED_WORDS = frozenset({'xaina', 'chaina', 'please', 'dherai', 'thora', 'ekdam', 'ekdamai', 'ali'})


def v0_ml_cleaner():
    from preprocess import TextCleaner

    return TextCleaner(remove_stopwords=True, stopwords=V0_STOPWORDS, spam_re=V0_SPAM_RE)
