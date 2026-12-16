"""
lang_markers.py — small word lists for a deterministic "is this English,
Romanized Nepali or Romanized Hindi?" check (audit MC-06).

langdetect labelled most Romanized Nepali/Hindi as Indonesian, Somali,
Tagalog etc. (only ~25% / ~20% passed), was non-deterministic, and cost
~2.4 ms per call. These lists are deliberately small and only decide which
comments may be shown as samples; they do not affect classification.
"""

import re
from functools import lru_cache

ENGLISH = frozenset('''
a about after again all also always am an and any are as at be because been before best better
but by can cant could day did do does dont down even ever every for from get go going good got
great had has have he her here him his how i if im in into is it its just know like love made
make man many me more most much music my never new nice no not now of oh old on one only or our
out people please really right said see she should so some song still such than thank thanks
that the their them then there these they thing think this those time to too up us very video
voice want was watch watching way we well were what when where which who why will with would
year years yes you your amazing awesome beautiful bad worst funny lol wow omg miss favorite
'''.split())

NEPALI = frozenset('''
ramro naramro xa cha chha xaina chaina chhaina hoina bhayo vayo thiyo garnu garne garyo gareko
garera dherai ekdam ekdamai malai timi tapai tapaai hami mero timro tero hamro sanga lagyo lagcha
lagxa bhanne vanne kasto kati kina kaha tyo pani hajur dai didi sathi babal jhyau khatra parxa
parcha sakincha sakinxa huncha hunxa raixa rahexa rahecha hola kura aba ajhai sabai nepal nepali
keti keta gayo aayo sunera herera hernu sunnu geet khusi dukha bhanna vanna garau gara vanu bhanu
yasto testo kasari ahile aile matra hunu bujhnu maya mayalu
'''.split())

HINDI = frozenset('''
hai hain nahi nahin kya bhai yaar yar bahut bohot accha acha achha bekar bakwas kuch mera meri
tera teri aap tum hum yeh ye woh wo kaise kyun kyu kar karo karna raha rahi rahe gaya gayi tha
thi hoga hogi sabse mast zabardast jabardast dil pyaar pyar bilkul abhi aur lekin mein main hu
hoon toh bhi sirf wala wali dekh dekho dekha ki ka ko se gaana gana sach jaisa
'''.split())

MARKERS = ENGLISH | NEPALI | HINDI
_TOKEN_RE = re.compile(r"[a-z]+(?:'[a-z]+)?")


@lru_cache(maxsize=50_000)
def guess_language(text: str) -> str:
    """
    Rough per-comment language tag from the word lists above, using the gold
    set's tags: 'en', 'ne_rom', 'ne_en_mix', 'hi_rom' (Hinglish, mixed or not),
    'other' (Devanagari or other scripts) or 'unknown' (no marker word).

    A heuristic for filtering and display, not a trained language detector.
    """
    if any(c.isalpha() and ord(c) > 0x024F for c in text):  # beyond Latin Extended
        latin = sum(c.isascii() and c.isalpha() for c in text)
        if latin < 3:
            return 'other'
    tokens = [t.replace("'", '') for t in _TOKEN_RE.findall(text.lower())]
    ne = sum(t in NEPALI for t in tokens)
    hi = sum(t in HINDI for t in tokens)
    en = sum(t in ENGLISH for t in tokens)
    if ne == hi == en == 0:
        return 'unknown'
    if ne == 0 and hi == 0:
        return 'en'
    if hi > ne:
        return 'hi_rom'
    return 'ne_en_mix' if en >= max(ne, 2) else 'ne_rom'


@lru_cache(maxsize=50_000)
def is_supported_language(text: str) -> bool:
    """
    True if the comment looks like English, Romanized Nepali or Romanized
    Hindi (or a mix): at least one marker word, and markers make up at
    least 25% of the word tokens.
    """
    tokens = [t.replace("'", '') for t in _TOKEN_RE.findall(text.lower())]
    if not tokens:
        return False
    hits = sum(t in MARKERS for t in tokens)
    return hits >= 1 and hits / len(tokens) >= 0.25
