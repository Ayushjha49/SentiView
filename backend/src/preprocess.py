"""
=============================================================================
preprocess.py — Text cleaning for English + Nepali/Hindi Roman script
=============================================================================

WHY CUSTOM PREPROCESSING?
  Standard NLP tools (NLTK, spaCy) don't understand romanized Nepali/Hindi.
  Code-mixed text like "vayo ni yaar, good video" needs special handling:
    • Keep romanized words as-is (model learns them)
    • Normalize repeated characters ("hahahahaha" → "haha")
    • Handle Devanagari script (convert or drop)
    • Remove noise (URLs, mentions, hashtags, spam patterns)
"""

import pickle
import re
import unicodedata
from typing import List, Optional

# ── Common romanized Nepali stopwords (used only by the ML/TF-IDF cleaner) ──
# Negations (xaina, chaina), intensifiers (dherai, ekdam, ekdamai, ali, thora)
# and 'please' were removed in Stage 1b (audit MC-02): deleting them turned
# "yo video ramro xaina" ("this video is not good") into "video ramro".
# The v0 list is frozen in legacy_v0.py.
NEPALI_ROMAN_STOPWORDS = {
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
    'garna',
    'garnu',
    'xa',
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
}

# Spam patterns in YouTube comments (matched case-insensitively).
# Deliberately narrow: earlier versions dropped any comment that merely
# *contained* "please subscribe" or "first comment", which also removed
# legitimate comments such as "first comment I've ever written, love this".
SPAM_PATTERNS = [
    r'\bsub\s*(?:4|for)\s*sub\b',  # sub4sub / sub for sub
    r'\bsub\s*back\b',  # "sub back"
    r'\b(?:check\s*out|visit|subscribe\s*to)\s*my\s*channel\b',  # self-promotion
    r'^\W*(?:please\s+|pls\s+|plz\s+)?subscribe(?:\s+(?:to\s+)?me)?\W*$',  # comment is only "subscribe"
    r'^\W*(?:f+i+r+s+t+|1st)(?:\s+comment)?\W*$',  # comment is only "first"
]
# Module-level so that unpickled cleaners (whose compiled _spam_re was saved
# at training time) also use the current patterns.
SPAM_RE = re.compile('|'.join(SPAM_PATTERNS), re.IGNORECASE)

_DEVANAGARI_RE = re.compile(r'[\u0900-\u097F]')


def _is_latin_letter(ch: str) -> bool:
    return ch.isascii() or unicodedata.name(ch, '').startswith('LATIN')


def skip_reason(raw: str, cleaner: 'TextCleaner') -> Optional[str]:
    """
    Decide whether a fetched comment should be excluded from classification.

    Returns None if the comment should be classified, otherwise one of:
      'empty_from_api'   the API returned no text (e.g. sticker/GIF-only comments)
      'spam'             matches SPAM_PATTERNS
      'devanagari'       no usable Latin-script text, contains Devanagari (unsupported
                         by the current models; audit DA-08)
      'other_script'     only non-Latin letters (Malayalam, Arabic, ...)
      'no_usable_text'   nothing left after cleaning (emoji-only, numbers, too short)

    `cleaner` should be a cleaner WITHOUT stopword removal, so that a valid
    comment is never skipped just because it consists of stopwords.
    """
    if not isinstance(raw, str) or not raw.strip():
        return 'empty_from_api'
    if SPAM_RE.search(unicodedata.normalize('NFKC', raw).strip()):
        return 'spam'

    letters = [c for c in raw if c.isalpha()]
    n_latin = sum(_is_latin_letter(c) for c in letters)
    cleaned = cleaner.clean(raw)

    has_devanagari = bool(_DEVANAGARI_RE.search(raw))
    if cleaned and not (letters and n_latin == 0):
        return None
    # Either nothing survived cleaning, or what survived is only emoji words /
    # digits from a comment whose letters are all non-Latin.
    if has_devanagari:
        return 'devanagari'
    if letters and n_latin == 0:
        return 'other_script'
    return 'no_usable_text'


# ── Emoji forms the original maps missed (Stage 2b) ─────────────────────────
# YouTube mostly sends the plain heart U+2764 without the variation selector
# U+FE0F, so the map key '❤️' never matched and the heart was deleted as
# punctuation (docs/ERROR_ANALYSIS.md §3). clean() now strips U+FE0F first and
# then applies the cleaner's own map followed by these extras, only for emoji
# the cleaner's own map does not cover (pickled cleaners keep their mapping).
# Emoji chosen from frequency in fetched non-gold comments; every word is in
# both models' vocabularies. Ambiguous emoji (🙂 😅 🥺 😮 🌹) are left out.
VARIATION_SELECTOR = '\ufe0f'
EXTRA_EMOJI_WORDS = {
    '❤': ' love ',
    '♥': ' love ',
    '❣': ' love ',
    '💗': ' love ',
    '💖': ' love ',
    '💓': ' love ',
    '💘': ' love ',
    '💝': ' love ',
    '💕': ' love ',
    '💞': ' love ',
    '🧡': ' love ',
    '💛': ' love ',
    '💚': ' love ',
    '💙': ' love ',
    '💜': ' love ',
    '🤍': ' love ',
    '🖤': ' love ',
    '😘': ' love ',
    '🫶': ' love ',
    '😊': ' happy ',
    '☺': ' happy ',
    '😀': ' happy ',
    '😃': ' happy ',
    '😄': ' happy ',
    '😁': ' happy ',
    '🤗': ' happy ',
    '🎉': ' happy ',
    '🎊': ' happy ',
    '😆': ' funny ',
    '😹': ' funny ',
    '🤩': ' amazing ',
    '✨': ' amazing ',
    '🌟': ' amazing ',
    '👏': ' amazing ',
    '🙌': ' amazing ',
    '👌': ' good ',
    '😎': ' cool ',
    '💪': ' strong ',
    '😢': ' sad ',
    '😞': ' sad ',
    '😟': ' sad ',
    '🥹': ' emotional ',
    '👎': ' bad ',
    '😠': ' angry ',
    '🤮': ' disgusting ',
    '🤢': ' disgusting ',
}


SKIP_REASONS = ('empty_from_api', 'spam', 'devanagari', 'other_script', 'no_usable_text')


class TextCleaner:
    """
    Comprehensive text cleaner for multilingual YouTube comments.
    Handles: English, Nepali Roman, Hindi Roman, code-mixed text.
    """

    def __init__(
        self,
        remove_stopwords: bool = False,  # Usually False for deep learning
        normalize_repeats: bool = True,
        keep_emojis_as_text: bool = True,
        remove_spam: bool = True,
        min_length: int = 3,
        stopwords: Optional[set] = None,  # None = NEPALI_ROMAN_STOPWORDS
        spam_re: Optional[re.Pattern] = None,  # None = module SPAM_RE
    ):
        self.remove_stopwords = remove_stopwords
        self.normalize_repeats = normalize_repeats
        self.keep_emojis_as_text = keep_emojis_as_text
        self.remove_spam = remove_spam
        self.min_length = min_length
        self.stopwords = set(stopwords) if stopwords is not None else None
        self.spam_re = spam_re

        # Precompile all regexes for speed
        self._url_re = re.compile(r'https?://\S+|www\.\S+')
        self._mention_re = re.compile(r'@\w+')
        self._hashtag_re = re.compile(r'#(\w+)')
        self._html_re = re.compile(r'<[^>]+>')
        self._devanagari_re = re.compile(r'[\u0900-\u097F]+')
        self._repeat_re = re.compile(r'(.)\1{2,}')  # aaa → aa (keeps doubles)
        self._repeat_word_re = re.compile(r'\b(\w+)(?:\s+\1){2,}\b')  # word word word → word
        self._whitespace_re = re.compile(r'\s+')
        self._punct_re = re.compile(r'[^\w\s]')
        self._spam_re = re.compile('|'.join(SPAM_PATTERNS), re.IGNORECASE)
        self._laugh_re = re.compile(
            r'\b(?:ha){3,}\b|\b(?:he){3,}\b|\b(?:hi){3,}\b|\b(?:lol+)\b', re.IGNORECASE
        )
        self._number_re = re.compile(r'\b\d+\b')

        # Emoji to sentiment hint mapping (common YouTube emojis)
        self._emoji_map = {
            '❤️': ' love ',
            '😍': ' love ',
            '🥰': ' love ',
            '😂': ' funny ',
            '🤣': ' funny ',
            '😭': ' sad ',
            '💔': ' sad ',
            '😡': ' angry ',
            '🤬': ' angry ',
            '👍': ' good ',
            '🔥': ' amazing ',
            '💯': ' perfect ',
            '⭐': ' good ',
            '😒': ' disappointed ',
            '😤': ' frustrated ',
            '🙏': ' respect ',
            '✅': ' good ',
        }

    def __getstate__(self):
        # Never pickle the derived emoji cache: it must follow the current code.
        state = self.__dict__.copy()
        state.pop('_emoji_items_cache', None)
        return state

    def _emoji_items(self):
        """This cleaner's own emoji map (without U+FE0F), then EXTRA_EMOJI_WORDS it lacks."""
        items = getattr(self, '_emoji_items_cache', None)
        if items is None:
            own = {k.replace(VARIATION_SELECTOR, ''): v for k, v in self._emoji_map.items()}
            items = list(own.items()) + [(k, v) for k, v in EXTRA_EMOJI_WORDS.items() if k not in own]
            self._emoji_items_cache = items
        return items

    def clean(self, text: str) -> str:
        """Clean a single comment."""
        if not isinstance(text, str) or not text.strip():
            return ''

        # 1. Normalize unicode
        text = unicodedata.normalize('NFKC', text)

        # 2. HTML entities
        text = self._html_re.sub(' ', text)

        # 3. Emoji handling
        if self.keep_emojis_as_text:
            text = text.replace(VARIATION_SELECTOR, '')
            for emoji, replacement in self._emoji_items():
                text = text.replace(emoji, replacement)

        # 4. Remove URLs
        text = self._url_re.sub(' ', text)

        # 5. Remove mentions
        text = self._mention_re.sub(' ', text)

        # 6. Hashtags — keep the word, remove the #
        text = self._hashtag_re.sub(r' \1 ', text)

        # 7. Remove/transliterate Devanagari
        #    (keep it — the model won't understand it well anyway, better remove)
        text = self._devanagari_re.sub(' ', text)

        # 8. Lowercase
        text = text.lower()

        # 9. Spam detection — mark as neutral noise
        # getattr: cleaners unpickled from older versions lack these attributes
        spam_re = getattr(self, 'spam_re', None) or SPAM_RE
        if self.remove_spam and spam_re.search(text.strip()):
            return ''

        # 10. Normalize laughs
        text = self._laugh_re.sub(' laugh ', text)

        # 11. Remove numbers (generally not useful for sentiment)
        text = self._number_re.sub(' ', text)

        # 12. Remove punctuation (keep spaces)
        text = re.sub(r'[^\w\s]', ' ', text)

        # 13. Normalize repeated characters: "sooooo" → "soo"
        if self.normalize_repeats:
            text = self._repeat_re.sub(r'\1\1', text)

        # 14. Remove repeated words: "good good good" → "good"
        text = self._repeat_word_re.sub(r'\1', text)

        # 15. Remove stopwords (optional — usually disabled for DL)
        if self.remove_stopwords:
            words = text.split()
            stop = getattr(self, 'stopwords', None) or NEPALI_ROMAN_STOPWORDS
            words = [w for w in words if w not in stop]
            text = ' '.join(words)

        # 16. Collapse whitespace
        text = self._whitespace_re.sub(' ', text).strip()

        # 17. Length filter
        if len(text) < self.min_length:
            return ''

        return text

    def batch_clean(
        self,
        texts: List[str],
        show_progress: bool = False,
        n_workers: int = 4,
    ) -> List[str]:
        """
        Clean texts in parallel using threads.
        Regex operations release Python's GIL so threads genuinely overlap.
        Falls back to single-threaded for batches under 500 (overhead not worth it).
        """
        if len(texts) < 500 or n_workers <= 1:
            if show_progress:
                try:
                    from tqdm import tqdm

                    return [self.clean(t) for t in tqdm(texts, desc='Cleaning')]
                except ImportError:
                    pass
            return [self.clean(t) for t in texts]

        from concurrent.futures import ThreadPoolExecutor

        chunk_size = max(1, len(texts) // n_workers)
        chunks = [texts[i : i + chunk_size] for i in range(0, len(texts), chunk_size)]
        results = [None] * len(chunks)

        def clean_chunk(args):
            idx, chunk = args
            return idx, [self.clean(t) for t in chunk]

        with ThreadPoolExecutor(max_workers=n_workers) as executor:
            for idx, cleaned_chunk in executor.map(clean_chunk, enumerate(chunks)):
                results[idx] = cleaned_chunk

        flattened = []
        for chunk in results:
            flattened.extend(chunk)
        return flattened

    def save(self, path: str):
        with open(path, 'wb') as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path: str) -> 'TextCleaner':
        with open(path, 'rb') as f:
            return pickle.load(f)


# ── TF-IDF Feature Extraction (old baseline only) ─────────────────────────
# SciPy and scikit-learn are imported inside TFIDFExtractor, not here: the server
# imports this module for TextCleaner and skip_reason and must run without them
# (requirements/serve.txt; the old baseline's libraries are in requirements/baseline.txt).


class TFIDFExtractor:
    """
    Combined word + character TF-IDF for text classification.

    WHY CHARACTER N-GRAMS?
      Romanized Nepali: "ramro", "raaam", "ramrooo" all mean "good/nice"
      Character n-grams handle spelling variants better than word-level features.
      This is critical for code-mixed text where spelling is inconsistent.
    """

    def __init__(self, config=None):
        from sklearn.feature_extraction.text import TfidfVectorizer

        if config is None:
            from config import TFIDFConfig

            config = TFIDFConfig

        self.word_vectorizer = TfidfVectorizer(
            max_features=config.WORD_MAX_FEATURES,
            ngram_range=config.WORD_NGRAM_RANGE,
            min_df=config.WORD_MIN_DF,
            max_df=config.WORD_MAX_DF,
            sublinear_tf=config.WORD_SUBLINEAR_TF,
            analyzer='word',
            token_pattern=r'\b\w+\b',
        )

        self.char_vectorizer = TfidfVectorizer(
            max_features=config.CHAR_MAX_FEATURES,
            ngram_range=config.CHAR_NGRAM_RANGE,
            min_df=config.CHAR_MIN_DF,
            max_df=config.CHAR_MAX_DF,
            sublinear_tf=config.CHAR_SUBLINEAR_TF,
            analyzer='char_wb',
        )

        self.word_weight = config.WORD_WEIGHT
        self.char_weight = config.CHAR_WEIGHT
        self.fitted = False

    def fit(self, texts: List[str]) -> 'TFIDFExtractor':
        print('[TFIDF] Fitting word vectorizer...')
        self.word_vectorizer.fit(texts)
        print(f'[TFIDF] Word vocab size: {len(self.word_vectorizer.vocabulary_)}')

        print('[TFIDF] Fitting char vectorizer...')
        self.char_vectorizer.fit(texts)
        print(f'[TFIDF] Char vocab size: {len(self.char_vectorizer.vocabulary_)}')

        self.fitted = True
        return self

    def transform(self, texts: List[str]) -> 'sp.csr_matrix':  # noqa: F821
        import scipy.sparse as sp

        if not self.fitted:
            raise RuntimeError('TFIDFExtractor must be fitted before transform.')

        word_features = self.word_vectorizer.transform(texts)
        char_features = self.char_vectorizer.transform(texts)

        # Weighted hstack
        combined = sp.hstack(
            [
                word_features * self.word_weight,
                char_features * self.char_weight,
            ]
        )
        return combined

    def fit_transform(self, texts: List[str]) -> 'sp.csr_matrix':  # noqa: F821
        self.fit(texts)
        return self.transform(texts)

    def save(self, word_path: str, char_path: str):
        with open(word_path, 'wb') as f:
            pickle.dump(self.word_vectorizer, f)
        with open(char_path, 'wb') as f:
            pickle.dump(self.char_vectorizer, f)
        print(f'[TFIDF] Saved vectorizers → {word_path}, {char_path}')

    @classmethod
    def load(
        cls,
        word_path: str,
        char_path: str,
        word_weight: Optional[float] = None,
        char_weight: Optional[float] = None,
    ) -> 'TFIDFExtractor':
        """
        Load fitted vectorizers. Pass the weights recorded at training time
        (ml_meta.json, audit MC-07); if omitted, TFIDFConfig's values are used.
        """
        obj = cls.__new__(cls)
        with open(word_path, 'rb') as f:
            obj.word_vectorizer = pickle.load(f)
        with open(char_path, 'rb') as f:
            obj.char_vectorizer = pickle.load(f)
        if word_weight is None or char_weight is None:
            from config import TFIDFConfig

            word_weight, char_weight = TFIDFConfig.WORD_WEIGHT, TFIDFConfig.CHAR_WEIGHT
        obj.word_weight = word_weight
        obj.char_weight = char_weight
        obj.fitted = True
        return obj


# ── Quick test ─────────────────────────────────────────────────────────────
if __name__ == '__main__':
    cleaner = TextCleaner()
    test_comments = [
        "This video is absolutely amazing! Loved it so much 🔥",
        "vayo ni yaar ekdam ramro video thiyo",
        "kasto bakwas video ho yaar, time waste bhayo",
        "Good content keep it up bro 👍",
        "sub 4 sub please visit my channel",
        "राम्रो भिडियो",  # Devanagari (will be stripped)
        "😂😂😂 hahahahaha so funny yaar",
    ]
    cleaned = cleaner.batch_clean(test_comments)
    for orig, clean in zip(test_comments, cleaned):
        print(f'  Original : {orig}')
        print(f'  Cleaned  : {clean}')
        print()
