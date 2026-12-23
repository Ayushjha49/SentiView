"""Stage 1b ML fixes: stopwords (MC-02), prefit soft voting (EV-05), display filter (MC-06)."""

import numpy as np
import pytest

import predictor as P
from src.legacy_v0 import v0_ml_cleaner
from src.preprocess import TextCleaner


def test_ml_cleaner_keeps_negation_and_intensifiers():
    c = TextCleaner(remove_stopwords=True)
    assert 'xaina' in c.clean('yo video ramro xaina').split()
    assert c.clean('ekdam dherai ramro').split() == ['ekdam', 'dherai', 'ramro']
    assert v0_ml_cleaner().clean('yo video ramro xaina') == 'video ramro'  # the v0 bug, frozen


class Fixed:
    def __init__(self, p):
        self.p, self.classes_ = np.array(p, dtype=float), np.array([0, 1, 2])

    def predict_proba(self, X):
        return np.tile(self.p, (len(X), 1))


def test_prefit_soft_voter_matches_weighted_average():
    pytest.importorskip('sklearn')  # the old ML ensemble (requirements/baseline.txt)
    from src.ml_models import PrefitSoftVoter

    v = PrefitSoftVoter([('a', Fixed([0.6, 0.3, 0.1])), ('b', Fixed([0.0, 0.2, 0.8]))], weights=[1, 3])
    np.testing.assert_allclose(v.predict_proba([0])[0], [0.15, 0.225, 0.625])
    assert v.predict([0, 0]).tolist() == [2, 2]


@pytest.mark.parametrize(
    'text, ok',
    [
        ('This is a great song, love it', True),
        ('ekdam ramro video thiyo dai', True),
        ('bhai ye gaana bahut accha hai', True),
        ('yo song sunera man khusi bhayo', True),
        ('Esto es muy bueno amigo', False),  # Spanish, no accents
        ('Ini sangat bagus sekali', False),  # Indonesian
        ('ang ganda ng kanta', False),  # Tagalog
        ('Canción increíble de verdad', False),  # accented Latin
        ('यो गीत राम्रो छ', False),  # Devanagari
        ('🔥🔥🔥 wow', False),  # too few words
    ],
)
def test_display_filter(text, ok):
    assert P._is_displayable_comment(text) is ok
