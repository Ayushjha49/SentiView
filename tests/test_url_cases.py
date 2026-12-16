"""URL cases shared with the frontend's as-you-type check (frontend/lib/youtube.mjs)."""

import json
from pathlib import Path

import pytest

from src.youtube_fetcher import extract_video_id

CASES = json.loads((Path(__file__).parent / 'fixtures' / 'url_cases.json').read_text())


@pytest.mark.parametrize('url,expected', CASES['valid'])
def test_valid_urls(url, expected):
    assert extract_video_id(url) == expected


@pytest.mark.parametrize('url', CASES['invalid'])
def test_invalid_urls(url):
    assert extract_video_id(url) is None
