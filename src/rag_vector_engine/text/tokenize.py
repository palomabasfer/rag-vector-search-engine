"""Lower-casing, stop-word removal and a light plural stemmer: enough for BM25 on English text."""

from __future__ import annotations

import re

from .stopwords import STOP_WORDS

_TOKEN = re.compile(r"[a-z0-9]+(?:[-'][a-z0-9]+)*")


def _stem(word: str) -> str:
    """Strip common plural endings ('cells' -> 'cell', 'studies' -> 'study')."""
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def tokenize(text: str, stop_words: frozenset = STOP_WORDS) -> list[str]:
    return [_stem(w) for w in _TOKEN.findall(text.lower()) if w not in stop_words and len(w) > 1]
