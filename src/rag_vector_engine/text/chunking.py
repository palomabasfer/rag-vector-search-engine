"""Sentence-aware chunking with overlap, keeping character offsets so results can be cited."""

from __future__ import annotations

import re
from dataclasses import dataclass

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[\"'])")


@dataclass
class Chunk:
    document: int  # index of the source document
    index: int  # position of the chunk inside the document
    text: str
    start: int  # character span in the source document
    end: int


def sentence_spans(text: str) -> list[tuple[int, int]]:
    spans, start = [], 0
    for match in _SENTENCE_END.finditer(text):
        spans.append((start, match.start()))
        start = match.end()
    if start < len(text):
        spans.append((start, len(text)))
    return [(a, b) for a, b in spans if text[a:b].strip()]


def chunk_document(
    text: str, document: int = 0, max_words: int = 120, overlap_words: int = 20
) -> list[Chunk]:
    """Pack whole sentences into chunks of at most `max_words`.

    Consecutive chunks share roughly `overlap_words` words (whole sentences from the end of the
    previous chunk), so a fact that straddles a boundary stays together in one of them. A sentence
    longer than `max_words` is cut at word boundaries.
    """
    if overlap_words >= max_words:
        raise ValueError("overlap_words must be smaller than max_words")
    pieces: list[tuple[int, int, int]] = []  # (start, end, n_words) of each unit
    for a, b in sentence_spans(text):
        words = list(re.finditer(r"\S+", text[a:b]))
        if len(words) <= max_words:
            pieces.append((a, b, len(words)))
            continue
        for i in range(0, len(words), max_words):
            part = words[i : i + max_words]
            pieces.append((a + part[0].start(), a + part[-1].end(), len(part)))

    chunks: list[Chunk] = []
    current: list[tuple[int, int, int]] = []
    size = 0

    def flush() -> None:
        start, end = current[0][0], current[-1][1]
        chunks.append(Chunk(document, len(chunks), text[start:end], start, end))

    for piece in pieces:
        if current and size + piece[2] > max_words:
            flush()
            kept, carried = [], 0
            for unit in reversed(current):  # carry the tail of the previous chunk forward
                if carried + unit[2] > overlap_words:
                    break
                kept.insert(0, unit)
                carried += unit[2]
            current, size = kept, carried
        current.append(piece)
        size += piece[2]
    if current:
        flush()
    return chunks
