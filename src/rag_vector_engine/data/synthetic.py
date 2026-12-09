"""Synthetic vectors, used only to test scaling beyond the size of the real corpora."""

from __future__ import annotations

import numpy as np


def gaussian_mixture(
    n: int, dim: int = 384, clusters: int = 200, spread: float = 0.35, seed: int = 0
) -> np.ndarray:
    """Unit vectors drawn around random cluster centres, like topics in a text corpus."""
    rng = np.random.default_rng(seed)
    centres = rng.standard_normal((clusters, dim)).astype(np.float32)
    centres /= np.linalg.norm(centres, axis=1, keepdims=True)
    members = rng.integers(0, clusters, size=n)
    noise = rng.standard_normal((n, dim)).astype(np.float32) / np.sqrt(dim)
    points = centres[members] + spread * noise
    return (points / np.linalg.norm(points, axis=1, keepdims=True)).astype(np.float32)


TOPICS = (
    "insulin glucose diabetes metabolism",
    "graph neighbour search index",
    "protein folding structure residue",
    "telescope galaxy redshift survey",
)
_FILLER = ("study", "result", "method", "analysis", "data", "model")


def topic_corpus(per_topic: int = 15, seed: int = 0) -> tuple[list[str], np.ndarray]:
    """Tiny labelled text corpus: each document is a bag of words from one topic plus filler."""
    rng = np.random.default_rng(seed)
    texts, topic = [], []
    for index, words in enumerate(TOPICS):
        vocabulary = words.split()
        for _ in range(per_topic):
            body = " ".join(rng.choice(vocabulary, 12)) + " " + " ".join(rng.choice(_FILLER, 6))
            texts.append(body)
            topic.append(index)
    return texts, np.asarray(topic)
