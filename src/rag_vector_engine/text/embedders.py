"""Text embedders. Neural embeddings need the optional `neural` extra; LSA works out of the box."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

import numpy as np

from ..index.base import normalise


class Embedder(Protocol):
    name: str
    dimension: int

    def encode(self, texts: Sequence[str], batch_size: int = 64) -> np.ndarray: ...


class SentenceTransformerEmbedder:
    """all-MiniLM-L6-v2 by default: 384 dimensions, trained for semantic similarity."""

    def __init__(
        self, model: str = "sentence-transformers/all-MiniLM-L6-v2", max_tokens: int = 256
    ):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as error:  # pragma: no cover - depends on the environment
            raise ImportError('Install the neural extra: pip install -e ".[neural]"') from error
        self.name = f"{model}@{max_tokens}"
        self._model = SentenceTransformer(model, device="cpu")
        self._model.max_seq_length = max_tokens
        self.dimension = int(self._model.get_sentence_embedding_dimension())

    def encode(self, texts: Sequence[str], batch_size: int = 64) -> np.ndarray:
        # Sorting by length keeps batches homogeneous, which is much faster on a CPU.
        order = np.argsort([len(t) for t in texts])
        vectors = self._model.encode(
            [texts[i] for i in order], batch_size=batch_size, show_progress_bar=False
        )
        result = np.empty_like(vectors)
        result[order] = vectors
        return normalise(result)


class LSAEmbedder:
    """Latent semantic analysis: TF-IDF followed by a truncated SVD. Classic and dependency-free."""

    def __init__(self, dimension: int = 256, seed: int = 0):
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.dimension = dimension
        self.name = f"lsa-{dimension}"
        self._tfidf = TfidfVectorizer(sublinear_tf=True, stop_words="english", min_df=2)
        self._svd = TruncatedSVD(dimension, random_state=seed)

    def fit(self, texts: Sequence[str]) -> LSAEmbedder:
        matrix = self._tfidf.fit_transform(texts)
        # A tiny corpus cannot support more components than it has terms or documents.
        limit = min(matrix.shape) - 1
        self._svd.n_components = self.dimension = min(self.dimension, limit)
        self._svd.fit(matrix)
        return self

    def encode(self, texts: Sequence[str], batch_size: int = 64) -> np.ndarray:
        return normalise(self._svd.transform(self._tfidf.transform(texts)))


def cached_encode(embedder: Embedder, texts: Sequence[str], cache: str | Path) -> np.ndarray:
    """Encode once and reuse: embedding a corpus is by far the slowest step of the pipeline."""
    cache = Path(cache)
    digest = hashlib.sha256("\x00".join(texts).encode()).hexdigest()[:16]
    key = {"embedder": embedder.name, "n": len(texts), "texts": digest}
    meta = cache.with_suffix(".json")
    if cache.exists() and meta.exists() and json.loads(meta.read_text()) == key:
        return np.load(cache)
    vectors = embedder.encode(texts).astype(np.float32)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, vectors)
    meta.write_text(json.dumps(key))
    return vectors
