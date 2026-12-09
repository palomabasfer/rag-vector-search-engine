"""Exact search: compare the query with every stored vector. The ground truth for the others."""

from __future__ import annotations

import numpy as np

from .base import SearchResult, normalise


class FlatIndex:
    name = "flat"

    def __init__(self) -> None:
        self.vectors = np.empty((0, 0), dtype=np.float32)

    def add(self, vectors: np.ndarray) -> None:
        vectors = normalise(vectors)
        self.vectors = vectors if len(self.vectors) == 0 else np.vstack([self.vectors, vectors])

    def __len__(self) -> int:
        return len(self.vectors)

    def memory_bytes(self) -> int:
        return int(self.vectors.nbytes)

    def search(self, queries: np.ndarray, k: int, batch_size: int = 256) -> SearchResult:
        queries = normalise(np.atleast_2d(queries))
        k = min(k, len(self))
        ids = np.empty((len(queries), k), dtype=np.int64)
        similarity = np.empty((len(queries), k), dtype=np.float32)
        for start in range(0, len(queries), batch_size):
            scores = queries[start : start + batch_size] @ self.vectors.T
            top = np.argpartition(-scores, k - 1, axis=1)[:, :k]
            rows = np.arange(len(top))[:, None]
            order = np.argsort(-scores[rows, top], axis=1)
            top = top[rows, order]
            ids[start : start + len(top)] = top
            similarity[start : start + len(top)] = scores[rows, top]
        return SearchResult(ids, similarity, np.full(len(queries), len(self), dtype=np.int64))
