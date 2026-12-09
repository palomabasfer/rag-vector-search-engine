"""Common interface. All indexes use cosine similarity on L2-normalised vectors."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np


def normalise(vectors: np.ndarray) -> np.ndarray:
    """Float32 unit vectors, so cosine similarity is a plain inner product."""
    vectors = np.ascontiguousarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.maximum(norms, 1e-12)


@dataclass
class SearchResult:
    """Neighbours of a batch of queries, best first.

    `similarity` is cosine similarity. `distance_computations[i]` counts how many stored vectors
    query i was compared with: a measure of work that does not depend on how fast the code is.
    """

    ids: np.ndarray  # [n_queries, k] int64, -1 where fewer than k were found
    similarity: np.ndarray  # [n_queries, k] float32
    distance_computations: np.ndarray  # [n_queries] int64
    traces: list | None = None  # optional per-query search paths, see HNSWIndex.search


class VectorIndex(Protocol):
    name: str

    def add(self, vectors: np.ndarray) -> None: ...

    def search(self, queries: np.ndarray, k: int) -> SearchResult: ...

    def __len__(self) -> int: ...

    def memory_bytes(self) -> int: ...
