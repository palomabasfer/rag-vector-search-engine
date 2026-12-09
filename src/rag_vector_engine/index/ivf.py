"""Inverted-file index: cluster the vectors, then only scan the clusters closest to the query."""

from __future__ import annotations

import numpy as np

from .base import SearchResult, normalise


def spherical_kmeans(vectors: np.ndarray, k: int, iterations: int, seed: int) -> np.ndarray:
    """K-means with cosine similarity, on unit vectors. Returns unit centroids [k, dim]."""
    rng = np.random.default_rng(seed)
    centroids = vectors[rng.choice(len(vectors), size=k, replace=False)].copy()
    for _ in range(iterations):
        assignment = np.argmax(vectors @ centroids.T, axis=1)
        for cluster in range(k):
            members = vectors[assignment == cluster]
            if len(members):
                centroids[cluster] = members.sum(axis=0)
            else:  # re-seed empty clusters on a random point
                centroids[cluster] = vectors[rng.integers(len(vectors))]
        centroids = normalise(centroids)
    return centroids


class IVFIndex:
    name = "ivf"

    def __init__(self, n_lists: int = 64, n_probe: int = 4, iterations: int = 10, seed: int = 0):
        self.n_lists, self.n_probe, self.iterations, self.seed = n_lists, n_probe, iterations, seed
        self.vectors = np.empty((0, 0), dtype=np.float32)
        self.centroids = np.empty((0, 0), dtype=np.float32)
        self.lists: list[np.ndarray] = []

    def add(self, vectors: np.ndarray) -> None:
        """Builds the index in one go; adding more vectors later retrains it from scratch."""
        vectors = normalise(vectors)
        self.vectors = vectors if len(self.vectors) == 0 else np.vstack([self.vectors, vectors])
        n_lists = min(self.n_lists, len(self.vectors))
        self.centroids = spherical_kmeans(self.vectors, n_lists, self.iterations, self.seed)
        assignment = np.argmax(self.vectors @ self.centroids.T, axis=1)
        self.lists = [np.flatnonzero(assignment == c) for c in range(n_lists)]

    def __len__(self) -> int:
        return len(self.vectors)

    def memory_bytes(self) -> int:
        return int(self.vectors.nbytes + self.centroids.nbytes + sum(a.nbytes for a in self.lists))

    def search(self, queries: np.ndarray, k: int, n_probe: int | None = None) -> SearchResult:
        queries = normalise(np.atleast_2d(queries))
        n_probe = min(n_probe or self.n_probe, len(self.lists))
        ids = np.full((len(queries), k), -1, dtype=np.int64)
        similarity = np.full((len(queries), k), -np.inf, dtype=np.float32)
        work = np.zeros(len(queries), dtype=np.int64)
        centroid_scores = queries @ self.centroids.T
        for row, query in enumerate(queries):
            probes = np.argpartition(-centroid_scores[row], n_probe - 1)[:n_probe]
            candidates = np.concatenate([self.lists[c] for c in probes])
            scores = self.vectors[candidates] @ query
            work[row] = len(self.centroids) + len(candidates)
            top = np.argsort(-scores)[:k]
            ids[row, : len(top)] = candidates[top]
            similarity[row, : len(top)] = scores[top]
        return SearchResult(ids, similarity, work)
