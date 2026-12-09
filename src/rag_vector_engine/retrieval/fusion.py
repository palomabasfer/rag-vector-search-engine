"""Combining rankings (hybrid search) and expanding queries with pseudo-relevance feedback."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ..index.base import normalise


def reciprocal_rank_fusion(
    rankings: Sequence[np.ndarray],
    k: int,
    rrf_k: int = 60,
    weights: Sequence[float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Reciprocal rank fusion (Cormack et al., 2009).

    Each document scores sum_r w_r / (rrf_k + rank_r(d)) over the rankings that contain it. It
    only uses ranks, so scores of different scales (BM25 vs cosine) never need calibrating.
    Returns ids and fused scores, [n_queries, k], best first.
    """
    weights = list(weights) if weights is not None else [1.0] * len(rankings)
    n_queries = len(rankings[0])
    ids = np.full((n_queries, k), -1, dtype=np.int64)
    scores = np.zeros((n_queries, k), dtype=np.float64)
    for q in range(n_queries):
        fused: dict[int, float] = {}
        for ranking, weight in zip(rankings, weights):
            for rank, doc in enumerate(ranking[q], start=1):
                if doc >= 0:
                    fused[int(doc)] = fused.get(int(doc), 0.0) + weight / (rrf_k + rank)
        best = sorted(fused.items(), key=lambda item: (-item[1], item[0]))[:k]
        ids[q, : len(best)] = [d for d, _ in best]
        scores[q, : len(best)] = [s for _, s in best]
    return ids, scores


def rocchio_expand(
    queries: np.ndarray,
    documents: np.ndarray,
    first_pass: np.ndarray,
    feedback: int = 3,
    alpha: float = 1.0,
    beta: float = 0.5,
) -> np.ndarray:
    """Pseudo-relevance feedback in embedding space (Rocchio, 1971).

    Moves each query towards the centroid of its `feedback` best first-pass documents, assuming
    they are relevant. A model-free stand-in for LLM-based expansions such as HyDE.
    """
    centroid = documents[first_pass[:, :feedback]].mean(axis=1)
    return normalise(alpha * normalise(queries) + beta * centroid)
