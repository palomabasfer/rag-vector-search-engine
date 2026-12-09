"""Ranking metrics with graded relevance. Every function returns one value per query.

`ranked` is [n_queries, >=k] of document indices, best first (-1 pads short lists).
`relevance[q]` maps a document index to its relevance grade (> 0 means relevant).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def relevance_by_index(
    qrels: dict[str, dict[str, int]], query_ids: Sequence[str], doc_ids: Sequence[str]
) -> list[dict[int, int]]:
    position = {doc: i for i, doc in enumerate(doc_ids)}
    return [
        {position[d]: g for d, g in qrels.get(q, {}).items() if d in position and g > 0}
        for q in query_ids
    ]


def _grades(ranked: np.ndarray, relevance: Sequence[dict[int, int]], k: int) -> np.ndarray:
    grades = np.zeros((len(ranked), k))
    for q, row in enumerate(ranked):
        for rank, doc in enumerate(row[:k]):
            grades[q, rank] = relevance[q].get(int(doc), 0)
    return grades


def ndcg_at_k(ranked, relevance, k: int = 10) -> np.ndarray:
    """DCG of the ranking divided by the DCG of the best possible one (linear gain)."""
    discount = 1.0 / np.log2(np.arange(2, k + 2))
    dcg = (_grades(ranked, relevance, k) * discount).sum(axis=1)
    ideal = np.zeros(len(ranked))
    for q, rels in enumerate(relevance):
        best = sorted(rels.values(), reverse=True)[:k]
        ideal[q] = (np.asarray(best) * discount[: len(best)]).sum()
    return np.divide(dcg, ideal, out=np.zeros_like(dcg), where=ideal > 0)


def recall_at_k(ranked, relevance, k: int = 10) -> np.ndarray:
    hits = (_grades(ranked, relevance, k) > 0).sum(axis=1)
    total = np.array([len(r) for r in relevance], dtype=float)
    return np.divide(hits, total, out=np.zeros(len(ranked)), where=total > 0)


def precision_at_k(ranked, relevance, k: int = 10) -> np.ndarray:
    return (_grades(ranked, relevance, k) > 0).sum(axis=1) / k


def mrr_at_k(ranked, relevance, k: int = 10) -> np.ndarray:
    """Reciprocal rank of the first relevant document within the top k, else 0."""
    relevant = _grades(ranked, relevance, k) > 0
    first = np.where(relevant.any(axis=1), relevant.argmax(axis=1) + 1, np.inf)
    return 1.0 / first


def average_precision(ranked, relevance, k: int = 10) -> np.ndarray:
    relevant = _grades(ranked, relevance, k) > 0
    precision = np.cumsum(relevant, axis=1) / np.arange(1, k + 1)
    total = np.array([min(len(r), k) for r in relevance], dtype=float)
    return np.divide(
        (precision * relevant).sum(axis=1), total, out=np.zeros(len(ranked)), where=total > 0
    )
