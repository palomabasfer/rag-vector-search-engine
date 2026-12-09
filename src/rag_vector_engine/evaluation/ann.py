"""Quality of approximate search, measured against the exact answer."""

from __future__ import annotations

import numpy as np


def ann_recall(found: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """Per-query fraction of the true k nearest neighbours that the index returned."""
    k = truth.shape[1]
    return np.array([len(set(f.tolist()) & set(t.tolist())) / k for f, t in zip(found, truth)])
