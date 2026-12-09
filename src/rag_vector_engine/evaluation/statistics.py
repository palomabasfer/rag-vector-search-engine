"""Uncertainty over queries: bootstrap intervals, paired tests and FDR correction."""

from __future__ import annotations

import numpy as np


def _resamples(n: int, draws: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, n, size=(draws, n))


def bootstrap_mean(
    values: np.ndarray, draws: int = 2000, seed: int = 0
) -> tuple[float, float, float]:
    """Mean of a per-query metric with a 95% percentile interval (queries are resampled)."""
    values = np.asarray(values, dtype=float)
    means = values[_resamples(len(values), draws, seed)].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(values.mean()), float(low), float(high)


def paired_bootstrap(
    a: np.ndarray, b: np.ndarray, draws: int = 2000, seed: int = 0
) -> tuple[float, float, float, float]:
    """Mean difference a - b over the same queries: (difference, low, high, two-sided p)."""
    difference = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    means = difference[_resamples(len(difference), draws, seed)].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    p = 2 * min((means <= 0).mean(), (means >= 0).mean())
    return float(difference.mean()), float(low), float(high), float(min(1.0, max(p, 1 / draws)))


def benjamini_hochberg(p_values: list[float]) -> list[float]:
    """False-discovery-rate adjusted p-values, in the original order."""
    order = np.argsort(p_values)
    ranked = np.asarray(p_values)[order] * len(p_values) / np.arange(1, len(p_values) + 1)
    adjusted = np.minimum.accumulate(ranked[::-1])[::-1]
    result = np.empty(len(p_values))
    result[order] = np.minimum(adjusted, 1.0)
    return result.tolist()
