import numpy as np

def compute_mrr_at_k(relevant_ranks: list, k: int = 10) -> float:
    ranks = [r for r in relevant_ranks if r <= k]
    if not ranks: return 0.0
    return float(np.mean([1.0 / r for r in ranks]))
