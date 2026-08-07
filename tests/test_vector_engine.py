import numpy as np
from src.indexing.hnsw_indexer import HNSWVectorIndexer
from src.evaluation.ranking_metrics import compute_mrr_at_k

def test_hnsw():
    idx = HNSWVectorIndexer()
    idx.add_vectors(np.random.randn(20, 64))
    res = idx.search_knn(np.random.randn(64), 3)
    assert len(res["top_indices"]) == 3

def test_mrr():
    mrr = compute_mrr_at_k([1, 2, 5], 10)
    assert mrr > 0.0
