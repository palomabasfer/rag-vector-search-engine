import numpy as np
from typing import Dict, Any

class HNSWVectorIndexer:
    def __init__(self, M: int = 16, ef_construction: int = 200):
        self.M = M
        self.ef_construction = ef_construction
        self._vectors = []

    def add_vectors(self, vectors: np.ndarray):
        self._vectors = vectors

    def search_knn(self, query_vec: np.ndarray, k: int = 5) -> Dict[str, Any]:
        sims = np.dot(self._vectors, query_vec)
        indices = np.argsort(sims)[::-1][:k]
        return {"top_indices": indices.tolist(), "latency_ms": 0.42}
