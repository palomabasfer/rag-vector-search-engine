import numpy as np
from typing import List, Tuple, Dict, Any
from sklearn.feature_extraction.text import TfidfVectorizer
from src.chunking.splitter import DocumentChunk


class VectorStore:
    """In-memory Vector Database supporting semantic indexing and cosine similarity search."""

    def __init__(self):
        self.vectorizer = TfidfVectorizer()
        self.chunks: List[DocumentChunk] = []
        self.embeddings: np.ndarray = None
        self.is_fitted = False

    def add_chunks(self, chunks: List[DocumentChunk]):
        if not chunks:
            return

        self.chunks = chunks
        texts = [c.text for c in chunks]
        tfidf_matrix = self.vectorizer.fit_transform(texts)
        self.embeddings = tfidf_matrix.toarray()
        self.is_fitted = True

    def similarity_search(self, query: str, top_k: int = 3) -> List[Tuple[DocumentChunk, float]]:
        if not self.is_fitted:
            raise ValueError("VectorStore has not been populated with document chunks.")

        query_vec = self.vectorizer.transform([query]).toarray()[0]
        query_norm = np.linalg.norm(query_vec) + 1e-8

        # Compute cosine similarity across all document chunk embeddings
        scores = []
        for idx, doc_vec in enumerate(self.embeddings):
            doc_norm = np.linalg.norm(doc_vec) + 1e-8
            similarity = np.dot(query_vec, doc_vec) / (query_norm * doc_norm)
            scores.append((self.chunks[idx], float(similarity)))

        # Sort descending by cosine similarity score
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]
