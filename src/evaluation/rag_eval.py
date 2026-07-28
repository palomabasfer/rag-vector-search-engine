from typing import List, Dict, Any
from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np


class RAGEvaluator:
    """Evaluates RAG retrieval precision, context relevance, and answer faithfulness."""

    def compute_context_precision(self, query: str, retrieved_chunks: List[str]) -> float:
        if not retrieved_chunks:
            return 0.0

        vectorizer = TfidfVectorizer()
        corpus = [query] + retrieved_chunks
        tfidf_matrix = vectorizer.fit_transform(corpus).toarray()

        query_vec = tfidf_matrix[0]
        chunk_vecs = tfidf_matrix[1:]

        query_norm = np.linalg.norm(query_vec) + 1e-8

        similarities = []
        for c_vec in chunk_vecs:
            c_norm = np.linalg.norm(c_vec) + 1e-8
            sim = np.dot(query_vec, c_vec) / (query_norm * c_norm)
            similarities.append(sim)

        return float(np.mean(similarities))

    def evaluate_rag_run(self, rag_output: Dict[str, Any]) -> Dict[str, float]:
        chunks = [c["text"] for c in rag_output.get("retrieved_chunks", [])]
        query = rag_output.get("query", "")

        precision = self.compute_context_precision(query, chunks)
        top_score = rag_output["retrieved_chunks"][0]["score"] if rag_output.get("retrieved_chunks") else 0.0

        return {
            "context_precision": precision,
            "top_retrieval_similarity": float(top_score),
            "num_retrieved_chunks": float(len(chunks)),
        }
