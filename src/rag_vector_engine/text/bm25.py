"""Okapi BM25 over a sparse term-document matrix.

score(q, d) = sum over query terms t of
    idf(t) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * |d| / avg|d|))
with the non-negative idf  log(1 + (N - df + 0.5) / (df + 0.5)), as used by Lucene.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import scipy.sparse as sp

from .tokenize import tokenize


class BM25Index:
    def __init__(self, k1: float = 1.2, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.vocabulary: dict[str, int] = {}
        self.weights = sp.csr_matrix((0, 0), dtype=np.float32)  # [terms, documents]
        self.n_documents = 0

    def __len__(self) -> int:
        return self.n_documents

    def add(self, texts: Sequence[str]) -> None:
        """Index `texts`. Replaces any previous content."""
        rows, cols, counts = [], [], []
        lengths = np.zeros(len(texts))
        self.vocabulary = {}
        for doc, text in enumerate(texts):
            tokens = tokenize(text)
            lengths[doc] = len(tokens)
            frequency: dict[int, int] = {}
            for token in tokens:
                term = self.vocabulary.setdefault(token, len(self.vocabulary))
                frequency[term] = frequency.get(term, 0) + 1
            rows.extend(frequency.keys())
            cols.extend([doc] * len(frequency))
            counts.extend(frequency.values())
        n_terms, n_docs = len(self.vocabulary), len(texts)
        tf = sp.csr_matrix((counts, (rows, cols)), shape=(n_terms, n_docs), dtype=np.float64)
        document_frequency = np.diff(tf.indptr)
        idf = np.log1p((n_docs - document_frequency + 0.5) / (document_frequency + 0.5))
        norm = self.k1 * (1 - self.b + self.b * lengths / max(lengths.mean(), 1e-9))
        tf = tf.tocoo()
        weight = idf[tf.row] * tf.data * (self.k1 + 1) / (tf.data + norm[tf.col])
        self.weights = sp.csr_matrix((weight, (tf.row, tf.col)), shape=tf.shape, dtype=np.float32)
        self.n_documents = n_docs

    def scores(self, queries: Sequence[str]) -> np.ndarray:
        """BM25 score of every document for every query: [n_queries, n_documents]."""
        rows, cols = [], []
        for row, query in enumerate(queries):
            for term in {self.vocabulary[t] for t in tokenize(query) if t in self.vocabulary}:
                rows.append(row)
                cols.append(term)
        selector = sp.csr_matrix(
            (np.ones(len(rows), dtype=np.float32), (rows, cols)),
            shape=(len(queries), len(self.vocabulary)),
        )
        return np.asarray((selector @ self.weights).todense())

    def search(self, queries: Sequence[str], k: int) -> tuple[np.ndarray, np.ndarray]:
        """Top-k document ids and scores per query, best first."""
        scores = self.scores(queries)
        k = min(k, scores.shape[1])
        top = np.argpartition(-scores, k - 1, axis=1)[:, :k]
        rows = np.arange(len(top))[:, None]
        order = np.argsort(-scores[rows, top], axis=1)
        top = top[rows, order]
        return top, scores[rows, top]
