"""Retrieval-augmented question answering without a language model.

Documents are cut into overlapping chunks, embedded and indexed with HNSW (dense) and BM25
(lexical). A question is answered by fusing both rankings, then returning the best chunks
with their source and the sentences that match the question best. The "answer" is
*extractive*: it quotes the corpus, it never generates text, so every word can be traced to a
cited passage.
"""

from __future__ import annotations

import re
import time
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from ..index import HNSWIndex
from ..retrieval import reciprocal_rank_fusion
from ..text import BM25Index, Chunk, chunk_document, tokenize
from ..text.embedders import Embedder

_SENTENCE = re.compile(r"(?<=[.!?])\s+")


@dataclass
class Passage:
    document: int
    title: str
    text: str
    start: int
    end: int
    score: float
    best_sentence: str


@dataclass
class Answer:
    question: str
    passages: list[Passage]
    extract: str
    milliseconds: float
    distance_computations: float = 0.0
    notes: dict = field(default_factory=dict)


class RAGPipeline:
    def __init__(
        self,
        embedder: Embedder,
        max_words: int = 120,
        overlap_words: int = 20,
        M: int = 16,
        ef_construction: int = 100,
        seed: int = 0,
    ):
        self.embedder = embedder
        self.max_words, self.overlap_words = max_words, overlap_words
        self.hnsw = HNSWIndex(M, ef_construction, seed=seed)
        self.bm25 = BM25Index()
        self.chunks: list[Chunk] = []
        self.titles: list[str] = []

    def add_documents(
        self,
        texts: Sequence[str],
        titles: Sequence[str] | None = None,
        vectors: np.ndarray | None = None,
        graph: HNSWIndex | None = None,
    ) -> int:
        """Chunk, embed and index.

        `vectors` may hold the chunk embeddings if already computed, and `graph` an HNSW index
        already built over exactly those chunks (for example loaded from disk).
        """
        titles = list(titles) if titles is not None else [""] * len(texts)
        base = len(self.titles)
        new = []
        for offset, text in enumerate(texts):
            new += chunk_document(text, base + offset, self.max_words, self.overlap_words)
        self.titles += titles
        self.chunks += new
        if graph is not None:
            if len(graph) != len(new) or self.hnsw.count:
                raise ValueError(f"graph holds {len(graph)} vectors for {len(new)} new chunks")
            self.hnsw = graph
        else:
            if vectors is None:
                vectors = self.embedder.encode([c.text for c in new])
            elif len(vectors) != len(new):
                raise ValueError(f"{len(vectors)} vectors for {len(new)} chunks")
            self.hnsw.add(vectors)
        self.bm25 = BM25Index()
        self.bm25.add([c.text for c in self.chunks])
        return len(new)

    def retrieve(self, question: str, k: int = 5, depth: int = 50) -> tuple[list[Passage], float]:
        vector = self.embedder.encode([question])
        found = self.hnsw.search(vector, depth, ef_search=max(depth, 50))
        lexical, _ = self.bm25.search([question], depth)
        ids, scores = reciprocal_rank_fusion([found.ids, lexical], depth * 2)
        passages, seen = [], set()
        for chunk_id, score in zip(ids[0], scores[0]):
            if chunk_id < 0:
                continue
            chunk = self.chunks[chunk_id]
            if chunk.document in seen:  # one passage per document keeps answers diverse
                continue
            seen.add(chunk.document)
            passages.append(
                Passage(
                    chunk.document,
                    self.titles[chunk.document],
                    chunk.text,
                    chunk.start,
                    chunk.end,
                    float(score),
                    self._best_sentence(question, chunk.text),
                )
            )
            if len(passages) == k:
                break
        return passages, float(found.distance_computations[0])

    def ask(self, question: str, k: int = 5) -> Answer:
        start = time.perf_counter()
        passages, work = self.retrieve(question, k)
        extract = " ".join(f"{p.best_sentence} [{i + 1}]" for i, p in enumerate(passages[:3]))
        return Answer(
            question,
            passages,
            extract,
            (time.perf_counter() - start) * 1000,
            work,
            {"chunks": len(self.chunks), "mode": "extractive"},
        )

    @staticmethod
    def _best_sentence(question: str, text: str) -> str:
        sentences = [s for s in _SENTENCE.split(text) if s.strip()] or [text]
        wanted = set(tokenize(question))
        overlap = [len(wanted & set(tokenize(s))) for s in sentences]
        return sentences[int(np.argmax(overlap))].strip()
