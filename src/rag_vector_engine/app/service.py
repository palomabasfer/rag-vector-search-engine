"""Everything the web app computes. No HTTP here, so it can be tested directly.

The engine (SciFact, embeddings, indexes) loads lazily on first use. PyTorch is imported only to
embed the user's queries, and scikit-learn is never imported in this process (see embeddings.py).
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import numpy as np

from ..config import Config
from ..data import load_scifact
from ..embeddings import embedding_dir
from ..evaluation import relevance_by_index
from ..index import FlatIndex, HNSWIndex
from ..rag import RAGPipeline
from ..retrieval import reciprocal_rank_fusion, rocchio_expand
from ..text import BM25Index, SentenceTransformerEmbedder

METHODS = [
    {
        "id": "bm25",
        "name": "BM25",
        "kind": "lexical",
        "about": "Okapi BM25 over stemmed tokens. Matches words, not meaning.",
    },
    {
        "id": "dense",
        "name": "Dense (exact)",
        "kind": "neural",
        "about": "MiniLM embeddings, exact cosine scan over every document.",
    },
    {
        "id": "hnsw",
        "name": "Dense (HNSW)",
        "kind": "neural",
        "about": "The same embeddings searched through our own HNSW graph.",
    },
    {
        "id": "hybrid",
        "name": "Hybrid (RRF)",
        "kind": "fusion",
        "about": "BM25 and dense rankings merged with reciprocal rank fusion.",
    },
    {
        "id": "prf",
        "name": "Dense + Rocchio",
        "kind": "feedback",
        "about": "Pseudo-relevance feedback: the query moves towards its own top results.",
    },
]


class AppError(ValueError):
    """A problem with the request itself (shown to the user as a message)."""


def snippet(text: str, limit: int = 280) -> str:
    return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0] + "…"


class AppService:
    def __init__(self, config: Config, root: Path, embedder=None):
        self.config, self.root = config, Path(root)
        self.embedder = embedder  # None: load the configured neural model on first use
        self._lock = threading.Lock()
        self._ready = False

    # ------------------------------------------------------------------ loading

    def results(self) -> dict:
        path = self.root / self.config.results_dir / "summary.json"
        return json.loads(path.read_text()) if path.exists() else {}

    def _load(self) -> None:
        with self._lock:
            if self._ready:
                return
            data_dir = self.root / self.config.data_dir
            cache = embedding_dir(Config(data_dir=str(data_dir)))
            if not (cache / "scifact_docs.npy").exists():
                raise AppError("Embeddings are missing. Run `make embed` first.")
            self.data = load_scifact(data_dir / "raw")
            self.docs = np.load(cache / "scifact_docs.npy")
            self.query_vectors = np.load(cache / "scifact_queries.npy")
            self.texts = [self.data.corpus.document(i) for i in range(len(self.data.corpus))]
            self.relevance = relevance_by_index(
                self.data.qrels, self.data.query_ids, self.data.corpus.ids
            )
            self.bm25 = BM25Index()
            self.bm25.add(self.texts)
            self.flat = FlatIndex()
            self.flat.add(self.docs)
            self.hnsw = self._hnsw(data_dir)
            if self.embedder is None:
                self.embedder = SentenceTransformerEmbedder(
                    self.config.embedder, self.config.max_tokens
                )
            self.coords = self._project()
            self._rag = None
            self._ready = True

    def _hnsw(self, data_dir: Path) -> HNSWIndex:
        path = data_dir / "index" / "scifact_hnsw.npz"
        if path.exists():
            index = HNSWIndex.load(path)
            if len(index) == len(self.docs):
                return index
        index = HNSWIndex(16, self.config.hnsw_ef_construction, seed=self.config.seed)
        index.add(self.docs)
        path.parent.mkdir(parents=True, exist_ok=True)
        index.save(path)
        return index

    def _project(self) -> np.ndarray:
        """Two principal components of the document embeddings, scaled to [0, 1]."""
        centred = self.docs - self.docs.mean(axis=0)
        _, _, components = np.linalg.svd(
            centred[:: max(1, len(centred) // 2000)], full_matrices=False
        )
        xy = centred @ components[:2].T
        low, high = xy.min(axis=0), xy.max(axis=0)
        return ((xy - low) / (high - low)).astype(np.float32)

    def rag(self) -> RAGPipeline:
        self._load()
        with self._lock:
            if self._rag is None:
                cache = embedding_dir(Config(data_dir=str(self.root / self.config.data_dir)))
                path = cache / "scifact_chunks.npy"
                if not path.exists():
                    raise AppError("Chunk embeddings are missing. Run `make embed` first.")
                pipeline = RAGPipeline(
                    self.embedder, 120, 20, 16, self.config.hnsw_ef_construction, self.config.seed
                )
                saved = self.root / self.config.data_dir / "index" / "scifact_chunks_hnsw.npz"
                texts, titles = self.data.corpus.texts, self.data.corpus.titles
                try:
                    pipeline.add_documents(texts, titles, graph=HNSWIndex.load(saved))
                except (OSError, ValueError):  # missing or stale: build once and keep it
                    pipeline = RAGPipeline(
                        self.embedder,
                        120,
                        20,
                        16,
                        self.config.hnsw_ef_construction,
                        self.config.seed,
                    )
                    pipeline.add_documents(texts, titles, np.load(path))
                    saved.parent.mkdir(parents=True, exist_ok=True)
                    pipeline.hnsw.save(saved)
                self._rag = pipeline
        return self._rag

    # ---------------------------------------------------------------- endpoints

    def status(self) -> dict:
        self._load()
        return {
            "documents": len(self.texts),
            "queries": len(self.data.queries),
            "dimension": int(self.docs.shape[1]),
            "layers": self.hnsw.layer_sizes(),
            "degree": self.hnsw.degree_stats(),
            "memory_mb": self.hnsw.memory_bytes() / 1e6,
        }

    def examples(self, limit: int = 40) -> list[dict]:
        self._load()
        picked = [i for i, rel in enumerate(self.relevance) if rel][:limit]
        return [
            {"id": int(i), "text": self.data.queries[i], "relevant": len(self.relevance[i])}
            for i in picked
        ]

    def _document(self, index: int, score: float, relevant: dict | None) -> dict:
        title = self.data.corpus.titles[index]
        body = self.data.corpus.texts[index]
        return {
            "id": int(index),
            "title": title,
            "snippet": snippet(body),
            "score": float(score),
            "relevant": None if relevant is None else index in relevant,
        }

    def _embed(self, text: str, example: int | None) -> np.ndarray:
        if example is not None and self.data.queries[example] == text:
            return self.query_vectors[example : example + 1]  # identical text: reuse the cache
        return self.embedder.encode([text])

    def search(self, text: str, k: int = 10, example: int | None = None) -> dict:
        text = (text or "").strip()
        if not text:
            raise AppError("Write a question or some keywords first.")
        self._load()
        k = int(np.clip(k, 1, 30))
        depth = max(self.config.depth, k)
        relevant = (
            self.relevance[example]
            if example is not None and self.data.queries[example] == text
            else None
        )
        runs: dict[str, dict] = {}

        def timed(name, body):
            start = time.perf_counter()
            ids, scores, work = body()
            runs[name] = {
                "milliseconds": (time.perf_counter() - start) * 1000,
                "distance_computations": work,
                "results": [
                    self._document(i, s, relevant) for i, s in zip(ids[:k], scores[:k]) if i >= 0
                ],
            }
            return ids, scores

        start = time.perf_counter()
        vector = self._embed(text, example)
        embed_ms = (time.perf_counter() - start) * 1000
        corpus = len(self.texts)
        found: dict[str, np.ndarray] = {}

        def lexical():
            ids, scores = self.bm25.search([text], depth)
            found["bm25"] = ids
            return ids[0], scores[0], corpus

        def exact():
            result = self.flat.search(vector, depth)
            found["dense"] = result.ids
            return result.ids[0], result.similarity[0], corpus

        def graph():
            result = self.hnsw.search(vector, depth, ef_search=max(depth, 50))
            return result.ids[0], result.similarity[0], float(result.distance_computations[0])

        def fusion():
            ids, scores = reciprocal_rank_fusion([found["bm25"], found["dense"]], depth)
            return ids[0], scores[0], 2 * corpus

        def feedback():
            moved = rocchio_expand(
                vector,
                self.docs,
                found["dense"],
                self.config.prf_feedback,
                1.0,
                self.config.prf_beta,
            )
            result = self.flat.search(moved, depth)
            return result.ids[0], result.similarity[0], 2 * corpus

        for name, body in (
            ("bm25", lexical),
            ("dense", exact),
            ("hnsw", graph),
            ("hybrid", fusion),
            ("prf", feedback),
        ):
            timed(name, body)
        return {
            "query": text,
            "example": example if relevant is not None else None,
            "relevant_total": None if relevant is None else len(relevant),
            "k": k,
            "embed_ms": embed_ms,
            "runs": runs,
        }

    def graph(self, text: str, ef: int = 20, example: int | None = None) -> dict:
        """The HNSW search for one query, step by step, with 2-D positions for drawing."""
        text = (text or "").strip()
        if not text:
            raise AppError("Write a question or some keywords first.")
        self._load()
        ef = int(np.clip(ef, 5, 200))
        vector = self._embed(text, example)
        found = self.hnsw.search(vector, 10, ef_search=ef, trace=True)
        steps = found.traces[0]
        exact = self.flat.search(vector, 10).ids[0]
        shown = {int(n) for _, n in steps}
        edges = []
        for layer, node in steps:
            for neighbour in self.hnsw.graph[layer].get(node, [])[:6]:
                edges.append([int(layer), int(node), int(neighbour)])
                shown.add(int(neighbour))
        shown.update(int(i) for i in found.ids[0])
        shown.update(int(i) for i in exact)
        nodes = sorted(shown)
        return {
            "query": text,
            "ef": ef,
            "entry": int(self.hnsw.entry),
            "max_level": int(self.hnsw.max_level),
            "steps": [[int(a), int(b)] for a, b in steps],
            "edges": edges,
            "result": [int(i) for i in found.ids[0]],
            "exact": [int(i) for i in exact],
            "recall": float(len(set(found.ids[0]) & set(exact)) / len(exact)),
            "distance_computations": int(found.distance_computations[0]),
            "points": {str(n): [float(self.coords[n][0]), float(self.coords[n][1])] for n in nodes},
            "titles": {str(n): self.data.corpus.titles[n] for n in nodes},
        }

    def background(self) -> dict:
        """Positions of a sample of documents, drawn faintly behind the search path."""
        self._load()
        step = max(1, len(self.coords) // 1800)
        picked = np.arange(0, len(self.coords), step)
        level = np.asarray(self.hnsw.levels)[picked]
        return {
            "points": np.round(self.coords[picked], 4).tolist(),
            "levels": level.tolist(),
            "n_layers": len(self.hnsw.graph),
        }

    def ask(self, question: str, k: int = 5) -> dict:
        question = (question or "").strip()
        if not question:
            raise AppError("Write a question first.")
        pipeline = self.rag()
        answer = pipeline.ask(question, int(np.clip(k, 1, 8)))
        return {
            "question": answer.question,
            "extract": answer.extract,
            "milliseconds": answer.milliseconds,
            "distance_computations": answer.distance_computations,
            "chunks": len(pipeline.chunks),
            "passages": [
                {
                    "document": p.document,
                    "title": p.title,
                    "text": p.text,
                    "sentence": p.best_sentence,
                    "score": p.score,
                }
                for p in answer.passages
            ],
        }

    def document(self, index: int) -> dict:
        self._load()
        if not 0 <= index < len(self.texts):
            raise AppError("No such document.")
        return {
            "id": index,
            "title": self.data.corpus.titles[index],
            "text": self.data.corpus.texts[index],
        }
