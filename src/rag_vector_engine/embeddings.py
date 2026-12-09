"""Embed every corpus the benchmark uses, once, and cache the result on disk."""

from __future__ import annotations

import logging
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import Config
from .data import load_newsgroups, load_scifact
from .data.scifact import SciFact
from .text import SentenceTransformerEmbedder, cached_encode

logger = logging.getLogger(__name__)


@dataclass
class Embedded:
    scifact: SciFact
    scifact_docs: np.ndarray  # [5183, d]
    scifact_queries: np.ndarray  # [300, d]
    newsgroups_texts: list[str]
    newsgroups_labels: np.ndarray
    newsgroups: np.ndarray  # [n, d]


def embedding_dir(config: Config) -> Path:
    return Path(config.data_dir) / "embeddings"


def embed_all(config: Config) -> Embedded:
    """Load the datasets and their embeddings, computing missing ones (slow, CPU-bound)."""
    root = Path(config.data_dir) / "raw"
    cache = embedding_dir(config)
    if not (root / "newsgroups.jsonl").exists():
        # scikit-learn must not be imported in the process that runs PyTorch (see load_cached).
        subprocess.run(
            [sys.executable, "-m", "rag_vector_engine.data.newsgroups", str(root)], check=True
        )
    data = load_scifact(root)
    texts = [data.corpus.document(i) for i in range(len(data.corpus))]
    newsgroups_texts, labels = load_newsgroups(root)

    embedder = SentenceTransformerEmbedder(config.embedder, config.max_tokens)
    logger.info("embedding SciFact documents")
    docs = cached_encode(embedder, texts, cache / "scifact_docs.npy")
    queries = cached_encode(embedder, data.queries, cache / "scifact_queries.npy")
    logger.info("embedding 20 Newsgroups (about %d posts)", len(newsgroups_texts))
    groups = cached_encode(embedder, newsgroups_texts, cache / "newsgroups.npy")
    return Embedded(data, docs, queries, newsgroups_texts, np.asarray(labels), groups)


def load_cached(config: Config) -> Embedded:
    """Like `embed_all`, but only reads the cache, so PyTorch is never imported.

    On some macOS installs PyTorch and scikit-learn ship different OpenMP runtimes and the
    process crashes (a segmentation fault) when both are loaded. So scikit-learn is only imported
    where PyTorch is not: the benchmark never loads PyTorch, the embedding step never loads
    scikit-learn.
    """
    root = Path(config.data_dir) / "raw"
    cache = embedding_dir(config)
    missing = [
        n
        for n in ("scifact_docs", "scifact_queries", "newsgroups")
        if not (cache / f"{n}.npy").exists()
    ]
    if missing:
        raise FileNotFoundError(f"Missing embeddings {missing}. Run: python scripts/embed.py")
    data = load_scifact(root)
    texts, labels = load_newsgroups(root)
    return Embedded(
        data,
        np.load(cache / "scifact_docs.npy"),
        np.load(cache / "scifact_queries.npy"),
        texts,
        np.asarray(labels),
        np.load(cache / "newsgroups.npy"),
    )


def scifact_chunks(config: Config, data: SciFact) -> list:
    """The chunks the RAG demo indexes: every abstract cut into overlapping pieces."""
    from .text import chunk_document

    chunks = []
    for index in range(len(data.corpus)):
        chunks += chunk_document(data.corpus.texts[index], index, 120, 20)
    return chunks


def embed_chunks(config: Config) -> np.ndarray:
    """Embed the RAG chunks (about 5 minutes on a laptop CPU), cached next to the others."""
    data = load_scifact(Path(config.data_dir) / "raw")
    embedder = SentenceTransformerEmbedder(config.embedder, config.max_tokens)
    texts = [c.text for c in scifact_chunks(config, data)]
    return cached_encode(embedder, texts, embedding_dir(config) / "scifact_chunks.npy")
