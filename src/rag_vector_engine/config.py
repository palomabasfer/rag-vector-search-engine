"""Settings of the benchmark. Strict: unknown keys in the YAML file are errors, not ignored."""

from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass(frozen=True)
class Config:
    data_dir: str = "data"
    results_dir: str = "results"
    seed: int = 0

    # Embeddings
    embedder: str = "sentence-transformers/all-MiniLM-L6-v2"
    max_tokens: int = 256
    lsa_dimension: int = 256

    # Retrieval on SciFact
    top_k: int = 10
    depth: int = 100  # how many results each retriever hands to fusion
    rrf_k: int = 60
    prf_feedback: int = 3
    prf_beta: float = 0.5
    n_bootstrap: int = 2000

    # Approximate nearest neighbours
    ann_k: int = 10
    ann_queries: int = 500
    hnsw_m: tuple = (8, 16, 32)
    hnsw_ef_construction: int = 100
    hnsw_ef_search: tuple = (10, 20, 40, 80, 160, 320)
    ivf_probes: tuple = (1, 2, 4, 8, 16, 32)

    # Scaling on synthetic vectors (hnsw is built once, evaluated at each prefix)
    scaling_sizes: tuple = (5000, 10000, 25000, 50000, 100000)
    scaling_dimension: int = 384
    scaling_ef_search: tuple = (50, 200)
    scaling_queries: int = 200

    synthetic: dict = field(default_factory=dict)

    def fingerprint(self) -> str:
        payload = dataclasses.asdict(self)
        for key in ("data_dir", "results_dir"):
            payload.pop(key)
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:12]


def load_config(path: str | Path) -> Config:
    values = yaml.safe_load(Path(path).read_text()) or {}
    known = {f.name: f for f in dataclasses.fields(Config)}
    unknown = set(values) - set(known)
    if unknown:
        raise ValueError(f"Unknown config keys: {sorted(unknown)}")
    for key, value in values.items():
        if isinstance(known[key].default, tuple):
            values[key] = tuple(value)
    return Config(**values)
