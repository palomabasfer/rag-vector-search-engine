"""The three experiments behind the README: retrieval quality, ANN trade-offs and scaling."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import numpy as np

from .config import Config
from .data import TOPICS, gaussian_mixture, topic_corpus
from .evaluation import (
    ann_recall,
    average_precision,
    benjamini_hochberg,
    bootstrap_mean,
    mrr_at_k,
    ndcg_at_k,
    paired_bootstrap,
    recall_at_k,
    relevance_by_index,
)
from .index import FlatIndex, HNSWIndex, IVFIndex
from .retrieval import reciprocal_rank_fusion, rocchio_expand
from .text import BM25Index, LSAEmbedder

logger = logging.getLogger(__name__)


# ----------------------------------------------------------------------------- helpers


def _write(config: Config, name: str, payload: dict) -> None:
    out = Path(config.results_dir)
    out.mkdir(parents=True, exist_ok=True)
    payload = {"fingerprint": config.fingerprint(), **payload}
    (out / f"{name}.json").write_text(json.dumps(payload, indent=1))


def is_done(config: Config, name: str) -> bool:
    path = Path(config.results_dir) / f"{name}.json"
    return path.exists() and json.loads(path.read_text())["fingerprint"] == config.fingerprint()


def time_queries(index, queries: np.ndarray, k: int, **options) -> dict[str, float]:
    """Latency of single-query searches, which is how an online service is used."""
    milliseconds = []
    for query in queries:
        start = time.perf_counter()
        index.search(query[None], k, **options)
        milliseconds.append((time.perf_counter() - start) * 1000)
    return {
        "latency_ms_mean": float(np.mean(milliseconds)),
        "latency_ms_p50": float(np.percentile(milliseconds, 50)),
        "latency_ms_p95": float(np.percentile(milliseconds, 95)),
    }


# ------------------------------------------------------------------- retrieval quality

RETRIEVERS = ("bm25", "lsa", "dense", "dense_hnsw", "hybrid", "dense_prf")


def run_retrieval(
    config: Config,
    doc_texts: list[str],
    query_texts: list[str],
    relevance: list[dict[int, int]],
    doc_vectors: np.ndarray,
    query_vectors: np.ndarray,
    hnsw_ef: tuple = (100, 200),
) -> dict:
    """Rank the corpus for every query with each retriever and score it against the labels."""
    depth, k = config.depth, config.top_k
    rankings: dict[str, np.ndarray] = {}

    bm25 = BM25Index()
    bm25.add(doc_texts)
    rankings["bm25"], _ = bm25.search(query_texts, depth)

    lsa = LSAEmbedder(min(config.lsa_dimension, len(doc_texts) - 1), config.seed).fit(doc_texts)
    lsa_index = FlatIndex()
    lsa_index.add(lsa.encode(doc_texts))
    rankings["lsa"] = lsa_index.search(lsa.encode(query_texts), depth).ids

    flat = FlatIndex()
    flat.add(doc_vectors)
    rankings["dense"] = flat.search(query_vectors, depth).ids

    hnsw = HNSWIndex(16, config.hnsw_ef_construction, seed=config.seed)
    hnsw.add(doc_vectors)
    for ef in hnsw_ef:
        # the beam cannot be narrower than the number of results asked for (`depth`)
        found = hnsw.search(query_vectors, depth, ef_search=max(ef, depth))
        rankings[f"dense_hnsw_ef{ef}"] = found.ids

    rankings["hybrid"], _ = reciprocal_rank_fusion(
        [rankings["bm25"], rankings["dense"]], depth, config.rrf_k
    )
    expanded = rocchio_expand(
        query_vectors, flat.vectors, rankings["dense"], config.prf_feedback, 1.0, config.prf_beta
    )
    rankings["dense_prf"] = flat.search(expanded, depth).ids

    per_query = {
        name: {
            "ndcg": ndcg_at_k(ranked, relevance, k),
            "mrr": mrr_at_k(ranked, relevance, k),
            "recall": recall_at_k(ranked, relevance, k),
            "recall_depth": recall_at_k(ranked, relevance, depth),
            "map": average_precision(ranked, relevance, k),
        }
        for name, ranked in rankings.items()
    }
    summary = {}
    for name, metrics in per_query.items():
        row = {}
        for metric, values in metrics.items():
            mean, low, high = bootstrap_mean(values, config.n_bootstrap, config.seed)
            row[metric] = {"mean": mean, "low": low, "high": high}
        summary[name] = row

    comparisons = [
        ("dense", "bm25"),
        ("hybrid", "bm25"),
        ("hybrid", "dense"),
        ("dense_prf", "dense"),
        ("lsa", "bm25"),
    ]
    comparisons = [(a, b) for a, b in comparisons if a in per_query and b in per_query]
    paired = []
    for a, b in comparisons:
        diff, low, high, p = paired_bootstrap(
            per_query[a]["ndcg"], per_query[b]["ndcg"], config.n_bootstrap, config.seed
        )
        paired.append(
            {"a": a, "b": b, "metric": "ndcg", "diff": diff, "low": low, "high": high, "p": p}
        )
    for row, adjusted in zip(paired, benjamini_hochberg([r["p"] for r in paired])):
        row["p_adjusted"] = adjusted
    return {
        "k": k,
        "depth": depth,
        "n_queries": len(query_texts),
        "n_documents": len(doc_texts),
        "summary": summary,
        "paired": paired,
        "per_query": {n: {m: v.tolist() for m, v in ms.items()} for n, ms in per_query.items()},
    }


# ---------------------------------------------------------------------------- ANN


def _record(dataset: str, n: int, dim: int, method: str, params: dict, **values) -> dict:
    return {"dataset": dataset, "n": n, "dim": dim, "method": method, "params": params, **values}


def run_ann(config: Config, datasets: dict[str, tuple[np.ndarray, np.ndarray]]) -> dict:
    """Recall, work and latency of IVF and HNSW against exact search, on several corpora."""
    k = config.ann_k
    records, graphs = [], {}
    for name, (vectors, queries) in datasets.items():
        n, dim = vectors.shape
        queries = queries[: config.ann_queries]
        flat = FlatIndex()
        flat.add(vectors)
        truth = flat.search(queries, k).ids
        records.append(
            _record(
                name,
                n,
                dim,
                "flat",
                {},
                recall=1.0,
                distance_computations=n,
                memory_mb=flat.memory_bytes() / 1e6,
                build_s=0.0,
                **time_queries(flat, queries, k),
            )
        )
        logger.info("%s: %d vectors, %d queries", name, n, len(queries))

        ivf = IVFIndex(n_lists=max(2, int(4 * np.sqrt(n))), seed=config.seed)
        start = time.perf_counter()
        ivf.add(vectors)
        build = time.perf_counter() - start
        for probes in config.ivf_probes:
            result = ivf.search(queries, k, n_probe=probes)
            records.append(
                _record(
                    name,
                    n,
                    dim,
                    "ivf",
                    {"n_lists": len(ivf.lists), "n_probe": probes},
                    recall=float(ann_recall(result.ids, truth).mean()),
                    distance_computations=float(result.distance_computations.mean()),
                    memory_mb=ivf.memory_bytes() / 1e6,
                    build_s=build,
                    **time_queries(ivf, queries, k, n_probe=probes),
                )
            )

        for m in config.hnsw_m:
            hnsw = HNSWIndex(m, config.hnsw_ef_construction, seed=config.seed)
            start = time.perf_counter()
            hnsw.add(vectors)
            build = time.perf_counter() - start
            logger.info("%s hnsw M=%d built in %.0fs", name, m, build)
            if m == 16:
                graphs[name] = {"layers": hnsw.layer_sizes(), "degree": hnsw.degree_stats()}
            for ef in config.hnsw_ef_search:
                result = hnsw.search(queries, k, ef_search=ef)
                records.append(
                    _record(
                        name,
                        n,
                        dim,
                        "hnsw",
                        {"M": m, "ef_construction": config.hnsw_ef_construction, "ef_search": ef},
                        recall=float(ann_recall(result.ids, truth).mean()),
                        distance_computations=float(result.distance_computations.mean()),
                        memory_mb=hnsw.memory_bytes() / 1e6,
                        build_s=build,
                        **time_queries(hnsw, queries, k, ef_search=ef),
                    )
                )
    return {"k": k, "records": records, "graphs": graphs}


# ------------------------------------------------------------------------- scaling


def run_scaling(config: Config) -> dict:
    """One HNSW graph grown to the largest size; at each size compare it with exact search.

    The graph after n insertions is exactly the graph built on the first n vectors, so a single
    build gives every point of the curve.
    """
    sizes = sorted(config.scaling_sizes)
    k, dim = config.ann_k, config.scaling_dimension
    vectors = gaussian_mixture(sizes[-1] + config.scaling_queries, dim, seed=config.seed)
    queries = vectors[sizes[-1] :]
    vectors = vectors[: sizes[-1]]
    hnsw = HNSWIndex(16, config.hnsw_ef_construction, seed=config.seed)
    records, built, elapsed = [], 0, 0.0
    for n in sizes:
        start = time.perf_counter()
        hnsw.add(vectors[built:n])
        elapsed += time.perf_counter() - start
        built = n
        flat = FlatIndex()
        flat.add(vectors[:n])
        truth = flat.search(queries, k).ids
        flat_time = time_queries(flat, queries, k)
        logger.info("scaling n=%d built in %.0fs", n, elapsed)
        for ef in config.scaling_ef_search:
            result = hnsw.search(queries, k, ef_search=ef)
            records.append(
                {
                    "n": n,
                    "ef_search": ef,
                    "recall": float(ann_recall(result.ids, truth).mean()),
                    "distance_computations": float(result.distance_computations.mean()),
                    "flat_latency_ms_mean": flat_time["latency_ms_mean"],
                    "build_s_cumulative": elapsed,
                    "memory_mb": hnsw.memory_bytes() / 1e6,
                    **time_queries(hnsw, queries, k, ef_search=ef),
                }
            )
    return {"dimension": dim, "k": k, "records": records}


# ------------------------------------------------------------------------ drivers

EXPERIMENTS = ("retrieval", "ann", "scaling")


def run_all(config: Config, embedded=None, only: str | None = None, force: bool = False) -> None:
    """Run the pending experiments and write results/<name>.json. Finished ones are skipped.

    `embedded` comes from `embeddings.load_cached`. Without it a small synthetic run is made
    (the smoke test), whose numbers mean nothing.
    """
    for name in EXPERIMENTS:
        if only and name != only:
            continue
        if not force and is_done(config, name):
            logger.info("skip %s (already done)", name)
            continue
        logger.info("=== %s ===", name)
        start = time.perf_counter()
        if name == "retrieval":
            result = _retrieval_for(config, embedded)
        elif name == "ann":
            result = _ann_for(config, embedded)
        else:
            result = run_scaling(config)
        result["minutes"] = round((time.perf_counter() - start) / 60, 1)
        _write(config, name, result)


def _retrieval_for(config: Config, embedded) -> dict:
    if embedded is None:
        texts, topic = topic_corpus()
        qrels = {f"q{t}": {f"d{i}": 1 for i in np.flatnonzero(topic == t)} for t in range(4)}
        relevance = relevance_by_index(qrels, list(qrels), [f"d{i}" for i in range(len(texts))])
        centres = np.eye(4, 16)
        noise = 0.05 * np.random.default_rng(config.seed).standard_normal((len(texts), 16))
        vectors = centres[topic] + noise
        return run_retrieval(config, texts, list(TOPICS), relevance, vectors, centres)
    data = embedded.scifact
    texts = [data.corpus.document(i) for i in range(len(data.corpus))]
    relevance = relevance_by_index(data.qrels, data.query_ids, data.corpus.ids)
    return run_retrieval(
        config, texts, data.queries, relevance, embedded.scifact_docs, embedded.scifact_queries
    )


def _ann_for(config: Config, embedded) -> dict:
    if embedded is None:
        data = gaussian_mixture(1200, 32, clusters=12, spread=0.8, seed=config.seed)
        return run_ann(config, {"synthetic": (data[:1000], data[1000:])})
    held = config.ann_queries
    return run_ann(
        config,
        {
            "scifact": (embedded.scifact_docs, embedded.scifact_queries),
            "newsgroups": (embedded.newsgroups[:-held], embedded.newsgroups[-held:]),
        },
    )
