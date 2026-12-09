# Methodology

This page states exactly what is measured, so that every number in the README can be reproduced and challenged.

## Indexes (all written from scratch, NumPy only)

* **Flat**: exact cosine search by a batched matrix product. It is the ground truth for recall.
* **IVF**: spherical k-means (10 iterations) with `4·sqrt(N)` lists. A query scans the `n_probe` nearest lists.
* **HNSW** (Malkov & Yashunin, 2018): level `floor(-ln U / ln M)`; greedy descent with `ef = 1` through the upper layers; best-first search with beam `ef` in layer 0; neighbours chosen with the diversity heuristic of Algorithm 4 (no "keep pruned" fill); `M` links per node (`2M` in layer 0), pruned with the same heuristic. `check_invariants()` verifies the entry point, degree bounds, absence of self loops and duplicate edges, and that links never leave their layer; the tests call it after building.

## Cost metric

Wall-clock time depends on the language. The pure-Python HNSW loop pays interpreter overhead per hop, while the flat scan is one BLAS call. Therefore every experiment reports **distance computations per query** as the implementation-independent cost, and reports latency (p50, p95, single-query) separately and honestly.

## Retrieval quality (SciFact test, 300 claims)

Retrievers: BM25 (Lucene idf, k1 1.2, b 0.75); LSA (TF-IDF + truncated SVD, 256 d); MiniLM exact; MiniLM through HNSW (several `ef`); hybrid = reciprocal rank fusion (`k = 60`) of BM25 and MiniLM; Rocchio pseudo-relevance feedback on the dense query (3 feedback documents, `β = 0.5`).

Metrics: nDCG@10 (linear gain), MRR@10, Recall@10 and Recall@100, over all queries that have at least one relevant document. Intervals are 95% percentile bootstrap intervals over **queries** (2,000 draws). Comparisons between retrievers use a **paired** bootstrap on per-query nDCG, and the p-values are adjusted with Benjamini–Hochberg across the comparisons listed in `benchmark.py`.

## Approximate search

Recall@10 is measured against the exact top 10 from the flat index, on 500 held-out query vectors (SciFact claims; the last 500 posts of 20 Newsgroups). Sweeps: `ef_search` in {10 … 320} for `M` in {8, 16, 32}; `n_probe` in {1 … 32} for IVF.

## Scaling

One HNSW graph is grown on synthetic clustered vectors (384 d, 200 Gaussian clusters). Because inserting `n` vectors yields exactly the graph built on the first `n`, one build gives the whole curve. These vectors are synthetic and labelled as such; they show how work grows with `N`, not how real text behaves.

## Reproducibility

Settings live in `configs/benchmark.yaml`; unknown keys are rejected. Results are JSON files stamped with a fingerprint of the settings, so a finished experiment is skipped on rerun and recomputed when the settings change. The README results block is rewritten by `make report` between `RESULTS:START/END` markers; no number is typed by hand.

## What this does not establish

* Only one embedding model and one text corpus are used for quality; conclusions about other models or domains are untested.
* Latency was measured on a single laptop CPU (Intel, 8 GB) with other work possible in the background; compare orders of magnitude, not decimals.
* HNSW was not cross-checked against `hnswlib` (not installed here), so absolute recall at a given `ef` may differ slightly from a C++ implementation.
* "RAG" here is retrieval plus extraction. No language model is involved and no answer quality metric is reported.
