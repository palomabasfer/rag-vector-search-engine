### Findings

- **No detectable difference between lexical and dense retrieval.** BM25 scores 0.650 nDCG@10 and MiniLM 0.648 (Δ -0.002, 95% CI -0.042 to +0.039, not significant).
- **Hybrid fusion is the best retriever here**: 0.684, ahead of BM25 (Δ +0.033, 95% CI +0.009 to +0.058, significant) and of dense search (Δ +0.035, 95% CI +0.010 to +0.061, significant).
- **Rocchio feedback does not help on SciFact**: 0.633 against 0.648 (Δ -0.015, 95% CI -0.028 to -0.002, significant). A plausible reason (not tested) is that claims have only one or two relevant abstracts, so a top-3 feedback set is mostly wrong.
- **LSA is far behind** (0.485) (Δ -0.165, 95% CI -0.210 to -0.121, significant): a 256-dimensional linear projection throws away the lexical precision BM25 keeps.
- **Our HNSW does not cost accuracy**: nDCG@10 through the graph differs from the exact scan by at most 0.000.
- **Work.** On the SciFact embeddings HNSW reaches recall 0.952 with 336 distance computations per query, 15× fewer than the scan. The best IVF setting tried reaches 0.946 with 940.
- **Time at this size.** The same HNSW query takes 1.12 ms (median) against 0.34 ms for the exact NumPy scan, and building the graph takes 32 s. With 5,183 vectors a vectorised scan is simply hard to beat from pure Python.
- **Scaling (synthetic vectors).** At N = 100,000 with ef = 50, HNSW computes 529 distances (0.5% of a scan) at recall 0.988, in 2.0 ms against 7.8 ms for the scan. HNSW becomes faster than the scan from N = 25,000 (at ef = 50).

### Retrieval quality on SciFact test (300 queries, 5,183 documents)

| Retriever | nDCG@10 (95% CI) | MRR@10 | Recall@10 | Recall@100 |
|---|---|---|---|---|
| BM25 | 0.650 (0.602–0.697) | 0.618 | 0.763 | 0.879 |
| LSA (dense, no neural model) | 0.485 (0.440–0.532) | 0.445 | 0.644 | 0.880 |
| MiniLM, exact | 0.648 (0.602–0.695) | 0.607 | 0.788 | 0.925 |
| MiniLM, HNSW ef=100 | 0.648 (0.602–0.695) | 0.607 | 0.788 | 0.928 |
| MiniLM, HNSW ef=200 | 0.648 (0.602–0.695) | 0.607 | 0.788 | 0.928 |
| Hybrid BM25 + MiniLM (RRF) | 0.684 (0.640–0.729) | 0.649 | 0.818 | 0.958 |
| MiniLM + Rocchio feedback | 0.633 (0.587–0.681) | 0.589 | 0.783 | 0.935 |

Paired bootstrap over queries, Benjamini–Hochberg correction:

| Comparison | Δ nDCG (95% CI) | p (BH-adjusted) |
|---|---|---|
| MiniLM, exact − BM25 | -0.002 (-0.042, +0.039) | 0.903 (not significant) |
| Hybrid BM25 + MiniLM (RRF) − BM25 | +0.033 (+0.009, +0.058) | 0.015 |
| Hybrid BM25 + MiniLM (RRF) − MiniLM, exact | +0.035 (+0.010, +0.061) | 0.015 |
| MiniLM + Rocchio feedback − MiniLM, exact | -0.015 (-0.028, -0.002) | 0.025 |
| LSA (dense, no neural model) − BM25 | -0.165 (-0.210, -0.121) | 0.003 |

### ANN: `newsgroups` — cheapest setting with recall ≥ 0.95

| Method | Setting | Recall@10 | Distance comps. | p50 ms | p95 ms | Build s | Memory MB |
|---|---|---|---|---|---|---|---|
| flat | — | 1.000 | 16279 | 1.25 | 1.72 | 0.0 | 25.0 |
| ivf | n_lists=510, n_probe=32 | 0.969 | 1632 | 0.61 | 1.34 | 1.5 | 25.9 |
| hnsw | M=32, ef_construction=100, ef_search=20 | 0.964 | 485 | 1.30 | 1.93 | 116.3 | 26.7 |

### ANN: `scifact` — cheapest setting with recall ≥ 0.95

| Method | Setting | Recall@10 | Distance comps. | p50 ms | p95 ms | Build s | Memory MB |
|---|---|---|---|---|---|---|---|
| flat | — | 1.000 | 5183 | 0.34 | 0.61 | 0.0 | 8.0 |
| ivf | n_lists=287, n_probe=32 | 0.946 | 940 | 0.36 | 0.76 | 0.3 | 8.4 |
| hnsw | M=16, ef_construction=100, ef_search=20 | 0.952 | 336 | 1.12 | 1.62 | 31.6 | 8.4 |

![recall versus work](results/ann_pareto.png)

### Scaling (synthetic clustered vectors)

| N | ef | Recall | Distance comps. | HNSW p50 ms | Exact scan ms | Build s (cum.) |
|---|---|---|---|---|---|---|
| 5,000 | 50 | 1.000 | 554 | 2.06 | 0.36 | 33 |
| 5,000 | 200 | 1.000 | 1775 | 7.15 | 0.36 | 33 |
| 10,000 | 50 | 1.000 | 402 | 1.90 | 0.77 | 69 |
| 10,000 | 200 | 1.000 | 1522 | 6.69 | 0.77 | 69 |
| 25,000 | 50 | 1.000 | 340 | 1.69 | 1.82 | 163 |
| 25,000 | 200 | 1.000 | 978 | 5.52 | 1.82 | 163 |
| 50,000 | 50 | 0.998 | 378 | 1.82 | 3.40 | 302 |
| 50,000 | 200 | 1.000 | 536 | 4.07 | 3.40 | 302 |
| 100,000 | 50 | 0.988 | 529 | 2.01 | 7.80 | 599 |
| 100,000 | 200 | 1.000 | 668 | 4.68 | 7.80 | 599 |

![scaling](results/scaling.png)
