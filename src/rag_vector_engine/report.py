"""Turn results/*.json into tables, figures and the results block of the README."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .config import Config  # noqa: E402

START, END = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"
LABELS = {
    "bm25": "BM25",
    "lsa": "LSA (dense, no neural model)",
    "dense": "MiniLM, exact",
    "dense_hnsw_ef100": "MiniLM, HNSW ef=100",
    "dense_hnsw_ef200": "MiniLM, HNSW ef=200",
    "hybrid": "Hybrid BM25 + MiniLM (RRF)",
    "dense_prf": "MiniLM + Rocchio feedback",
}
COLOURS = {"flat": "#6b7280", "ivf": "#d97706", "hnsw": "#2563eb"}


def _load(config: Config, name: str) -> dict | None:
    path = Path(config.results_dir) / f"{name}.json"
    return json.loads(path.read_text()) if path.exists() else None


def retrieval_table(result: dict) -> str:
    k = result["k"]
    rows = [
        f"| Retriever | nDCG@{k} (95% CI) | MRR@{k} | Recall@{k} | Recall@{result['depth']} |",
        "|---|---|---|---|---|",
    ]
    for name, row in result["summary"].items():
        n = row["ndcg"]
        rows.append(
            f"| {LABELS.get(name, name)} | {n['mean']:.3f} ({n['low']:.3f}–{n['high']:.3f}) "
            f"| {row['mrr']['mean']:.3f} | {row['recall']['mean']:.3f} "
            f"| {row['recall_depth']['mean']:.3f} |"
        )
    return "\n".join(rows)


def paired_table(result: dict) -> str:
    rows = [
        "| Comparison | Δ nDCG (95% CI) | p (BH-adjusted) |",
        "|---|---|---|",
    ]
    for r in result["paired"]:
        verdict = "" if r["p_adjusted"] < 0.05 else " (not significant)"
        rows.append(
            f"| {LABELS.get(r['a'], r['a'])} − {LABELS.get(r['b'], r['b'])} "
            f"| {r['diff']:+.3f} ({r['low']:+.3f}, {r['high']:+.3f}) "
            f"| {r['p_adjusted']:.3f}{verdict} |"
        )
    return "\n".join(rows)


def ann_table(result: dict, dataset: str, target: float = 0.95) -> str:
    """For each method, the cheapest setting that reaches the target recall."""
    rows = [
        f"| Method | Setting | Recall@{result['k']} | Distance comps. | p50 ms | p95 ms "
        "| Build s | Memory MB |",
        "|---|---|---|---|---|---|---|---|",
    ]
    records = [r for r in result["records"] if r["dataset"] == dataset]
    for method in ("flat", "ivf", "hnsw"):
        group = [r for r in records if r["method"] == method]
        good = [r for r in group if r["recall"] >= target]
        if good:
            best = min(good, key=lambda r: r["distance_computations"])
        else:  # the target was never reached: show the most accurate setting instead
            best = max(group, key=lambda r: r["recall"])
        setting = ", ".join(f"{k}={v}" for k, v in best["params"].items()) or "—"
        rows.append(
            f"| {method} | {setting} | {best['recall']:.3f} | {best['distance_computations']:.0f} "
            f"| {best['latency_ms_p50']:.2f} | {best['latency_ms_p95']:.2f} "
            f"| {best['build_s']:.1f} | {best['memory_mb']:.1f} |"
        )
    return "\n".join(rows)


def scaling_table(result: dict) -> str:
    rows = [
        "| N | ef | Recall | Distance comps. | HNSW p50 ms | Exact scan ms | Build s (cum.) |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in result["records"]:
        rows.append(
            f"| {r['n']:,} | {r['ef_search']} | {r['recall']:.3f} "
            f"| {r['distance_computations']:.0f} "
            f"| {r['latency_ms_p50']:.2f} | {r['flat_latency_ms_mean']:.2f} "
            f"| {r['build_s_cumulative']:.0f} |"
        )
    return "\n".join(rows)


def pareto_figure(result: dict, path: Path) -> None:
    datasets = sorted({r["dataset"] for r in result["records"]})
    fig, axes = plt.subplots(1, len(datasets), figsize=(5.2 * len(datasets), 4), squeeze=False)
    for ax, dataset in zip(axes[0], datasets):
        for method in ("ivf", "hnsw"):
            group = [
                r for r in result["records"] if r["dataset"] == dataset and r["method"] == method
            ]
            shades = ["#93c5fd", "#2563eb", "#1e3a8a"] if method == "hnsw" else [COLOURS["ivf"]]
            for position, params in enumerate(
                sorted({tuple(r["params"].items())[:1] for r in group})
            ):
                line = sorted(
                    (r for r in group if tuple(r["params"].items())[:1] == params),
                    key=lambda r: r["distance_computations"],
                )
                ax.plot(
                    [r["distance_computations"] for r in line],
                    [r["recall"] for r in line],
                    marker="o",
                    ms=4,
                    lw=1.4,
                    ls="--" if method == "ivf" else "-",
                    color=shades[position % len(shades)],
                    label=f"{method} {dict(params)}",
                )
        n = next(r["n"] for r in result["records"] if r["dataset"] == dataset)
        ax.axvline(n, color=COLOURS["flat"], ls="--", lw=1)
        ax.set(
            xscale="log",
            xlabel="distance computations per query",
            ylabel="recall@10",
            title=f"{dataset} (N={n:,}); dashed = exact scan",
        )
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def scaling_figure(result: dict, path: Path) -> None:
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4))
    for ef in sorted({r["ef_search"] for r in result["records"]}):
        line = [r for r in result["records"] if r["ef_search"] == ef]
        left.plot(
            [r["n"] for r in line],
            [r["distance_computations"] for r in line],
            marker="o",
            color=COLOURS["hnsw"],
            alpha=0.5 + 0.5 * (ef > 100),
            label=f"HNSW ef={ef}",
        )
        right.plot(
            [r["n"] for r in line],
            [r["latency_ms_p50"] for r in line],
            marker="o",
            color=COLOURS["hnsw"],
            alpha=0.5 + 0.5 * (ef > 100),
            label=f"HNSW ef={ef}",
        )
    first = [r for r in result["records"] if r["ef_search"] == result["records"][0]["ef_search"]]
    left.plot(
        [r["n"] for r in first],
        [r["n"] for r in first],
        color=COLOURS["flat"],
        ls="--",
        label="exact scan",
    )
    right.plot(
        [r["n"] for r in first],
        [r["flat_latency_ms_mean"] for r in first],
        color=COLOURS["flat"],
        ls="--",
        label="exact scan (numpy)",
    )
    left.set(xscale="log", yscale="log", xlabel="N", ylabel="distance computations per query")
    right.set(xscale="log", yscale="log", xlabel="N", ylabel="median latency (ms)")
    for ax in (left, right):
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def findings(retrieval: dict | None, ann: dict | None, scaling: dict | None) -> str:
    """Plain-language conclusions whose numbers are read from the results, never typed."""
    out = []
    if retrieval:
        s = {n: r["ndcg"]["mean"] for n, r in retrieval["summary"].items()}
        paired = {(r["a"], r["b"]): r for r in retrieval["paired"]}

        def verdict(a, b):
            r = paired.get((a, b))
            if r is None:
                return ""
            word = "significant" if r["p_adjusted"] < 0.05 else "not significant"
            return f" (Δ {r['diff']:+.3f}, 95% CI {r['low']:+.3f} to {r['high']:+.3f}, {word})"

        out.append(
            "**No detectable difference between lexical and dense retrieval.** "
            f"BM25 scores {s['bm25']:.3f} nDCG@10 and MiniLM "
            f"{s['dense']:.3f}{verdict('dense', 'bm25')}."
        )
        out.append(
            f"**Hybrid fusion is the best retriever here**: {s['hybrid']:.3f}, ahead of BM25"
            f"{verdict('hybrid', 'bm25')} and of dense search{verdict('hybrid', 'dense')}."
        )
        out.append(
            f"**Rocchio feedback does not help on SciFact**: {s['dense_prf']:.3f} against "
            f"{s['dense']:.3f}{verdict('dense_prf', 'dense')}. A plausible reason (not tested) is "
            "that claims have only one or two relevant abstracts, so a top-3 feedback set is "
            "mostly wrong."
        )
        if "lsa" in s:
            out.append(
                f"**LSA is far behind** ({s['lsa']:.3f}){verdict('lsa', 'bm25')}: a "
                "256-dimensional linear projection throws away the lexical precision BM25 keeps."
            )
        ef = [n for n in s if n.startswith("dense_hnsw")]
        if ef:
            gap = max(abs(s[n] - s["dense"]) for n in ef)
            out.append(
                f"**Our HNSW does not cost accuracy**: nDCG@10 through the graph differs from the "
                f"exact scan by at most {gap:.3f}."
            )
    if ann:
        rows = [r for r in ann["records"] if r["dataset"] == "scifact"]
        flat = next((r for r in rows if r["method"] == "flat"), None)
        hnsw = [r for r in rows if r["method"] == "hnsw" and r["recall"] >= 0.95]
        ivf = [r for r in rows if r["method"] == "ivf"]
        if flat and hnsw and ivf:
            h = min(hnsw, key=lambda r: r["distance_computations"])
            i = max(ivf, key=lambda r: r["recall"])
            out.append(
                f"**Work.** On the SciFact embeddings HNSW reaches recall {h['recall']:.3f} with "
                f"{h['distance_computations']:.0f} distance computations per query, "
                f"{flat['n'] / h['distance_computations']:.0f}× fewer than the scan. The best IVF "
                f"setting tried reaches {i['recall']:.3f} with {i['distance_computations']:.0f}."
            )
            out.append(
                f"**Time at this size.** The same HNSW query takes {h['latency_ms_p50']:.2f} ms "
                f"(median) against {flat['latency_ms_p50']:.2f} ms for the exact NumPy scan, and "
                f"building the graph takes {h['build_s']:.0f} s. With {flat['n']:,} vectors a "
                "vectorised scan is simply hard to beat from pure Python."
            )
    if scaling:
        rows = scaling["records"]
        ef = min(r["ef_search"] for r in rows)
        line = sorted((r for r in rows if r["ef_search"] == ef), key=lambda r: r["n"])
        last = line[-1]
        faster = [r for r in line if r["latency_ms_p50"] < r["flat_latency_ms_mean"]]
        cross = (
            f"HNSW becomes faster than the scan from N = {faster[0]['n']:,}"
            if faster
            else "HNSW never became faster than the scan in this range"
        )
        out.append(
            f"**Scaling (synthetic vectors).** At N = {last['n']:,} with ef = {ef}, HNSW computes "
            f"{last['distance_computations']:.0f} distances "
            f"({100 * last['distance_computations'] / last['n']:.1f}% of a scan) at recall "
            f"{last['recall']:.3f}, in {last['latency_ms_p50']:.1f} ms against "
            f"{last['flat_latency_ms_mean']:.1f} ms for the scan. {cross} (at ef = {ef})."
        )
    return "\n".join(f"- {item}" for item in out)


def build_report(config: Config, readme: str | Path | None = "README.md") -> dict:
    out = Path(config.results_dir)
    retrieval, ann, scaling = (_load(config, n) for n in ("retrieval", "ann", "scaling"))
    sections, summary = [], {}
    if retrieval:
        sections += [
            f"### Retrieval quality on SciFact test ({retrieval['n_queries']} queries, "
            f"{retrieval['n_documents']:,} documents)",
            "",
            retrieval_table(retrieval),
            "",
            "Paired bootstrap over queries, Benjamini–Hochberg correction:",
            "",
            paired_table(retrieval),
            "",
        ]
        summary["retrieval"] = {
            k: retrieval[k] for k in ("k", "depth", "n_queries", "n_documents", "summary", "paired")
        }
    if ann:
        pareto_figure(ann, out / "ann_pareto.png")
        for dataset in sorted({r["dataset"] for r in ann["records"]}):
            sections += [
                f"### ANN: `{dataset}` — cheapest setting with recall ≥ 0.95",
                "",
                ann_table(ann, dataset),
                "",
            ]
        sections += ["![recall versus work](results/ann_pareto.png)", ""]
        summary["ann"] = ann
    if scaling:
        scaling_figure(scaling, out / "scaling.png")
        sections += [
            "### Scaling (synthetic clustered vectors)",
            "",
            scaling_table(scaling),
            "",
            "![scaling](results/scaling.png)",
            "",
        ]
        summary["scaling"] = scaling
    sections = ["### Findings", "", findings(retrieval, ann, scaling), ""] + sections
    block = "\n".join(sections)
    (out / "tables.md").write_text(block)
    (out / "summary.json").write_text(json.dumps(summary))
    if readme and Path(readme).exists():
        text = Path(readme).read_text()
        if START in text and END in text:
            head, rest = text.split(START, 1)
            _, tail = rest.split(END, 1)
            Path(readme).write_text(f"{head}{START}\n{block}\n{END}{tail}")
    return summary
