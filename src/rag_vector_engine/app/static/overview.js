/* Overview: headline numbers, retriever leaderboard, recall-vs-work trade-off and scaling. */
"use strict";

const RETRIEVER_STYLE = {
  bm25: ["BM25", "bm25"], lsa: ["LSA", "faint"], dense: ["MiniLM exact", "dense"],
  dense_hnsw_ef100: ["MiniLM + HNSW", "hnsw"], hybrid: ["Hybrid RRF", "hybrid"], dense_prf: ["MiniLM + Rocchio", "prf"],
};

function renderOverview(root) {
  const { retrieval, ann, scaling } = App.results;
  if (!retrieval && !ann) {
    root.append(h("div", { class: "card" }, h("h2", {}, "No results yet"),
      h("p", { class: "muted" }, "Run the benchmark and rebuild the report:"), h("pre", {}, "make data embed benchmark report")));
    return;
  }
  root.append(hero(), kpis(), retrieval ? leaderboard(retrieval) : "", ann ? tradeoff(ann) : "", scaling ? scalingSection(scaling) : "");
}

function hero() {
  const docs = App.results.retrieval ? App.results.retrieval.n_documents.toLocaleString() : "thousands of";
  return h("section", { class: "hero" },
    h("div", {},
      h("div", { class: "eyebrow" }, "Vector search · from scratch"),
      h("h1", {}, "Find meaning, ", h("span", { class: "grad" }, "not just words.")),
      h("p", { class: "lede" }, `A hand-written HNSW graph index, BM25, hybrid fusion and extractive RAG over ${docs} scientific abstracts. Every number on this page is produced by code in the repository, with confidence intervals.`),
      h("div", { class: "hero-actions" },
        h("a", { class: "btn primary", href: "#/search" }, "Open the search lab"),
        h("a", { class: "btn", href: "#/graph" }, "Watch HNSW search"))),
    h("div", { class: "hero-art", html: heroArt() }));
}

function heroArt() {
  const rnd = (i) => { const x = Math.sin(i * 91.7) * 10000; return x - Math.floor(x); };
  const pts = Array.from({ length: 46 }, (_, i) => [24 + rnd(i) * 372, 20 + rnd(i + 99) * 232]);
  let edges = "";
  pts.forEach((p, i) => pts.forEach((q, j) => { if (j > i && Math.hypot(p[0] - q[0], p[1] - q[1]) < 62) edges += `<line x1="${p[0]}" y1="${p[1]}" x2="${q[0]}" y2="${q[1]}"/>`; }));
  // greedy walk from the far corner towards a target point, like a real graph search
  const target = pts[0], path = [];
  let at = pts.reduce((best, p) => (p[0] + p[1] > best[0] + best[1] ? p : best), pts[1]);
  for (let guard = 0; guard < 12; guard++) {
    path.push(at);
    const next = pts.filter((q) => Math.hypot(q[0] - at[0], q[1] - at[1]) < 70 && Math.hypot(q[0] - target[0], q[1] - target[1]) < Math.hypot(at[0] - target[0], at[1] - target[1]))
      .sort((a, b) => Math.hypot(a[0] - target[0], a[1] - target[1]) - Math.hypot(b[0] - target[0], b[1] - target[1]))[0];
    if (!next) break; at = next;
  }
  if (path[path.length - 1] !== target && path.length < 2) path.push(target);
  return `<svg viewBox="0 0 420 272" role="img" aria-label="Decorative nearest neighbour graph"><g class="edges">${edges}</g>
  ${pts.map((p, i) => `<circle cx="${p[0]}" cy="${p[1]}" r="${i % 7 === 0 ? 4.2 : 2.6}" fill="${i % 7 === 0 ? "var(--hnsw)" : "var(--faint)"}" opacity="${i % 7 === 0 ? 1 : .6}"/>`).join("")}
  <polyline class="route" points="${path.map((p) => p.join(",")).join(" ")}"/>
  <circle class="query" cx="${path[path.length - 1][0]}" cy="${path[path.length - 1][1]}" r="7"/></svg>`;
}

function kpis() {
  const { retrieval, ann, scaling } = App.results;
  const cards = [];
  if (retrieval) {
    const best = Object.entries(retrieval.summary).filter(([n]) => RETRIEVER_STYLE[n]).sort((a, b) => b[1].ndcg.mean - a[1].ndcg.mean)[0];
    cards.push(["Best nDCG@10", best[1].ndcg.mean, 3, RETRIEVER_STYLE[best[0]][0], "var(--hybrid)"]);
    const row = retrieval.paired.find((r) => r.a === "hybrid" && r.b === "bm25");
    if (row) cards.push(["Hybrid vs BM25", row.diff, 3, `nDCG@10, adjusted p = ${row.p_adjusted.toFixed(3)}`, "var(--bm25)", "+"]);
  }
  if (ann) {
    const rows = ann.records.filter((r) => r.dataset === "scifact" && r.method === "hnsw" && r.recall >= 0.95);
    if (rows.length) {
      const r = rows.sort((a, b) => a.distance_computations - b.distance_computations)[0];
      cards.push(["Fewer distance computations", r.n / r.distance_computations, 1, `than a full scan, at recall ${(r.recall * 100).toFixed(0)}%`, "var(--hnsw)", "", "×"]);
    }
  }
  if (scaling) {
    const narrow = Math.min(...scaling.records.map((r) => r.ef_search));
    const last = scaling.records.filter((r) => r.ef_search === narrow && r.recall >= 0.95).pop();
    if (last) cards.push([`Work at N = ${compact(last.n)}`, (last.distance_computations / last.n) * 100, 1, `% of a scan (ef = ${narrow}), recall ${(last.recall * 100).toFixed(0)}%`, "var(--dense)", "", "%"]);
  }
  const grid = h("div", { class: "grid cols-4", style: { marginTop: "36px" } });
  for (const [label, value, digits, sub, colour, prefix = "", suffix = ""] of cards) {
    const out = h("div", { class: "value num" }, "–");
    grid.append(h("div", { class: "card kpi", style: { "--kpi": colour } }, h("div", { class: "label" }, label), out, h("div", { class: "sub" }, sub)));
    countUp(out, Math.abs(value), digits, value < 0 ? "−" : prefix, 900);
    if (suffix) setTimeout(() => out.append(h("span", { class: "unit" }, suffix)), 950);
  }
  return grid;
}

function leaderboard(retrieval) {
  const rows = Object.entries(retrieval.summary).filter(([name]) => RETRIEVER_STYLE[name]);
  const lo = Math.max(0, Math.min(...rows.map(([, r]) => r.ndcg.low)) - 0.04), hi = Math.min(1, Math.max(...rows.map(([, r]) => r.ndcg.high)) + 0.03);
  const pos = (v) => ((v - lo) / (hi - lo)) * 100;
  const base = retrieval.summary.bm25.ndcg.mean;
  const ticks = [0, 1, 2, 3, 4].map((i) => lo + ((hi - lo) * i) / 4);
  const head = h("div", { class: "lb-head" }, h("span", {}, "Retriever"),
    h("div", { class: "lb-track" }, ticks.map((t) => h("div", { class: "gl", style: { left: pos(t) + "%" } }, h("span", {}, t.toFixed(2))))),
    h("span", { style: { textAlign: "right" } }, "nDCG@10"), h("span", { class: "lb-delta" }, "vs BM25"));
  const body = rows.map(([name, r]) => {
    const [label, colour] = RETRIEVER_STYLE[name], c = colour === "faint" ? "var(--faint)" : `var(--${colour})`;
    const row = h("div", { class: "lb-row", style: { color: c } },
      h("div", { class: "lb-name" }, h("span", { class: "swatch", style: { background: c } }), h("span", { style: { color: "var(--text)" } }, label)),
      h("div", { class: "lb-track" },
        ticks.map((t) => h("div", { class: "gl", style: { left: pos(t) + "%" } })),
        h("div", { class: "ci", style: { left: pos(r.ndcg.low) + "%", width: pos(r.ndcg.high) - pos(r.ndcg.low) + "%", background: c } }),
        h("div", { class: "dot", style: { left: pos(r.ndcg.mean) + "%", background: c } })),
      h("div", { class: "lb-val num", style: { color: "var(--text)" } }, fmt(r.ndcg.mean)),
      h("div", { class: "lb-delta num" }, name === "bm25" ? "reference" : signed(r.ndcg.mean - base)));
    row.addEventListener("mousemove", (e) => showTip(`<div class="t-title">${esc(label)}</div><div class="t-row"><span>nDCG@10</span><b class="num">${fmt(r.ndcg.mean)}</b></div><div class="t-row"><span>95% CI</span><b class="num">${fmt(r.ndcg.low)} – ${fmt(r.ndcg.high)}</b></div><div class="t-row"><span>MRR@10</span><b class="num">${fmt(r.mrr.mean)}</b></div><div class="t-row"><span>Recall@10</span><b class="num">${fmt(r.recall.mean)}</b></div><div class="t-row"><span>Recall@100</span><b class="num">${fmt(r.recall_depth.mean)}</b></div>`, e));
    row.addEventListener("mouseleave", hideTip);
    return row;
  });
  return h("section", { class: "section" },
    h("div", { class: "section-head" }, h("div", {}, h("h2", {}, "Retrieval quality"),
      h("p", {}, `SciFact test set: ${retrieval.n_queries} queries over ${retrieval.n_documents.toLocaleString()} abstracts. Bars are 95% bootstrap intervals over queries. Overlapping bars are not evidence of a difference: the paired tests in the README are.`))),
    h("div", { class: "card" }, h("div", { class: "lb" }, head, body)));
}

function tradeoff(ann) {
  const datasets = [...new Set(ann.records.map((r) => r.dataset))];
  let current = datasets.includes("scifact") ? "scifact" : datasets[0];
  const host = h("div"), seg = h("div", { class: "seg" });
  const keyOf = (r) => (r.method === "hnsw" ? "M=" + r.params.M : "lists=" + r.params.n_lists);
  const draw = () => {
    seg.replaceChildren(...datasets.map((d) => h("button", { "aria-pressed": String(d === current), onClick: () => { current = d; draw(); } }, d)));
    const rows = ann.records.filter((r) => r.dataset === current);
    const n = rows[0].n, series = [];
    for (const method of ["hnsw", "ivf"]) {
      const keys = [...new Set(rows.filter((r) => r.method === method).map(keyOf))];
      keys.forEach((key, i) => series.push({
        id: method + key, name: `${method.toUpperCase()} ${key}`, color: method === "hnsw" ? [cssVar("--s1"), cssVar("--s2"), cssVar("--s3")][i % 3] : cssVar("--s4"), dash: method === "ivf" ? "5 4" : "",
        points: rows.filter((r) => r.method === method && keyOf(r) === key).map((r) => ({ x: r.distance_computations, y: r.recall })).sort((a, b) => a.x - b.x),
      }));
    }
    const xs = series.flatMap((g) => g.points.map((p) => p.x));
    const lo = Math.pow(10, Math.floor(Math.log10(Math.min(...xs)))), hi = Math.pow(10, Math.ceil(Math.log10(Math.max(n, ...xs))));
    const ticks = []; for (let t = lo; t <= hi * 1.001; t *= 10) ticks.push(t);
    const floor = Math.max(0, Math.floor((Math.min(...series.flatMap((g) => g.points.map((p) => p.y))) - 0.02) * 10) / 10);
    lineChart(host, {
      series, label: "Recall versus distance computations", marker: true, height: 340,
      x: { type: "log", domain: [lo, hi], ticks, format: compact, label: "distance computations per query (log scale)" },
      y: { domain: [floor, 1.01], ticks: Array.from({ length: Math.round((1 - floor) * 10) + 1 }, (_, i) => +(floor + i / 10).toFixed(1)), format: (v) => v.toFixed(1), label: "recall@10 versus exact search" },
      tooltipTitle: (x) => `${compact(x)} distance computations`,
      extra: (svg, { sx, m, height: hgt }) => {
        const x = sx(n);
        svg.append(s("line", { x1: x, x2: x, y1: m.top, y2: hgt - m.bottom, stroke: "var(--faint)", "stroke-dasharray": "4 4" }),
          s("text", { x: x - 6, y: m.top + 12, "text-anchor": "end", fill: "var(--muted)", "font-size": 11.5 }, `exact scan = ${compact(n)}`));
      },
    });
  };
  draw();
  return h("section", { class: "section" },
    h("div", { class: "section-head" }, h("div", {}, h("h2", {}, "Recall versus work"),
      h("p", {}, "Each point is one setting (ef for HNSW, probed lists for IVF). Up and to the left is better. Work is counted in distance computations, which does not depend on how fast the Python is.")), seg),
    h("div", { class: "card" }, host));
}

function scalingSection(scaling) {
  const host = h("div"), seg = h("div", { class: "seg" });
  let mode = "work";
  const draw = () => {
    seg.replaceChildren(...[["work", "Distance computations"], ["time", "Latency"]].map(([k, label]) => h("button", { "aria-pressed": String(mode === k), onClick: () => { mode = k; draw(); } }, label)));
    const efs = [...new Set(scaling.records.map((r) => r.ef_search))];
    const pick = (r) => (mode === "work" ? r.distance_computations : r.latency_ms_p50);
    const series = efs.map((ef, i) => ({ id: "ef" + ef, name: `HNSW ef=${ef}`, color: [cssVar("--s1"), cssVar("--s2")][i % 2], points: scaling.records.filter((r) => r.ef_search === ef).map((r) => ({ x: r.n, y: pick(r) })) }));
    const first = scaling.records.filter((r) => r.ef_search === efs[0]);
    series.push({ id: "scan", name: mode === "work" ? "Exact scan" : "Exact scan (NumPy)", color: cssVar("--s0"), dash: "5 4", points: first.map((r) => ({ x: r.n, y: mode === "work" ? r.n : r.flat_latency_ms_mean })) });
    const ys = series.flatMap((x) => x.points.map((p) => p.y));
    const ylo = Math.pow(10, Math.floor(Math.log10(Math.min(...ys)))), yhi = Math.pow(10, Math.ceil(Math.log10(Math.max(...ys))));
    const xs = scaling.records.map((r) => r.n);
    lineChart(host, {
      series, marker: true, height: 320, label: "Scaling with corpus size",
      x: { type: "log", domain: [Math.min(...xs) * 0.9, Math.max(...xs) * 1.1], ticks: [...new Set(xs)], format: compact, label: "corpus size N (log scale)" },
      y: { type: "log", domain: [ylo, yhi], ticks: Array.from({ length: Math.round(Math.log10(yhi / ylo)) + 1 }, (_, i) => ylo * Math.pow(10, i)), format: mode === "work" ? compact : (v) => +v.toPrecision(2) + " ms", label: mode === "work" ? "distance computations per query" : "median latency per query", tooltipFormat: (v) => (mode === "work" ? compact(v) : v.toFixed(2) + " ms") },
      tooltipTitle: (x) => `N = ${x.toLocaleString()}`,
    });
  };
  draw();
  return h("section", { class: "section" },
    h("div", { class: "section-head" }, h("div", {}, h("h2", {}, "Does it scale?"),
      h("p", {}, "Synthetic clustered vectors, one graph grown step by step. HNSW work grows slowly with N. Wall-clock time is a different story: a NumPy scan is one vectorised call, while this pure-Python graph walk pays interpreter cost per hop.")), seg),
    h("div", { class: "card" }, host));
}
