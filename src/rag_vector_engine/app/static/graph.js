/* HNSW graph: replay one search through the layers on a 2-D map of the corpus. */
"use strict";

const GraphState = { text: "", example: null, ef: 20 };
const LAYER_COLOURS = ["#8a97a8", "#7aa2ff", "#b794f6", "#f5a524", "#fb7185"];

function renderGraph(root) {
  const input = h("input", { class: "field", type: "text", placeholder: "Type a query and watch the graph search for it…", "aria-label": "Query", value: GraphState.text });
  const canvas = h("canvas", { "aria-label": "HNSW search path over a 2-D map of the corpus" });
  const box = h("div", { class: "canvas-box" }, canvas);
  const side = h("div", { class: "stack" });
  const examples = h("div", { class: "chip-row", style: { marginTop: "12px" } });
  const state = { background: null, data: null, t: 0, playing: false, frame: 0, hover: null };
  let ctx = null, size = { w: 0, h: 0 };

  const slider = h("input", { type: "range", min: 0, max: 1, step: 1, value: 0, "aria-label": "Search step" });
  const efLabel = h("span", { class: "num" }, String(GraphState.ef));
  const efInput = h("input", { type: "range", min: 5, max: 200, step: 5, value: GraphState.ef, "aria-label": "ef search" });
  const playBtn = h("button", { class: "btn", type: "button" }, "Replay");
  const info = h("div", { class: "card" });

  const pad = 26;
  const px = (p) => [pad + p[0] * (size.w - pad * 2), pad + (1 - p[1]) * (size.h - pad * 2)];

  function resize() {
    const dpr = window.devicePixelRatio || 1, r = box.getBoundingClientRect();
    size = { w: r.width, h: r.height };
    canvas.width = Math.round(r.width * dpr); canvas.height = Math.round(r.height * dpr);
    ctx = canvas.getContext("2d"); ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    draw();
  }

  function draw() {
    if (!ctx) return;
    ctx.clearRect(0, 0, size.w, size.h);
    const faint = cssVar("--faint"), text = cssVar("--text"), surface = cssVar("--surface");
    if (state.background) {
      state.background.points.forEach((p, i) => {
        const [x, y] = px(p), lv = state.background.levels[i];
        ctx.globalAlpha = lv > 0 ? 0.75 : 0.28;
        ctx.fillStyle = lv > 0 ? LAYER_COLOURS[Math.min(lv, 4)] : faint;
        ctx.beginPath(); ctx.arc(x, y, lv > 0 ? 2.4 + lv * 0.5 : 1.5, 0, 7); ctx.fill();
      });
      ctx.globalAlpha = 1;
    }
    const d = state.data;
    if (!d) return;
    const upto = Math.floor(state.t), pts = d.points;
    const out = {};
    for (const [layer, from, to] of d.edges) (out[layer + ":" + from] = out[layer + ":" + from] || []).push(to);
    // edges of expanded nodes, then the nodes, coloured by layer
    ctx.lineWidth = 1;
    for (let i = 0; i < Math.min(upto, d.steps.length); i++) {
      const [layer, node] = d.steps[i], a = pts[node];
      if (!a) continue;
      ctx.strokeStyle = LAYER_COLOURS[Math.min(layer, 4)]; ctx.globalAlpha = layer > 0 ? 0.55 : 0.2;
      for (const to of out[layer + ":" + node] || []) {
        const b = pts[to]; if (!b) continue;
        const [x1, y1] = px(a), [x2, y2] = px(b);
        ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
      }
    }
    ctx.globalAlpha = 1;
    // the path actually taken: consecutive expanded nodes in the upper layers
    ctx.lineWidth = 2.2; ctx.lineJoin = "round";
    let last = null;
    for (let i = 0; i < Math.min(upto, d.steps.length); i++) {
      const [layer, node] = d.steps[i], p = pts[node]; if (!p) continue;
      const [x, y] = px(p);
      if (layer > 0 && last && last.layer === layer) { ctx.strokeStyle = LAYER_COLOURS[Math.min(layer, 4)]; ctx.beginPath(); ctx.moveTo(last.x, last.y); ctx.lineTo(x, y); ctx.stroke(); }
      ctx.fillStyle = LAYER_COLOURS[Math.min(layer, 4)]; ctx.globalAlpha = layer > 0 ? 1 : 0.85;
      ctx.beginPath(); ctx.arc(x, y, layer > 0 ? 4.4 : 2.6, 0, 7); ctx.fill();
      last = { x, y, layer };
    }
    ctx.globalAlpha = 1;
    if (last && state.t < d.steps.length) { ctx.strokeStyle = text; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(last.x, last.y, 9, 0, 7); ctx.stroke(); }
    if (state.t >= d.steps.length - 0.5) {
      const hit = new Set(d.result);
      for (const id of d.exact) { const p = pts[id]; if (!p) continue; const [x, y] = px(p); ctx.strokeStyle = text; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(x, y, 9, 0, 7); ctx.stroke(); }
      for (const id of d.result) { const p = pts[id]; if (!p) continue; const [x, y] = px(p); ctx.fillStyle = cssVar("--hybrid"); ctx.strokeStyle = surface; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(x, y, 6, 0, 7); ctx.fill(); ctx.stroke(); }
      void hit;
    }
    const entry = pts[d.entry];
    if (entry) { const [x, y] = px(entry); ctx.fillStyle = text; ctx.save(); ctx.translate(x, y); ctx.rotate(Math.PI / 4); ctx.fillRect(-5, -5, 10, 10); ctx.restore(); }
  }

  function renderInfo() {
    const d = state.data;
    if (!d) return;
    const status = App.status, counts = {};
    d.steps.forEach(([layer]) => (counts[layer] = (counts[layer] || 0) + 1));
    const shown = Math.min(Math.floor(state.t), d.steps.length);
    info.replaceChildren(
      h("h3", { style: { marginBottom: "8px" } }, "This search"),
      h("div", { class: "kv" }, "Recall@10 vs exact", h("b", { class: "num" }, (d.recall * 100).toFixed(0) + "%")),
      h("div", { class: "kv" }, "Distance computations", h("b", { class: "num" }, `${d.distance_computations} of ${status.documents.toLocaleString()}`)),
      h("div", { class: "kv" }, "Nodes expanded", h("b", { class: "num" }, `${shown} / ${d.steps.length}`)),
      ...Object.keys(counts).map(Number).sort((a, b) => b - a).map((layer) => h("div", { class: "kv" }, h("span", { style: { display: "inline-flex", gap: "8px", alignItems: "center" } }, h("i", { class: "swatch", style: { background: LAYER_COLOURS[Math.min(layer, 4)] } }), layer === 0 ? "Layer 0 (all points)" : `Layer ${layer}`), h("b", { class: "num" }, counts[layer]))));
  }

  function play() {
    cancelAnimationFrame(state.frame);
    const d = state.data; if (!d) return;
    state.t = 0; state.playing = true;
    const total = d.steps.length, start = performance.now(), ms = 4200;
    const tick = (now) => {
      state.t = Math.min(total, ((now - start) / ms) * total);
      slider.value = Math.floor(state.t); draw(); renderInfo();
      if (state.t < total) state.frame = requestAnimationFrame(tick); else { state.playing = false; draw(); renderInfo(); }
    };
    state.frame = requestAnimationFrame(tick);
  }

  async function run() {
    GraphState.text = input.value; GraphState.ef = +efInput.value;
    if (!input.value.trim()) return;
    try {
      await engine();
      if (!state.background) state.background = await api("/api/background");
      state.data = await api("/api/graph", { query: input.value, ef: GraphState.ef, example: GraphState.example });
      slider.max = state.data.steps.length; resize(); play();
    } catch (error) { info.replaceChildren(h("div", { class: "err" }, error.message)); }
  }

  input.addEventListener("input", () => { GraphState.example = null; });
  input.addEventListener("keydown", (e) => { if (e.key === "Enter") run(); });
  efInput.addEventListener("input", () => { efLabel.textContent = efInput.value; });
  efInput.addEventListener("change", run);
  playBtn.addEventListener("click", () => (state.data ? play() : run()));
  slider.addEventListener("input", () => { cancelAnimationFrame(state.frame); state.t = +slider.value; draw(); renderInfo(); });
  canvas.addEventListener("mousemove", (e) => {
    const d = state.data; if (!d) return;
    const r = canvas.getBoundingClientRect(); let best = null, bestDist = 12;
    for (const [id, p] of Object.entries(d.points)) { const [x, y] = px(p); const dist = Math.hypot(x - (e.clientX - r.left), y - (e.clientY - r.top)); if (dist < bestDist) { best = id; bestDist = dist; } }
    if (best) showTip(`<div class="t-title">${esc(d.titles[best] || "Document " + best)}</div><div class="t-row"><span>document</span><b class="num">${best}</b></div>${d.result.includes(+best) ? '<div class="t-row"><span>HNSW result</span><b>yes</b></div>' : ""}${d.exact.includes(+best) ? '<div class="t-row"><span>exact top 10</span><b>yes</b></div>' : ""}`, e); else hideTip();
  });
  canvas.addEventListener("mouseleave", hideTip);

  const ro = new ResizeObserver(debounce(resize, 80)); ro.observe(box);
  App.cleanup.push(() => { cancelAnimationFrame(state.frame); ro.disconnect(); });

  side.append(
    h("div", { class: "card" },
      h("div", { class: "control-label" }, h("span", {}, "ef (beam width)"), efLabel), efInput,
      h("p", { class: "muted", style: { fontSize: "12.5px", margin: "10px 0 0" } }, "Wider beam: more nodes visited, higher recall."),
      h("div", { class: "control-label", style: { marginTop: "16px" } }, h("span", {}, "Step")), slider,
      h("div", { style: { marginTop: "14px" } }, playBtn)),
    info,
    h("p", { class: "notice" }, "Positions are the first two principal components of the embeddings, a coarse shadow of 384 dimensions: close on the map does not always mean close in the graph."));

  root.append(
    h("div", { class: "eyebrow" }, "HNSW graph"),
    h("h1", { style: { fontSize: "clamp(28px, 3.6vw, 40px)", marginBottom: "10px" } }, "Watch the search walk"),
    h("p", { class: "lede", style: { marginBottom: "20px" } }, "The query enters at the diamond in the sparsest layer, hops greedily towards its neighbourhood, drops a layer and repeats. Green dots are what HNSW returned; white rings are the true nearest neighbours."),
    h("div", { class: "searchbar" }, input, h("button", { class: "btn primary", onClick: run }, "Search")), examples,
    h("div", { class: "graphwrap" }, h("div", {}, box,
      h("div", { class: "legend-key" }, h("span", {}, h("i", { style: { background: "#8a97a8" } }), "layer 0"), h("span", {}, h("i", { style: { background: "#7aa2ff" } }), "layer 1"), h("span", {}, h("i", { style: { background: "#b794f6" } }), "layer 2+"), h("span", {}, h("i", { style: { background: "var(--hybrid)" } }), "HNSW result"), h("span", {}, h("i", { class: "ring" }), "exact top 10"), h("span", {}, "◆ entry point"))), side));
  engine().then(() => examples.replaceChildren(...App.examples.slice(0, 6).map((ex) => h("button", { class: "chip", type: "button", title: ex.text, onClick: () => { input.value = ex.text; GraphState.example = ex.id; run(); } }, h("span", { class: "t" }, ex.text))))).catch((e) => examples.replaceChildren(h("span", { class: "muted" }, e.message)));
  resize();
  if (GraphState.text) run();
}
