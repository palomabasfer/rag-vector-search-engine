/* Search lab: one query, five retrievers side by side. */
"use strict";

const SearchState = { text: "", example: null, k: 10 };

function renderSearch(root) {
  const input = h("input", { class: "field", type: "text", placeholder: "Ask a scientific question or type keywords…", "aria-label": "Search query", value: SearchState.text });
  const results = h("div");
  const run = async () => {
    SearchState.text = input.value;
    results.replaceChildren(loading("Searching"));
    try {
      await engine();
      const data = await api("/api/search", { query: input.value, k: SearchState.k, example: SearchState.example });
      results.replaceChildren(renderRuns(data));
    } catch (error) { results.replaceChildren(h("div", { class: "empty err" }, error.message)); }
  };
  input.addEventListener("input", () => { SearchState.example = null; });
  input.addEventListener("keydown", (e) => { if (e.key === "Enter") run(); });
  const examples = h("div", { class: "examples chip-row" });
  const fill = async () => {
    try { await engine(); } catch (error) { examples.replaceChildren(h("span", { class: "muted" }, error.message)); return; }
    examples.replaceChildren(...App.examples.slice(0, 14).map((ex) => h("button", { class: "chip", type: "button", title: ex.text, onClick: () => { input.value = ex.text; SearchState.example = ex.id; run(); } },
      h("span", { class: "t" }, ex.text))));
  };
  root.append(
    h("div", { class: "eyebrow" }, "Search lab"),
    h("h1", { style: { fontSize: "clamp(28px, 3.6vw, 40px)", marginBottom: "10px" } }, "Same query, five ways"),
    h("p", { class: "lede", style: { marginBottom: "22px" } }, "SciFact claims come with human-labelled evidence. Click an example to see which results are truly relevant; free text works too, but then there is no ground truth to mark."),
    h("div", { class: "searchbar" }, input, h("button", { class: "btn primary", onClick: run }, "Search")),
    examples,
    results);
  if (SearchState.text) run(); else results.append(h("div", { class: "empty" }, "Pick an example or type a query."));
  fill();
}

function renderRuns(data) {
  const wrap = h("div");
  if (data.example !== null) wrap.append(h("p", { class: "notice", style: { marginTop: "18px" } }, `Ground truth: ${data.relevant_total} abstract${data.relevant_total === 1 ? " is" : "s are"} labelled relevant to this claim. Green ✓ marks them.`));
  wrap.append(h("p", { class: "muted num", style: { fontSize: "12.5px", margin: "14px 0 0" } }, (data.embed_ms < 1 ? "The query vector for this example was precomputed. " : `Embedding the query took ${data.embed_ms.toFixed(0)} ms. `) + "It is shared by every method except BM25 and is not included in their times."));
  const grid = h("div", { class: "runs" });
  for (const method of App.meta.methods) {
    const run = data.runs[method.id], colour = methodColour(method.id);
    const found = run.results.filter((r) => r.relevant).length;
    grid.append(h("div", { class: "card run", style: { "--c": colour } },
      h("div", { class: "run-head" }, h("h3", {}, h("span", { class: "swatch", style: { background: colour } }), method.name)),
      h("p", { class: "muted", style: { fontSize: "12.5px", margin: "4px 0 0" } }, method.about),
      h("div", { class: "run-stats num" }, h("span", {}, h("b", {}, run.milliseconds.toFixed(1)), " ms"), h("span", {}, h("b", {}, compact(run.distance_computations)), " dist.")),
      data.example !== null ? h("div", { class: "hit-count" }, h("b", {}, found), ` of ${data.relevant_total} relevant in top ${data.k}`) : "",
      run.results.map((r, i) => hit(r, i + 1))));
  }
  wrap.append(grid);
  return wrap;
}

function hit(r, rank) {
  const body = h("div", { class: "hit-body" }, r.snippet);
  const node = h("div", { class: "hit" + (r.relevant ? " rel" : "") },
    h("div", { class: "hit-title" }, h("span", { class: "rank num" }, rank), h("span", {}, r.title || `Document ${r.id}`), r.relevant ? h("span", { class: "tag" }, "✓ relevant") : ""), body);
  node.addEventListener("click", async () => {
    node.classList.toggle("open");
    if (node.classList.contains("open") && !node.dataset.full) {
      node.dataset.full = "1";
      try { body.textContent = (await api(`/api/document/${r.id}`)).text; } catch (_) { /* keep the snippet */ }
    }
  });
  return node;
}
