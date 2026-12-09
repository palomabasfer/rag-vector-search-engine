/* Method page: how it works and what it cannot tell you. */
"use strict";

function renderMethod(root) {
  const step = (title, text) => h("div", { class: "card step" }, h("h3", {}, title), h("p", {}, text));
  root.append(
    h("div", { class: "eyebrow" }, "Method"),
    h("h1", { style: { fontSize: "clamp(28px, 3.6vw, 40px)", marginBottom: "10px" } }, "How the pieces work"),
    h("p", { class: "lede" }, "Everything below is implemented in this repository. Nothing calls a vector database."),
    h("div", { class: "steps", style: { marginTop: "26px" } },
      step("HNSW", "A stack of proximity graphs. Search enters at the sparse top layer, hops greedily towards the query, drops a layer and repeats, then widens the beam (ef) in the dense bottom layer."),
      step("BM25", "Classic lexical scoring: rare words count more, repeated words saturate, long documents are normalised."),
      step("Hybrid", "Reciprocal rank fusion merges the BM25 and dense rankings using ranks only, so their scores never need to be comparable."),
      step("Rocchio", "Pseudo-relevance feedback: move the query vector towards its top results. It replaces HyDE, which needs a language model.")),
    h("section", { class: "section" }, h("h2", {}, "Limits worth knowing"),
      h("div", { class: "card", style: { marginTop: "14px" } }, h("ul", { class: "list" },
        h("li", {}, h("b", {}, "Python speed. "), "The HNSW graph walk is pure Python, so at these sizes a vectorised exact scan can be faster in wall-clock time even though HNSW computes far fewer distances. The benchmark reports both."),
        h("li", {}, h("b", {}, "One neural model. "), "Dense results use all-MiniLM-L6-v2 only. Other embedders would shift the ranking."),
        h("li", {}, h("b", {}, "Small labelled set. "), "SciFact has 300 test queries; intervals are wide and several differences are not significant."),
        h("li", {}, h("b", {}, "Synthetic scaling. "), "The 100k-point experiment uses generated clusters, not real text."),
        h("li", {}, h("b", {}, "Extractive RAG. "), "It can only return sentences that exist in the corpus and it does not reason across passages."),
        h("li", {}, h("b", {}, "Licence. "), "SciFact is CC BY-NC; it is not redistributed in this repository.")))));
}
