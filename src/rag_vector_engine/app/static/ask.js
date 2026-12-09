/* Ask the corpus: extractive retrieval-augmented answers with citations. */
"use strict";

const AskState = { question: "" };
const ASK_EXAMPLES = ["Does vitamin D deficiency increase the risk of infection?", "How do statins affect cancer risk?", "What causes antibiotic resistance in bacteria?", "Is metformin associated with lower mortality?"];

function renderAsk(root) {
  const box = h("textarea", { class: "field", placeholder: "Ask something the abstracts might answer…", "aria-label": "Question" }, AskState.question);
  const out = h("div");
  const run = async () => {
    AskState.question = box.value;
    out.replaceChildren(loading("Retrieving passages"));
    try {
      await engine();
      out.replaceChildren(renderAnswer(await api("/api/ask", { question: box.value, k: 5 })));
    } catch (error) { out.replaceChildren(h("div", { class: "empty err" }, error.message)); }
  };
  box.addEventListener("keydown", (e) => { if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) run(); });
  root.append(
    h("div", { class: "eyebrow" }, "Ask the corpus"),
    h("h1", { style: { fontSize: "clamp(28px, 3.6vw, 40px)", marginBottom: "10px" } }, "Answers you can trace"),
    h("p", { class: "lede", style: { marginBottom: "20px" } }, "Abstracts are cut into overlapping chunks, searched with HNSW and BM25, and fused. The answer is extractive: it quotes the best sentences and cites the chunks. No language model writes anything, so nothing can be invented."),
    box,
    h("div", { style: { display: "flex", gap: "10px", marginTop: "12px", flexWrap: "wrap", alignItems: "center" } },
      h("button", { class: "btn primary", onClick: run }, "Ask"),
      h("span", { class: "muted", style: { fontSize: "13px" } }, "or press ⌘/Ctrl + Enter"),
      h("div", { class: "chip-row" }, ASK_EXAMPLES.map((q) => h("button", { class: "chip", type: "button", onClick: () => { box.value = q; run(); } }, q)))),
    out);
  if (AskState.question) run();
}

function highlight(text, sentence) {
  const at = text.indexOf(sentence);
  if (at < 0) return [text];
  return [text.slice(0, at), h("mark", {}, sentence), text.slice(at + sentence.length)];
}

function renderAnswer(data) {
  const extract = h("p", { class: "extract" });
  data.passages.slice(0, 3).forEach((p, i) => extract.append(p.sentence + " ", h("a", { class: "cite", href: `#p${i + 1}`, onClick: (e) => { e.preventDefault(); document.getElementById("p" + (i + 1)).scrollIntoView({ behavior: "smooth" }); } }, i + 1), " "));
  return h("div", { style: { marginTop: "22px", display: "grid", gap: "16px" } },
    h("div", { class: "card answer" },
      h("div", { style: { display: "flex", gap: "8px", alignItems: "center", justifyContent: "space-between", flexWrap: "wrap" } },
        h("h3", {}, "Extractive answer"), h("span", { class: "badge good" }, "no generation · every sentence is quoted")),
      extract,
      h("div", { class: "muted num", style: { fontSize: "12.5px", marginTop: "14px" } }, `${data.milliseconds.toFixed(0)} ms · ${compact(data.chunks)} chunks indexed · ${compact(data.distance_computations)} distance computations in the graph`)),
    h("div", { class: "card" }, h("h3", { style: { marginBottom: "6px" } }, "Sources"),
      data.passages.map((p, i) => h("div", { class: "passage", id: "p" + (i + 1) },
        h("div", { class: "n" }, i + 1),
        h("div", {}, h("h3", {}, p.title || `Document ${p.document}`), h("p", {}, highlight(p.text, p.sentence)), h("div", { class: "meta num" }, `document ${p.document} · fusion score ${p.score.toFixed(4)}`))))));
}
