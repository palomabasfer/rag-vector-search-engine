/* App shell: data loading, routing and theme. */
"use strict";

const App = { meta: null, results: {}, examples: [], status: null, cleanup: [] };

const ROUTES = {
  overview: { title: "Overview", render: renderOverview },
  search: { title: "Search lab", render: renderSearch },
  graph: { title: "HNSW graph", render: renderGraph },
  ask: { title: "Ask the corpus", render: renderAsk },
  method: { title: "Method", render: renderMethod },
};

function route() {
  const name = (location.hash.replace(/^#\/?/, "") || "overview").split("?")[0];
  const id = ROUTES[name] ? name : "overview", entry = ROUTES[id];
  App.cleanup.splice(0).forEach((fn) => fn());
  hideTip();
  document.querySelectorAll("#tabs a").forEach((a) => a.classList.toggle("active", a.dataset.route === id));
  document.title = `${entry.title} · VectorLens`;
  const view = h("div", { class: "view" });
  $("#view").replaceChildren(view);
  entry.render(view);
  window.scrollTo({ top: 0 });
}

function initTheme() {
  const saved = localStorage.getItem("vectorlens-theme");
  document.documentElement.dataset.theme = saved || (matchMedia("(prefers-color-scheme: light)").matches ? "light" : "dark");
  $("#theme").addEventListener("click", () => {
    const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    localStorage.setItem("vectorlens-theme", next);
    route();
  });
}

async function boot() {
  initTheme();
  $("#view").replaceChildren(loading("Loading results"));
  try {
    const [meta, results] = await Promise.all([api("/api/meta"), api("/api/results")]);
    App.meta = meta; App.results = results;
    App.methodById = Object.fromEntries(meta.methods.map((m) => [m.id, m]));
    $("#repo").href = meta.repository;
  } catch (error) {
    $("#view").replaceChildren(h("div", { class: "loading-screen err" }, `Could not load the app data: ${error.message}`));
    return;
  }
  window.addEventListener("hashchange", route);
  route();
}

/* The engine (embeddings, indexes) loads on first use; the first call can take a few seconds. */
async function engine() {
  if (!App.status) {
    App.status = await api("/api/status");
    App.examples = (await api("/api/examples")).items;
  }
  return App.status;
}

boot();
