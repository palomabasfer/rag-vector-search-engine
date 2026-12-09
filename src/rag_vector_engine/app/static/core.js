/* Shared helpers: DOM, API, tooltip, formatting and the small SVG chart kit. */
"use strict";

const NS = "http://www.w3.org/2000/svg";
const $ = (selector, root = document) => root.querySelector(selector);

function h(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props || {})) {
    if (value === undefined || value === null || value === false) continue;
    if (key === "class") node.className = value;
    else if (key === "style" && typeof value === "object") {
      for (const [name, v] of Object.entries(value)) name.startsWith("--") ? node.style.setProperty(name, v) : (node.style[name] = v);
    }
    else if (key === "html") node.innerHTML = value;
    else if (key.startsWith("on")) node.addEventListener(key.slice(2).toLowerCase(), value);
    else node.setAttribute(key, value === true ? "" : value);
  }
  for (const child of children.flat()) {
    if (child === null || child === undefined || child === false) continue;
    node.append(child.nodeType ? child : document.createTextNode(String(child)));
  }
  return node;
}

function s(tag, attrs = {}, ...children) {
  const node = document.createElementNS(NS, tag);
  for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
  for (const child of children.flat()) if (child) node.append(child.nodeType ? child : document.createTextNode(String(child)));
  return node;
}

const fmt = (value, digits = 3) => (value === null || value === undefined ? "–" : value.toFixed(digits));
const signed = (value, digits = 3) => (value === null || value === undefined ? "–" : (value >= 0 ? "+" : "−") + Math.abs(value).toFixed(digits));
const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));

async function api(path, body) {
  const options = body === undefined ? {} : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
  const response = await fetch(path, options);
  if (!response.ok) {
    let detail = response.statusText;
    try {
      const body = (await response.json()).detail;
      detail = Array.isArray(body) ? body.map((item) => item.msg).join("; ") : body || detail;
    } catch (_) { /* keep status text */ }
    throw new Error(detail);
  }
  return response.json();
}

const debounce = (fn, ms) => {
  let timer;
  return (...args) => { clearTimeout(timer); timer = setTimeout(() => fn(...args), ms); };
};

/* ---------- tooltip ---------- */
const tip = { node: null };
function showTip(html, event) {
  tip.node = tip.node || $("#tip");
  tip.node.innerHTML = html;
  tip.node.classList.add("on");
  const { innerWidth, innerHeight } = window;
  const box = tip.node.getBoundingClientRect();
  let x = event.clientX + 16, y = event.clientY + 14;
  if (x + box.width > innerWidth - 8) x = event.clientX - box.width - 16;
  if (y + box.height > innerHeight - 8) y = event.clientY - box.height - 14;
  tip.node.style.left = Math.max(8, x) + "px";
  tip.node.style.top = Math.max(8, y) + "px";
}
function hideTip() { (tip.node = tip.node || $("#tip")).classList.remove("on"); }

/* ---------- colour helpers ---------- */
function hexToRgb(hex) {
  const n = parseInt(hex.slice(1), 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}
function mix(a, b, t) {
  const ca = hexToRgb(a), cb = hexToRgb(b);
  return `rgb(${ca.map((v, i) => Math.round(v + (cb[i] - v) * t)).join(",")})`;
}
const cssVar = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

/* ---------- animated numbers ---------- */
function countUp(node, target, digits = 3, prefix = "", duration = 900) {
  if (matchMedia("(prefers-reduced-motion: reduce)").matches) { node.textContent = prefix + target.toFixed(digits); return; }
  const start = performance.now();
  const tick = (now) => {
    const t = clamp((now - start) / duration, 0, 1);
    const eased = 1 - Math.pow(1 - t, 4);
    node.textContent = prefix + (target * eased).toFixed(digits);
    if (t < 1) requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
}

/* ---------- scales ---------- */
function scale({ type = "linear", domain, range }) {
  const [d0, d1] = type === "log" ? domain.map(Math.log) : domain;
  const [r0, r1] = range;
  const f = (v) => r0 + (((type === "log" ? Math.log(v) : v) - d0) / (d1 - d0)) * (r1 - r0);
  f.invert = (px) => {
    const t = d0 + ((px - r0) / (r1 - r0)) * (d1 - d0);
    return type === "log" ? Math.exp(t) : t;
  };
  return f;
}

/* ---------- line chart with legend, crosshair, bands and tooltip ---------- */
/* series: [{id, name, color, dash, points: [{x, y, lo?, hi?}], width?}] */
function lineChart(host, options) {
  const { series, x, y, height = 330, tooltipTitle, legend = true, onClick, marker } = options;
  const hidden = new Set(options.hidden || []);
  host.innerHTML = "";
  host.classList.add("chart");
  const legendBox = legend ? h("div", { class: "legend" }) : null;
  const plot = h("div");
  host.append(...(legendBox ? [legendBox, plot] : [plot]));

  function drawLegend() {
    if (!legendBox) return;
    legendBox.innerHTML = "";
    for (const item of series) {
      legendBox.append(h("button", {
        class: "chip" + (hidden.has(item.id) ? " off" : ""), type: "button", "aria-pressed": String(!hidden.has(item.id)),
        onClick: () => { hidden.has(item.id) ? hidden.delete(item.id) : hidden.add(item.id); drawLegend(); draw(); },
      }, h("span", { class: "swatch", style: { background: item.color } }), item.name));
    }
  }

  function draw() {
    const width = Math.max(320, plot.clientWidth || host.clientWidth || 640);
    const m = { top: 14, right: 18, bottom: 44, left: 56 };
    const sx = scale({ type: x.type, domain: x.domain, range: [m.left, width - m.right] });
    const sy = scale({ domain: y.domain, range: [height - m.bottom, m.top] });
    const svg = s("svg", { viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": options.label || "Line chart" });

    const axis = s("g", { class: "axis" });
    for (const t of y.ticks) {
      axis.append(s("line", { class: "gridline", x1: m.left, x2: width - m.right, y1: sy(t), y2: sy(t) }));
      axis.append(s("text", { x: m.left - 10, y: sy(t) + 4, "text-anchor": "end" }, (y.format || ((v) => v))(t)));
    }
    for (const t of x.ticks) {
      axis.append(s("text", { x: sx(t), y: height - m.bottom + 20, "text-anchor": "middle" }, (x.format || ((v) => v))(t)));
      axis.append(s("line", { class: "domain", x1: sx(t), x2: sx(t), y1: height - m.bottom, y2: height - m.bottom + 4 }));
    }
    axis.append(s("line", { class: "domain", x1: m.left, x2: width - m.right, y1: height - m.bottom, y2: height - m.bottom }));
    if (x.label) axis.append(s("text", { class: "axis-title", x: (m.left + width - m.right) / 2, y: height - 6, "text-anchor": "middle" }, x.label));
    if (y.label) axis.append(s("text", { class: "axis-title", transform: `translate(14 ${(m.top + height - m.bottom) / 2}) rotate(-90)`, "text-anchor": "middle" }, y.label));
    svg.append(axis);

    const visible = series.filter((item) => !hidden.has(item.id));
    for (const item of visible) {
      const group = s("g", { "data-id": item.id });
      if (item.points.every((p) => p.lo !== undefined)) {
        const upper = item.points.map((p) => `${sx(p.x)},${sy(p.hi)}`);
        const lower = item.points.slice().reverse().map((p) => `${sx(p.x)},${sy(p.lo)}`);
        group.append(s("polygon", { class: "band", points: [...upper, ...lower].join(" "), fill: item.color }));
      }
      group.append(s("polyline", {
        class: "series-line", points: item.points.map((p) => `${sx(p.x)},${sy(p.y)}`).join(" "),
        stroke: item.color, "stroke-dasharray": item.dash || "none", "stroke-width": item.width || 2.4,
      }));
      if (marker) for (const p of item.points) group.append(s("circle", { cx: sx(p.x), cy: sy(p.y), r: 3.6, fill: item.color, stroke: cssVar("--surface"), "stroke-width": 1.5 }));
      svg.append(group);
    }

    const cross = s("line", { class: "cross", y1: m.top, y2: height - m.bottom, opacity: 0 });
    const dots = s("g");
    svg.append(cross, dots);
    const overlay = s("rect", { x: m.left, y: m.top, width: width - m.left - m.right, height: height - m.top - m.bottom, fill: "transparent", style: onClick ? "cursor:pointer" : "" });
    svg.append(overlay);

    const xs = [...new Set(series.flatMap((item) => item.points.map((p) => p.x)))].sort((a, b) => a - b);
    const nearest = (event) => {
      const box = svg.getBoundingClientRect();
      const px = ((event.clientX - box.left) / box.width) * width;
      let best = xs[0];
      for (const value of xs) if (Math.abs(sx(value) - px) < Math.abs(sx(best) - px)) best = value;
      return best;
    };
    overlay.addEventListener("mousemove", (event) => {
      const at = nearest(event);
      cross.setAttribute("x1", sx(at)); cross.setAttribute("x2", sx(at)); cross.setAttribute("opacity", 1);
      dots.innerHTML = "";
      const rows = [];
      for (const item of visible) {
        const p = item.points.find((q) => q.x === at);
        if (!p) continue;
        rows.push({ item, p });
        dots.append(s("circle", { cx: sx(at), cy: sy(p.y), r: 5, fill: item.color, stroke: cssVar("--surface"), "stroke-width": 2 }));
      }
      rows.sort((a, b) => b.p.y - a.p.y);
      showTip(
        `<div class="t-title">${tooltipTitle ? tooltipTitle(at) : at}</div>` +
        rows.map(({ item, p }) => `<div class="t-row"><span><span class="swatch" style="background:${item.color}"></span> ${item.name}</span><b class="num">${(y.tooltipFormat || ((v) => v.toFixed(3)))(p.y)}</b></div>`).join(""),
        event,
      );
    });
    overlay.addEventListener("mouseleave", () => { cross.setAttribute("opacity", 0); dots.innerHTML = ""; hideTip(); });
    if (onClick) overlay.addEventListener("click", (event) => onClick(nearest(event), event));

    if (options.extra) options.extra(svg, { sx, sy, m, width, height });
    plot.innerHTML = "";
    plot.append(svg);
  }

  drawLegend();
  draw();
  const observer = new ResizeObserver(debounce(draw, 60));
  observer.observe(host);
  host._redraw = draw;
  return { redraw: draw, observer };
}

/* ---------- misc ---------- */
function loading(text = "Loading") {
  return h("div", { class: "loading-screen" }, h("div", {}, h("div", { class: "spinner" }), text));
}

const esc = (text) => String(text).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const METHOD_COLOUR = { bm25: "var(--bm25)", dense: "var(--dense)", hnsw: "var(--hnsw)", hybrid: "var(--hybrid)", prf: "var(--prf)" };
const methodColour = (id) => cssVar("--" + id) || "#888";
const compact = (v) => (v >= 1e6 ? (v / 1e6).toFixed(1) + "M" : v >= 1e3 ? (v / 1e3).toFixed(v >= 1e4 ? 0 : 1) + "k" : String(Math.round(v)));
