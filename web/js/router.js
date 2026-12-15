/* Global state and hash routing between tabs. */
"use strict";

// ---------------------------------------------------------------------------
// Global state + routing
// ---------------------------------------------------------------------------
const state = {
  datasets: [],
  groups: [],
  baseDir: "",
  tab: "datasets",
};
const byId = (id) => state.datasets.find((d) => d.id === id);

function parseHash() {
  const h = location.hash.replace(/^#/, "");
  const [tab, query] = h.split("?");
  return { tab: tab || "datasets", params: new URLSearchParams(query || "") };
}
function go(tab, params = {}) {
  const q = new URLSearchParams(params).toString();
  location.hash = tab + (q ? "?" + q : "");
}

function route() {
  let { tab, params } = parseHash();
  if (tab === "preview") { tab = "datasets"; params.set("view", "images"); }  // old Preview-tab links
  const name = ["datasets", "label", "train", "monitor", "models", "test", "export"].includes(tab) ? tab : "datasets";
  state.tab = name;
  $$(".tab-panel").forEach((p) => (p.hidden = p.id !== "tab-" + name));
  $$(".tabs a").forEach((a) => a.classList.toggle("active", a.dataset.tab === name));
  Tabs[name]?.enter?.(params);
}
const Tabs = {};
