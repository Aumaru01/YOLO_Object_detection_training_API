/* Dataset root picker (top bar) and its dialog. */
"use strict";

// ---------------------------------------------------------------------------
// Dataset root
// ---------------------------------------------------------------------------
const ROOT = { settings: null };

function renderRoots() {
  const s = ROOT.settings;
  $("#root-select").innerHTML = s.roots.map((r) =>
    `<option value="${esc(r.path)}" ${r.path === s.dataset_root ? "selected" : ""}>${esc(r.path)}${r.exists ? "" : " (unreachable)"}</option>`).join("") +
    `<option value="__manage">Add / manage folders…</option>`;
  $("#root-list").innerHTML = s.roots.map((r) => `
    <div class="root-row ${r.path === s.dataset_root ? "current" : ""}">
      <span class="p">${esc(r.path)}${r.default ? ' <span class="muted">(project default)</span>' : ""}${r.exists ? "" : ' <span class="pill warn">unreachable</span>'}</span>
      ${r.path === s.dataset_root ? `<span class="pill split">current</span>` : `<button class="btn small" data-use="${esc(r.path)}">Use</button>`}
      ${r.default ? "" : `<button class="btn small danger" data-forget="${esc(r.path)}" title="Remove from this list (files are not touched)">Remove</button>`}
    </div>`).join("");
}

async function switchRoot(path) {
  const st = $("#root-status");
  try {
    ROOT.settings = await api("/settings/root", { method: "PUT", json: { path } });
    renderRoots();
    // Everything selected so far belongs to the previous root.
    DS.selected = null; DS.info = null; PV.ds = null; TR.selectedSources.clear();
    $("#ds-detail").innerHTML = `<div class="empty">Select a dataset on the left, or import one.</div>`;
    await loadDatasets();
    toast("Dataset root: " + ROOT.settings.dataset_root, "ok");
    setStatus(st, "");
    $("#root-dialog").close();
    go(state.tab);
    route();
  } catch (e) {
    setStatus(st, esc(e.message), "err");
    renderRoots();
    if (!$("#root-dialog").open) toast(e.message, "err");
  }
}

$("#root-select").addEventListener("change", (e) => {
  if (e.target.value === "__manage") {
    renderRoots();
    setStatus($("#root-status"), "");
    $("#root-dialog").showModal();
    $("#root-new").focus();
  } else switchRoot(e.target.value);
});
$("#root-close").addEventListener("click", () => $("#root-dialog").close());
$("#root-add").addEventListener("click", () => {
  const v = $("#root-new").value.trim();
  if (!v) { setStatus($("#root-status"), "Enter a folder path.", "err"); return; }
  switchRoot(v).then(() => { if (!$("#root-dialog").open) $("#root-new").value = ""; });
});
$("#root-new").addEventListener("keydown", (e) => { if (e.key === "Enter") $("#root-add").click(); });
$("#root-list").addEventListener("click", async (e) => {
  const use = e.target.closest("[data-use]"), forget = e.target.closest("[data-forget]");
  if (use) switchRoot(use.dataset.use);
  if (forget) {
    try {
      const wasCurrent = forget.dataset.forget === ROOT.settings.dataset_root;
      ROOT.settings = await api(`/settings/root?path=${encodeURIComponent(forget.dataset.forget)}`, { method: "DELETE" });
      renderRoots();
      if (wasCurrent) { DS.selected = null; PV.ds = null; await loadDatasets(); route(); }
    } catch (err) { setStatus($("#root-status"), esc(err.message), "err"); }
  }
});
$("#root-dialog").addEventListener("close", () => { if (ROOT.settings) renderRoots(); });
