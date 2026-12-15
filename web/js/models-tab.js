/* Models tab: enter a folder, scan it for weights, then inspect / test / export / rename / delete. */
"use strict";

const MD = { root: "", models: [], open: new Set(), info: new Map(), seq: 0 };
const MD_ROLE = { project: "project", best: "best", last: "last", other: "" };

function mdRecentPaths() {
  try { return JSON.parse(store.get("md-paths") || "[]"); } catch { return []; }
}
function mdRemember(path) {
  const list = [path, ...mdRecentPaths().filter((p) => p !== path)].slice(0, 8);
  store.set("md-paths", JSON.stringify(list));
  mdFillRecent();
}
function mdFillRecent() {
  const list = [...new Set([...mdRecentPaths(), "models"])];
  $("#md-path-options").innerHTML = list.map((p) => `<option value="${esc(p)}">`).join("");
}

async function mdScan() {
  const path = $("#md-path").value.trim();
  const st = $("#md-status");
  if (!path) { setStatus(st, "Enter the folder to scan first.", "err"); $("#md-path").focus(); return; }
  const seq = ++MD.seq;
  $("#md-scan").disabled = true;
  setStatus(st, spinner(`Scanning ${path}…`));
  try {
    const r = await api("/model-files/scan?" + new URLSearchParams({ path }));
    if (seq !== MD.seq) return;
    MD.root = r.root; MD.models = r.models; MD.open.clear();
    mdRemember(path);
    const projects = new Set(r.models.map((m) => m.project)).size;
    setStatus(st, `${fmtInt(r.models.length)} model file${r.models.length === 1 ? "" : "s"} in ${fmtInt(projects)} project${projects === 1 ? "" : "s"} · <span class="mono">${esc(r.root)}</span>` +
      (r.truncated ? ` · <b>stopped early</b> (very large folder — scan a narrower path)` : ""), r.truncated ? "warn" : "ok");
    $("#md-tools").hidden = !r.models.length;
    mdRender();
  } catch (e) {
    if (seq === MD.seq) { setStatus(st, esc(e.message), "err"); MD.models = []; $("#md-tools").hidden = true; mdRender(); }
  } finally { if (seq === MD.seq) $("#md-scan").disabled = false; }
}

function mdFiltered() {
  const q = $("#md-filter").value.trim().toLowerCase(), fmt = $("#md-format").value;
  return MD.models.filter((m) => (!fmt || m.format === fmt) && (!q || m.rel.toLowerCase().includes(q)));
}

function mdRow(m) {
  const i = MD.models.indexOf(m), open = MD.open.has(m.path);
  const role = MD_ROLE[m.role];
  return `<tr class="md-row ${open ? "open" : ""}" data-i="${i}">
      <td><button class="md-toggle" data-act="info" title="Show checkpoint info">${open ? "▾" : "▸"}</button></td>
      <td class="md-file"><span class="mono">${esc(m.rel)}</span>${role ? ` <span class="md-role ${m.role}">${role}</span>` : ""}</td>
      <td><span class="md-fmt">${esc(m.format)}</span></td>
      <td class="num">${fmtBytes(m.size)}</td>
      <td class="nowrap">${esc(m.modified)}</td>
      <td class="md-acts">
        <button class="btn small" data-act="test" title="Open in the Test tab">Test</button>
        ${m.format === "pt" ? `<button class="btn small" data-act="export" title="Convert to ONNX in the Export tab">Export</button>` : ""}
        <button class="btn small" data-act="rename">Rename</button>
        <button class="btn small danger" data-act="delete">Delete</button>
      </td>
    </tr>${open ? `<tr class="md-info-row"><td></td><td colspan="5">${mdInfoHtml(m)}</td></tr>` : ""}`;
}

function mdInfoHtml(m) {
  const info = MD.info.get(m.path);
  if (!info) return `<span class="muted">${spinner("Reading checkpoint…")}</span>`;
  if (info.error) return `<span class="status-line err">${esc(info.error)}</span>`;
  if (m.format !== "pt") return `<span class="muted">${esc(m.format)} file — load it in the Test tab to see its classes.</span>`;
  const c = info.checkpoint || {}, ta = info.train_args || {};
  const metrics = ["mAP50", "mAP50_95", "precision", "recall"].filter((k) => c[k] != null)
    .map((k) => `${k} <b>${Number(c[k]).toFixed(3)}</b>`).join(" · ");
  return `<div class="md-info">
    ${c.saved_epoch != null ? `<div>Saved at epoch <b>${c.saved_epoch}</b>${c.epochs_run ? ` of ${c.epochs_run} run` : ""}${c.epochs_planned ? ` (${c.epochs_planned} planned)` : ""}</div>` : ""}
    ${metrics ? `<div>${metrics}</div>` : ""}
    ${ta.data ? `<div class="muted small">Trained on <span class="mono">${esc(ta.data)}</span>${ta.model ? ` from <span class="mono">${esc(ta.model)}</span>` : ""}${ta.imgsz ? ` · imgsz ${ta.imgsz}` : ""}</div>` : ""}
    ${info.date ? `<div class="muted small">Saved ${esc(String(info.date).replace("T", " ").slice(0, 19))}</div>` : ""}
    ${info.class_names ? `<div class="md-classes">${info.class_names.map((n, k) =>
      `<span><span class="swatch" style="background:${classColor(k)}"></span>${k} · ${esc(n)}</span>`).join("")}</div>` : ""}
    ${info.loaded_in_test ? `<div class="muted small">Currently loaded in the Test tab.</div>` : ""}
  </div>`;
}

function mdRender() {
  const list = mdFiltered();
  if (!MD.models.length) { $("#md-list").innerHTML = MD.root ? `<div class="empty">No model files found under this folder.</div>` : ""; return; }
  if (!list.length) { $("#md-list").innerHTML = `<p class="muted">Nothing matches the filter.</p>`; return; }
  const head = `<thead><tr><th></th><th>File</th><th>Format</th><th class="num">Size</th><th>Modified</th><th></th></tr></thead>`;
  if (!$("#md-group").checked) {
    $("#md-list").innerHTML = `<div class="table-wrap"><table class="md-table">${head}<tbody>${list.map(mdRow).join("")}</tbody></table></div>`;
    return;
  }
  const groups = new Map();
  for (const m of list) { if (!groups.has(m.project)) groups.set(m.project, []); groups.get(m.project).push(m); }
  $("#md-list").innerHTML = [...groups].map(([project, ms]) => `
    <div class="md-group">
      <div class="md-group-head">
        <h3>${esc(project)} <span class="muted small">${ms.length} file${ms.length === 1 ? "" : "s"} · ${fmtBytes(ms.reduce((a, m) => a + m.size, 0))}</span></h3>
        ${mdProjectRel(project) ? `<button class="btn small danger" data-del-project="${esc(project)}" title="Delete the whole project folder">Delete project</button>` : ""}
      </div>
      <div class="table-wrap"><table class="md-table">${head}<tbody>${ms.map(mdRow).join("")}</tbody></table></div>
    </div>`).join("");
}

/** Project path relative to the scan root ("" when the files sit directly in the root — not deletable here). */
function mdProjectRel(project) {
  return MD.models.some((m) => m.project === project && m.rel.startsWith(project + "/")) ? project : "";
}

async function mdDeleteProject(project) {
  const all = MD.models.filter((m) => m.project === project);
  const folder = MD.root.replace(/\/$/, "") + "/" + project;
  if (!confirm(`Delete the whole project "${project}"?\n\n${folder}\n\nEverything in this folder is removed — ${all.length} model file(s) ` +
    `(${fmtBytes(all.reduce((a, m) => a + m.size, 0))}) plus plots and results. If it is a training job's folder, the job's record and log are removed too.\n\nThis cannot be undone.`)) return;
  try {
    const r = await api("/model-files/project?" + new URLSearchParams({ root: MD.root, project }), { method: "DELETE" });
    toast(`Deleted project ${project} (${fmtInt(r.files)} files${r.jobs_removed.length ? ", job record removed" : ""})`, "ok");
    for (const m of all) { MD.open.delete(m.path); MD.info.delete(m.path); }
    MD.models = MD.models.filter((m) => m.project !== project);
    TS.projects = null;
    if (r.jobs_removed.length) monRefreshQueue();
    mdRender();
  } catch (e) { toast(e.message, "err"); }
}

async function mdToggleInfo(m) {
  if (MD.open.has(m.path)) { MD.open.delete(m.path); mdRender(); return; }
  MD.open.add(m.path);
  mdRender();
  if (MD.info.has(m.path)) return;
  try { MD.info.set(m.path, await api("/model-files/info?" + new URLSearchParams({ path: m.path }))); }
  catch (e) { MD.info.set(m.path, { error: e.message }); }
  mdRender();
}

async function mdRename(m) {
  const name = prompt(`Rename ${m.name} to (same folder, ${"." + m.format} is kept):`, m.name.replace(/\.[^.]+$/, ""));
  if (name == null || !name.trim() || name.trim() === m.name) return;
  try {
    const r = await api("/model-files/rename", { json: { path: m.path, new_name: name.trim() } });
    toast(`Renamed to ${r.name}`, "ok");
    MD.info.delete(m.path); MD.open.delete(m.path);
    await mdScan();
  } catch (e) { toast(e.message, "err"); }
}

async function mdDelete(m) {
  if (!confirm(`Delete ${m.rel}?\n\n${m.path}\n${fmtBytes(m.size)} · modified ${m.modified}\n\nThis cannot be undone.`)) return;
  try {
    await api("/model-files/file?" + new URLSearchParams({ path: m.path, root: MD.root }), { method: "DELETE" });
    toast(`Deleted ${m.name}`, "ok");
    MD.models = MD.models.filter((x) => x !== m);
    MD.open.delete(m.path); MD.info.delete(m.path);
    TS.projects = null;
    mdRender();
  } catch (e) { toast(e.message, "err"); }
}

$("#md-list").addEventListener("click", (e) => {
  const del = e.target.closest("[data-del-project]");
  if (del) { mdDeleteProject(del.dataset.delProject); return; }
  const btn = e.target.closest("[data-act]"), row = e.target.closest(".md-row");
  if (!row) return;
  const m = MD.models[+row.dataset.i];
  if (!m) return;
  const act = btn ? btn.dataset.act : "info";
  if (act === "info") mdToggleInfo(m);
  else if (act === "test") { TS.pendingPath = m.path; go("test"); }
  else if (act === "export") { $("#ex-path").value = m.path; go("export"); exInspect(); }
  else if (act === "rename") mdRename(m);
  else if (act === "delete") mdDelete(m);
});
$("#md-scan").addEventListener("click", mdScan);
$("#md-path").addEventListener("keydown", (e) => { if (e.key === "Enter") { e.preventDefault(); mdScan(); } });
$("#md-filter").addEventListener("input", mdRender);
$("#md-format").addEventListener("change", mdRender);
$("#md-group").addEventListener("change", mdRender);

Tabs.models = {
  enter() {
    mdFillRecent();
    if (!$("#md-path").value) $("#md-path").value = mdRecentPaths()[0] || "";
    if (!MD.root) $("#md-path").focus();   // the user enters a path, then presses Scan
  },
};
