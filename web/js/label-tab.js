/* Label tab: pick / upload images, edit their boxes (label-editor.js), save with downstream sync. */
"use strict";

const LT = {
  ds: "", folder: "", items: [], total: 0, offset: 0, limit: 50,
  idx: -1, path: "", seq: 0, busy: false, copies: [],
};
const ltDataset = () => byId(LT.ds);
const ltRef = () => ({ id: LT.ds, folder: LT.folder, path: LT.path });
const ltQuery = () => new URLSearchParams(ltRef()).toString();

// ---- folder / list ------------------------------------------------------------
function ltFillFolders(preferred) {
  const d = ltDataset();
  const folders = d ? d.folders : [];
  $("#lt-folder").innerHTML = folders.map((f) =>
    `<option value="${esc(f.key)}">${esc(f.key)}${f.num_images != null ? ` (${fmtInt(f.num_images)})` : ""}</option>`).join("");
  LT.folder = folders.some((f) => f.key === preferred) ? preferred : folders[0]?.key || "";
  $("#lt-folder").value = LT.folder;
  $("#lt-folder-field").hidden = folders.length < 2;
  const flat = d?.kind === "flat";
  $("#lt-upload").disabled = !flat;
  $("#lt-upload").title = flat ? "Add images to this labeled folder"
    : "Uploads go to labeled (flat) folders; re-index / split them afterwards";
}

async function ltLoadList(keepPath) {
  const seq = ++LT.seq;
  if (!LT.ds || !LT.folder) { $("#lt-list").innerHTML = `<p class="muted small">No folder selected.</p>`; $("#lt-pager").innerHTML = ""; return; }
  const p = new URLSearchParams({ id: LT.ds, folder: LT.folder, offset: LT.offset, limit: LT.limit, q: $("#lt-search").value.trim() });
  if ($("#lt-show").value === "unlabeled") p.set("unlabeled", "true");
  try {
    const r = await api("/datasets/images?" + p);
    if (seq !== LT.seq) return;
    LT.items = r.items; LT.total = r.total;
    if (!r.items.length && LT.offset > 0) { LT.offset = Math.max(0, LT.offset - LT.limit); return ltLoadList(keepPath); }
    LT.idx = LT.items.findIndex((it) => it.path === (keepPath ?? LT.path));
    ltRenderList();
  } catch (e) {
    if (seq === LT.seq) $("#lt-list").innerHTML = `<p class="status-line err">${esc(e.message)}</p>`;
  }
}

function ltRenderList() {
  $("#lt-list").innerHTML = LT.items.length ? LT.items.map((it, i) => `
    <button class="lt-item ${i === LT.idx ? "active" : ""}" data-i="${i}" title="${esc(it.path)}">
      <img loading="lazy" src="${fileUrl(LT.ds, LT.folder, it.path, true)}" alt="">
      <span class="lt-item-name">${esc(it.path)}</span>
      <span class="lt-item-meta ${it.boxes.length ? "" : "warn"}">${it.has_label ? `${it.boxes.length} box${it.boxes.length === 1 ? "" : "es"}` : "no label"}</span>
    </button>`).join("") : `<p class="muted small">No images${$("#lt-search").value || $("#lt-show").value ? " match" : " yet — upload some"}.</p>`;
  const pages = Math.ceil(LT.total / LT.limit), page = Math.floor(LT.offset / LT.limit) + 1;
  $("#lt-pager").innerHTML = pages > 1 ? `
    <button class="btn small" data-pg="-1" ${page <= 1 ? "disabled" : ""}>‹</button>
    <span class="muted small">${page} / ${pages} · ${fmtInt(LT.total)} img</span>
    <button class="btn small" data-pg="1" ${page >= pages ? "disabled" : ""}>›</button>`
    : `<span class="muted small">${fmtInt(LT.total)} image${LT.total === 1 ? "" : "s"}</span>`;
  $("#lt-list .lt-item.active")?.scrollIntoView({ block: "nearest" });
}

// ---- open / save -----------------------------------------------------------------
/** Save unsaved edits before moving on. false = the save failed, so stay. */
async function ltSettle() {
  if (!ED.dirty || !LT.path) return true;
  return ltSave();
}

async function ltOpen(i) {
  const it = LT.items[i];
  if (!it || LT.busy) return;
  if (!(await ltSettle())) return;
  LT.idx = i; LT.path = it.path;
  ltRenderList();
  $("#lt-name").textContent = it.path;
  $("#lt-name").title = `${LT.folder}/${it.path}`;
  setStatus($("#lt-status"), "");
  edOpen(fileUrl(LT.ds, LT.folder, it.path, false), it.boxes, ltDataset()?.class_names || []);
  store.set("lt-last", JSON.stringify({ ds: LT.ds, folder: LT.folder, path: it.path }));
  ltLoadCopies();
}

async function ltLoadCopies() {
  const path = LT.path;
  $("#lt-copies").textContent = "";
  LT.copies = [];
  try {
    const r = await api("/labeling/copies?" + ltQuery());
    if (path !== LT.path) return;
    LT.copies = r.copies;
    $("#lt-copies").innerHTML = r.copies.length
      ? `Also saved to ${r.copies.length} cop${r.copies.length === 1 ? "y" : "ies"}: ` +
        r.copies.map((c) => `<span title="${esc(c.image)}">${esc(c.dataset)} <i>(${esc(c.kind)})</i></span>`).join(", ")
      : "Not yet re-indexed or split — only this folder is changed.";
  } catch (e) { if (path === LT.path) $("#lt-copies").textContent = "Copies: " + e.message; }
}

async function ltSave() {
  if (!LT.path || LT.busy) return false;
  LT.busy = true;
  const path = LT.path, boxes = ED.boxes.map((b) => ({ ...b }));
  setStatus($("#lt-status"), spinner("Saving…"));
  try {
    const r = await api("/labeling/labels", { method: "PUT", json: { ...ltRef(), boxes } });
    const it = LT.items.find((x) => x.path === path);
    if (it) { it.boxes = r.boxes; it.has_label = true; }
    if (path === LT.path && edSnapshot() === JSON.stringify(boxes)) ED.dirty = false;
    let msg = `Saved ${r.boxes.length} box${r.boxes.length === 1 ? "" : "es"}`;
    if (r.synced.length) msg += ` · synced to ${r.synced.map((c) => esc(c.dataset)).join(", ")}`;
    const added = r.synced.flatMap((c) => c.added_classes || []);
    if (added.length) msg += ` (added class ${added.map(esc).join(", ")})`;
    if (r.unknown_class_boxes_not_synced) msg += ` · <b>${r.unknown_class_boxes_not_synced}</b> box(es) with an unnamed class not synced`;
    setStatus($("#lt-status"), msg, r.unknown_class_boxes_not_synced ? "warn" : "ok");
    ltRenderList(); edRender();
    return true;
  } catch (e) {
    setStatus($("#lt-status"), "Save failed: " + esc(e.message), "err");
    return false;
  } finally { LT.busy = false; }
}

async function ltStep(dir) {
  const i = LT.idx + dir;
  if (i >= 0 && i < LT.items.length) return ltOpen(i);
  const off = LT.offset + dir * LT.limit;
  if (off < 0 || off >= LT.total) return;
  if (!(await ltSettle())) return;
  LT.offset = off;
  await ltLoadList();
  ltOpen(dir > 0 ? 0 : LT.items.length - 1);
}

// ---- side panel ----------------------------------------------------------------
function ltRenderPanel() {
  const names = ED.names;
  $("#lt-classes").innerHTML = names.length ? names.map((n, i) => `
    <button class="lt-class ${i === ED.cls ? "active" : ""}" data-cls="${i}" style="--c:${classColor(i)}">
      <span class="swatch" style="background:${classColor(i)}"></span>
      <span class="lt-class-name">${esc(n)}</span><span class="muted small">${i < 9 ? i + 1 : ""}</span>
    </button>`).join("") : `<p class="muted small">No classes yet — add one below.</p>`;
  $("#lt-box-count").textContent = ED.boxes.length ? `(${ED.boxes.length})` : "";
  $("#lt-box-list").innerHTML = ED.boxes.map((b, i) => `
    <div class="lt-box-row ${i === ED.sel ? "active" : ""}" data-i="${i}">
      <span class="swatch" style="background:${classColor(b.cls)}"></span>
      <span class="lt-class-name">${esc(names[b.cls] ?? `#${b.cls}`)}</span>
      <span class="muted small">${Math.round(b.w * ED.natW)}×${Math.round(b.h * ED.natH)}</span>
      <button class="btn icon small" data-del="${i}" title="Delete box" aria-label="Delete box">✕</button>
    </div>`).join("") || `<p class="muted small">${LT.path ? "No boxes — drag on the image to draw one." : ""}</p>`;
  $("#lt-dirty").textContent = ED.dirty ? "● unsaved" : "";
  const open = !!LT.path;
  $("#lt-save").disabled = !open;
  $("#lt-prelabel").disabled = $("#lt-delete-img").disabled = !open;
  $("#lt-undo").disabled = !ED.undo.length;
  $("#lt-redo").disabled = !ED.redo.length;
  $("#lt-prev").disabled = !open || (LT.idx <= 0 && LT.offset <= 0);
  $("#lt-next").disabled = !open || (LT.idx >= LT.items.length - 1 && LT.offset + LT.limit >= LT.total);
}
ED.onRender = ltRenderPanel;

async function ltAddClass() {
  const name = $("#lt-new-class").value.trim();
  if (!name || !LT.ds) return;
  try {
    const r = await api("/labeling/classes", { json: { id: LT.ds, name } });
    const d = ltDataset();
    if (d) { d.class_names = r.class_names; d.num_classes = r.class_names.length; d.classes = null; }
    ED.names = r.class_names;
    ED.cls = r.class_names.length - 1;
    $("#lt-new-class").value = "";
    edRender();
    toast(`Added class "${name}"`, "ok");
  } catch (e) { toast(e.message, "err"); }
}

async function ltDeleteImage() {
  if (!LT.path) return;
  const extra = LT.copies.length
    ? `\n\nIts ${LT.copies.length} cop${LT.copies.length === 1 ? "y" : "ies"} in ${[...new Set(LT.copies.map((c) => c.dataset))].join(", ")} will be deleted too.`
    : "";
  if (!confirm(`Delete ${LT.path} and its label?${extra}\n\nThis cannot be undone.`)) return;
  try {
    await api("/labeling/image?" + ltQuery(), { method: "DELETE" });
    toast(`Deleted ${LT.path}`, "ok");
    const i = LT.idx;
    LT.path = ""; ED.dirty = false;
    await ltLoadList();
    if (LT.items.length) ltOpen(Math.min(i, LT.items.length - 1));
    else { edClose("No images left in this folder."); $("#lt-name").textContent = "No image"; }
    loadDatasets().catch(() => {});
  } catch (e) { toast(e.message, "err"); }
}

async function ltPrelabel() {
  if (!LT.path) return;
  const path = LT.path;
  setStatus($("#lt-status"), spinner("Asking the model…"));
  try {
    const r = await api("/labeling/prelabel", { json: { ...ltRef(), conf: 0.25 } });
    if (path !== LT.path) return;
    if (!r.boxes.length) {
      setStatus($("#lt-status"), `${esc(r.model)} found nothing here${r.unmatched.length ? "" : " (conf ≥ 0.25)"}.`, "warn");
    } else {
      edEdit(() => { ED.boxes.push(...r.boxes.map((b) => ({ cls: b.cls, x: b.x, y: b.y, w: b.w, h: b.h }))); });
      setStatus($("#lt-status"), `Added ${r.boxes.length} suggested box(es) from ${esc(r.model)} — check them, then Save.`, "ok");
    }
    if (r.unmatched.length) {
      setStatus($("#lt-status"), $("#lt-status").innerHTML + ` · skipped classes not in this folder: ${
        r.unmatched.map((u) => `${esc(u.name)} ×${u.count}`).join(", ")} (add them as classes to keep them)`, "warn");
    }
  } catch (e) {
    setStatus($("#lt-status"), esc(e.message) + (/model/i.test(e.message) ? ' — load one in the <a href="#test">Test tab</a>.' : ""), "err");
  }
}

// ---- upload / new folder -------------------------------------------------------------
async function ltUpload(files) {
  const d = ltDataset();
  if (!d || d.kind !== "flat") { toast("Choose a labeled (flat) folder to upload into.", "err"); return; }
  const list = [...files].filter((f) => /\.(jpe?g|png|bmp|webp)$/i.test(f.name));
  if (!list.length) { toast("No image files (jpg, png, bmp, webp).", "err"); return; }
  if (!(await ltSettle())) return;
  const st = $("#lt-upload-status");
  let ok = 0, last = "";
  const failed = [];
  for (const [n, f] of list.entries()) {
    setStatus(st, spinner(`Uploading ${n + 1} / ${list.length}: ${f.name}`));
    try {
      const r = await api(`/labeling/upload?id=${encodeURIComponent(d.id)}&name=${encodeURIComponent(f.name)}`,
        { method: "POST", body: f, headers: { "Content-Type": "application/octet-stream" } });
      ok++; last = r.path;
    } catch (e) { failed.push(`${f.name}: ${e.message}`); }
  }
  setStatus(st, `Uploaded ${ok} of ${list.length}.` + (failed.length ? `<br>${failed.map(esc).join("<br>")}` : ""), failed.length ? "warn" : "ok");
  if (!ok) return;
  LT.folder = "images";
  $("#lt-show").value = "unlabeled"; $("#lt-search").value = ""; LT.offset = 0;
  await ltLoadList(last);
  const i = LT.items.findIndex((it) => it.path === last);
  ltOpen(i >= 0 ? i : 0);
  loadDatasets().then(() => ltFillFolders(LT.folder)).catch(() => {});
}

function ltOpenFolderDialog() {
  const d = ltDataset();
  $("#ltf-group").value = d?.kind === "flat" ? d.group : "";
  $("#ltf-name").value = "";
  $("#ltf-classes").value = d ? d.class_names.join("\n") : "";
  setStatus($("#ltf-status"), "");
  $("#lt-folder-dialog").showModal();
  $("#ltf-name").focus();
}
async function ltCreateFolder() {
  const body = {
    name: $("#ltf-name").value.trim(),
    group: $("#ltf-group").value.trim(),
    class_names: $("#ltf-classes").value.split("\n").map((s) => s.trim()).filter(Boolean),
  };
  if (!body.name) return setStatus($("#ltf-status"), "Enter a folder name.", "err");
  if (!body.class_names.length) return setStatus($("#ltf-status"), "Enter at least one class name.", "err");
  setStatus($("#ltf-status"), spinner("Creating…"));
  try {
    const r = await api("/labeling/folders", { json: body });
    await loadDatasets();
    $("#lt-folder-dialog").close();
    toast(`Created ${r.id}`, "ok");
    await ltSelect(r.id, "images");
  } catch (e) { setStatus($("#ltf-status"), esc(e.message), "err"); }
}

// ---- selection + tab entry -------------------------------------------------------
async function ltSelect(ds, folder, path) {
  if (!(await ltSettle())) { $("#lt-dataset").value = LT.ds; $("#lt-folder").value = LT.folder; return; }
  LT.ds = byId(ds) ? ds : ""; LT.offset = 0; LT.path = ""; LT.idx = -1; LT.copies = [];
  $("#lt-dataset").value = LT.ds;
  ltFillFolders(folder);
  $("#lt-name").textContent = "No image";
  $("#lt-copies").textContent = "";
  setStatus($("#lt-status"), "");
  edClose(LT.ds ? "Pick an image on the left — or upload new ones." : "Choose a folder first.");
  ED.names = ltDataset()?.class_names || [];
  edRender();
  await ltLoadList(path || "");
  if (path) {
    let i = LT.items.findIndex((it) => it.path === path);
    if (i < 0) {   // not on the first page: search for it
      $("#lt-search").value = path.split("/").pop();
      await ltLoadList(path);
      i = LT.items.findIndex((it) => it.path === path);
    }
    if (i >= 0) ltOpen(i);
  }
}

Tabs.label = {
  async enter(params) {
    $("#lt-dataset").innerHTML = datasetOptions(() => true, LT.ds) || `<option value="">No folders yet</option>`;
    const ds = params.get("ds");
    if (ds) return ltSelect(ds, params.get("folder") || "", params.get("path") || "");
    if (LT.ds && byId(LT.ds)) { edLayout(); return; }
    let last = {};
    try { last = JSON.parse(store.get("lt-last") || "{}"); } catch { /* ignore */ }
    const first = state.datasets.find((d) => d.kind === "flat") || state.datasets[0];
    if (last.ds && byId(last.ds)) return ltSelect(last.ds, last.folder);
    if (first) return ltSelect(first.id);
    ltSelect("");
  },
};

// ---- events -----------------------------------------------------------------------
$("#lt-dataset").addEventListener("change", (e) => ltSelect(e.target.value));
$("#lt-folder").addEventListener("change", (e) => ltSelect(LT.ds, e.target.value));
$("#lt-show").addEventListener("change", () => { LT.offset = 0; ltLoadList(); });
let ltSearchTimer = 0;
$("#lt-search").addEventListener("input", () => {
  clearTimeout(ltSearchTimer);
  ltSearchTimer = setTimeout(() => { LT.offset = 0; ltLoadList(); }, 250);
});
$("#lt-list").addEventListener("click", (e) => {
  const b = e.target.closest(".lt-item");
  if (b) ltOpen(+b.dataset.i);
});
$("#lt-pager").addEventListener("click", async (e) => {
  const b = e.target.closest("[data-pg]");
  if (!b) return;
  LT.offset = Math.max(0, LT.offset + +b.dataset.pg * LT.limit);
  await ltLoadList();
});
$("#lt-upload").addEventListener("click", () => $("#lt-file").click());
$("#lt-file").addEventListener("change", (e) => { ltUpload(e.target.files); e.target.value = ""; });
for (const el of [$("#lt-list"), $("#lt-stage")]) {
  el.addEventListener("dragover", (e) => {
    if (!e.dataTransfer.types.includes("Files")) return;
    e.preventDefault(); el.classList.add("drop");
  });
  el.addEventListener("dragleave", () => el.classList.remove("drop"));
  el.addEventListener("drop", (e) => {
    el.classList.remove("drop");
    if (!e.dataTransfer.files.length) return;
    e.preventDefault(); ltUpload(e.dataTransfer.files);
  });
}
$("#lt-new-folder").addEventListener("click", ltOpenFolderDialog);
$("#ltf-cancel").addEventListener("click", () => $("#lt-folder-dialog").close());
$("#ltf-create").addEventListener("click", ltCreateFolder);

$("#lt-prev").addEventListener("click", () => ltStep(-1));
$("#lt-next").addEventListener("click", () => ltStep(1));
$("#lt-save").addEventListener("click", ltSave);
$("#lt-undo").addEventListener("click", edUndo);
$("#lt-redo").addEventListener("click", edRedo);
$("#lt-zoom-in").addEventListener("click", () => edZoom(ED.zoom * 1.25));
$("#lt-zoom-out").addEventListener("click", () => edZoom(ED.zoom / 1.25));
$("#lt-zoom-fit").addEventListener("click", () => edZoom(1));
$("#lt-prelabel").addEventListener("click", ltPrelabel);
$("#lt-delete-img").addEventListener("click", ltDeleteImage);
$("#lt-add-class").addEventListener("click", ltAddClass);
$("#lt-new-class").addEventListener("keydown", (e) => { if (e.key === "Enter") { e.preventDefault(); ltAddClass(); } });
$("#lt-classes").addEventListener("click", (e) => {
  const b = e.target.closest("[data-cls]");
  if (b) edSetClass(+b.dataset.cls);
});
$("#lt-box-list").addEventListener("click", (e) => {
  const del = e.target.closest("[data-del]");
  if (del) { ED.sel = +del.dataset.del; edDeleteSelected(); return; }
  const row = e.target.closest(".lt-box-row");
  if (row) { edSelect(+row.dataset.i); ED.cls = ED.boxes[ED.sel]?.cls ?? ED.cls; edRender(); }
});

document.addEventListener("keydown", (e) => {
  if (state.tab !== "label" || document.querySelector("dialog[open]")) return;
  const typing = e.target.closest?.("input, textarea, select");
  const ctrl = e.ctrlKey || e.metaKey, k = e.key.toLowerCase();
  if (ctrl && k === "s") { e.preventDefault(); ltSave(); return; }
  if (typing) return;
  if (ctrl && k === "z") { e.preventDefault(); e.shiftKey ? edRedo() : edUndo(); }
  else if (ctrl && k === "y") { e.preventDefault(); edRedo(); }
  else if (ctrl || e.altKey) return;
  else if (/^[1-9]$/.test(e.key)) edSetClass(+e.key - 1);
  else if (e.key === "Delete" || e.key === "Backspace") { e.preventDefault(); edDeleteSelected(); }
  else if (e.key === "Escape") edSelect(-1);
  else if (e.key === "ArrowLeft") { e.preventDefault(); ltStep(-1); }
  else if (e.key === "ArrowRight") { e.preventDefault(); ltStep(1); }
  else if (e.key === "+" || e.key === "=") edZoom(ED.zoom * 1.25);
  else if (e.key === "-") edZoom(ED.zoom / 1.25);
  else if (e.key === "0") edZoom(1);
});
window.addEventListener("beforeunload", (e) => { if (ED.dirty && LT.path) { e.preventDefault(); e.returnValue = ""; } });
