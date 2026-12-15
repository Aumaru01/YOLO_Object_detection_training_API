/* Datasets tab: dataset list, overview card, class table, rename. */
"use strict";

const DS = { selected: null, info: null, editingClasses: false, renaming: false, view: "overview", folder: null };

function renderDatasetList() {
  const f = $("#ds-filter").value.trim().toLowerCase();
  const list = state.datasets.filter((d) => !f || d.id.toLowerCase().includes(f));
  let html = "", lastGroup = null;
  for (const d of list) {
    if (d.group !== lastGroup) { html += `<div class="ds-group">${esc(groupLabel(d.group))}</div>`; lastGroup = d.group; }
    html += `<button class="ds-item ${d.id === DS.selected ? "active" : ""}" data-id="${esc(d.id)}">
      <span class="ds-name">${esc(d.name)}</span>
      <span class="ds-meta">
        <span class="pill ${d.kind === "split" ? "split" : ""}">${d.kind === "split" ? "Prepared" : "Source"}</span>
        ${fmtInt(d.num_images)} img · ${d.num_classes} cls
        ${d.warnings.length ? `<span class="pill warn" title="${esc(d.warnings.join("\n"))}">!</span>` : ""}
      </span></button>`;
  }
  $("#ds-list").innerHTML = html || `<p class="muted small">No datasets found${f ? " for this filter" : ""}.</p>`;
}

async function selectDataset(id, { refresh = false } = {}) {
  DS.selected = id; DS.editingClasses = false; DS.renaming = false;
  if (refresh) PV.ds = null;  // reload the image grid too
  renderDatasetList();
  const d = byId(id);
  const el = $("#ds-detail");
  if (!d) { el.innerHTML = `<div class="empty">Dataset not found.</div>`; $("#ds-preview").hidden = true; return; }
  DS.info = { ...d, classes: null };
  renderDatasetDetail();
  try {
    const info = await api(`/datasets/info?id=${encodeURIComponent(id)}${refresh ? "&refresh=1" : ""}`);
    if (DS.selected !== id) return;
    DS.info = info;
    renderDatasetDetail();
  } catch (e) {
    if (DS.selected === id) $("#ds-classes").innerHTML = `<div class="notice bad">${esc(e.message)}</div>`;
  }
}

function renderDatasetDetail() {
  renderDatasetCard();
  applyDatasetView();
  showDetails(DS.selected, $("#ds-folder-details"), { history: true });
}

// Overview (counts, classes, folder details) vs Images (preview grid) of the selected dataset.
function applyDatasetView() {
  const images = DS.view === "images";
  const body = $("#ds-overview-body");
  if (body) body.hidden = images;
  $$(".ds-views [data-view]", $("#ds-detail")).forEach((b) => b.classList.toggle("active", b.dataset.view === DS.view));
  $("#ds-preview").hidden = !images || !DS.selected || !byId(DS.selected);
  if (images && DS.selected && byId(DS.selected) && (PV.ds !== DS.selected || (DS.folder && DS.folder !== PV.folder))) {
    pvSetDataset(DS.selected, DS.folder);
  }
}

function renderDatasetCard() {
  const d = DS.info;
  const el = $("#ds-detail");
  const folders = d.folders.filter((f) => !f.key.includes("/"));
  const tiles = [
    `<div class="tile"><div class="k">Images</div><div class="v">${fmtInt(d.num_images)}</div></div>`,
    `<div class="tile"><div class="k">Classes</div><div class="v">${d.num_classes}</div></div>`,
    ...(d.kind === "split" ? folders.map((f) => `<div class="tile"><div class="k">${esc(f.key)}</div><div class="v">${fmtInt(f.num_images)}</div></div>`) : []),
  ];
  if (d.classes) {
    const inst = d.classes.reduce((a, c) => a + c.instances, 0);
    tiles.push(`<div class="tile"><div class="k">Boxes</div><div class="v">${fmtInt(inst)}</div></div>`);
    tiles.push(`<div class="tile"><div class="k">No label / empty</div><div class="v">${fmtInt(d.images_without_label)} / ${fmtInt(d.background_images)}</div></div>`);
  }
  const pathWarn = d.warnings.some((w) => w.includes("Repair data.yaml path"));
  const warnings = d.warnings.map((w) => `<div class="notice warn">${esc(w)}${
    w.includes("Repair data.yaml path") ? `<br><button class="btn small" data-act="repair">Repair data.yaml path → this folder</button>` : ""}</div>`).join("");
  const unknown = d.unknown_class_ids && Object.keys(d.unknown_class_ids).length
    ? `<div class="notice bad">Labels reference class indices with no name: ${Object.entries(d.unknown_class_ids).map(([k, v]) => `#${esc(k)} (${v}×)`).join(", ")}.</div>` : "";

  el.innerHTML = `
    <div class="card">
      <div class="detail-head">
        <div class="grow">
          ${DS.renaming ? `
            <div class="rename-row">
              <input id="ds-newname" type="text" value="${esc(d.name)}" aria-label="New dataset name">
              <button class="btn primary" data-act="rename-save">Save</button>
              <button class="btn" data-act="rename-cancel">Cancel</button>
            </div>
            <p class="muted small">Renames the folder. Symlinks and preprocess records in other datasets that point at it are updated too.</p>`
          : `<h1>${esc(d.name)} <button class="btn small" data-act="rename" title="Rename dataset folder">Rename</button></h1>`}
          <div class="path">${esc(d.path)}</div>
        </div>
        <span class="pill ${d.kind === "split" ? "split" : ""}" title="${d.kind === "split"
          ? "Has data.yaml with train/val splits — trainable directly"
          : "Flat images/ + labels/ export — merge it into a prepared dataset to train"}">${d.kind === "split" ? "Prepared · trainable" : "Source (images + labels)"}</span>
      </div>
      <div class="seg ds-views" role="tablist">
        <button type="button" class="seg-btn" data-view="overview" role="tab">Overview</button>
        <button type="button" class="seg-btn" data-view="images" role="tab">Images (${fmtInt(d.num_images)})</button>
      </div>
      <div id="ds-overview-body">
      ${warnings}${unknown}
      <div class="tiles">${tiles.join("")}</div>
      <div class="btn-row">
        <button class="btn" data-view="images">Browse images</button>
        <button class="btn" data-act="ls">Export to Label Studio</button>
        ${d.trainable ? `<button class="btn primary" data-act="train" ${pathWarn ? 'title="Repair the data.yaml path first"' : ""}>Train on this dataset</button>` : ""}
        ${d.kind === "flat" ? `<button class="btn primary" data-act="merge">Re-index for training…</button>` : ""}
        <button class="btn" data-act="refresh" title="Recount images and labels">Recount</button>
      </div>
      <h3>Folder details</h3>
      <div id="ds-folder-details" class="folder-details"></div>
      <div id="ds-classes">${renderClassTable(d)}</div>
      </div>
    </div>`;
}

function renderClassTable(d) {
  if (!d.classes) return `<p class="muted">${spinner("Counting labels…")}</p>`;
  const max = Math.max(1, ...d.classes.map((c) => c.instances));
  const editing = DS.editingClasses;
  const rows = d.classes.map((c) => `
    <tr>
      <td class="idx">${c.index}</td>
      <td>${editing
        ? `<input type="text" class="cls-input" data-index="${c.index}" value="${esc(c.name)}" aria-label="Name of class ${c.index}">`
        : `<span class="swatch" style="background:${classColor(c.index)}"></span>${esc(c.name)}`}</td>
      <td class="num">${fmtInt(c.instances)}</td>
      <td class="num">${fmtInt(c.images)}</td>
      <td style="width:28%"><div class="bar" title="${c.instances} boxes"><span style="width:${(c.instances / max) * 100}%"></span></div></td>
    </tr>`).join("");
  return `
    <div class="table-tools">
      <h3>Class index → data name</h3>
      ${editing
        ? `<div class="btn-row" style="margin:0"><button class="btn" data-act="cls-cancel">Cancel</button><button class="btn primary" data-act="cls-save">Save names</button></div>`
        : `<button class="btn small" data-act="cls-edit" ${d.classes.length ? "" : "disabled"}>Edit names</button>`}
    </div>
    ${editing ? `<p class="muted small">Renaming keeps every index, so label files are untouched. Updates ${d.kind === "split" ? "data.yaml" : "classes.txt / notes.json"}. Class lists are merged <b>by name</b> when preparing datasets, so use the same spelling across sources.</p>` : ""}
    <div class="table-wrap"><table>
      <thead><tr><th>Index</th><th>Data name</th><th class="num">Boxes</th><th class="num">Images</th><th>Share of boxes</th></tr></thead>
      <tbody>${rows || `<tr><td colspan="5" class="muted">No classes defined.</td></tr>`}</tbody>
    </table></div>`;
}

$("#ds-detail").addEventListener("click", async (ev) => {
  const vb = ev.target.closest("[data-view]");
  if (vb) { go("datasets", { ds: DS.selected, ...(vb.dataset.view === "images" ? { view: "images" } : {}) }); return; }
  const btn = ev.target.closest("[data-act]");
  if (!btn) return;
  const d = DS.info;
  const act = btn.dataset.act;
  try {
    if (act === "rename") { DS.renaming = true; renderDatasetDetail(); $("#ds-newname").select(); }
    else if (act === "rename-cancel") { DS.renaming = false; renderDatasetDetail(); }
    else if (act === "rename-save") {
      const newName = $("#ds-newname").value.trim();
      btn.disabled = true;
      const r = await api("/datasets/rename", { json: { id: d.id, new_name: newName } });
      toast(`Renamed to ${newName}` + (r.symlinks_updated ? ` · ${r.symlinks_updated} links updated` : ""), "ok");
      await loadDatasets();
      selectDataset(r.id);
    }
    else if (act === "cls-edit") { DS.editingClasses = true; $("#ds-classes").innerHTML = renderClassTable(d); }
    else if (act === "cls-cancel") { DS.editingClasses = false; $("#ds-classes").innerHTML = renderClassTable(d); }
    else if (act === "cls-save") {
      const names = $$(".cls-input", $("#ds-classes")).sort((a, b) => a.dataset.index - b.dataset.index).map((i) => i.value.trim());
      btn.disabled = true;
      const r = await api("/datasets/classes", { method: "PUT", json: { id: d.id, names } });
      toast(`Class names saved (${r.updated_files.join(", ")})`, "ok");
      DS.editingClasses = false;
      d.classes.forEach((c, i) => (c.name = names[i]));
      $("#ds-classes").innerHTML = renderClassTable(d);
      loadDatasets();
    }
    else if (act === "repair") {
      const r = await api("/datasets/repair-yaml", { json: { id: d.id } });
      toast("data.yaml path set to " + r.path, "ok");
      await loadDatasets();
      selectDataset(d.id, { refresh: true });
    }
    else if (act === "refresh") selectDataset(d.id, { refresh: true });
    else if (act === "ls") go("labelstudio", { ds: d.id });
    else if (act === "train") go("train", { ds: d.id });
    else if (act === "merge") go("train", { sources: d.id });
  } catch (e) {
    btn.disabled = false;
    toast(e.message, "err");
  }
});
$("#ds-detail").addEventListener("keydown", (ev) => {
  if (ev.key === "Enter" && ev.target.id === "ds-newname") $('[data-act="rename-save"]').click();
  if (ev.key === "Escape" && ev.target.id === "ds-newname") $('[data-act="rename-cancel"]').click();
});
$("#ds-list").addEventListener("click", (ev) => {
  const b = ev.target.closest(".ds-item");
  if (b) go("datasets", { ds: b.dataset.id, ...(DS.view === "images" ? { view: "images" } : {}) });
});
$("#ds-filter").addEventListener("input", renderDatasetList);
$("#ds-refresh").addEventListener("click", async () => {
  await loadDatasets().catch((e) => toast(e.message, "err"));
  if (DS.selected) selectDataset(DS.selected, { refresh: true });
});

Tabs.datasets = {
  enter(params) {
    DS.view = params.get("view") === "images" ? "images" : "overview";
    DS.folder = params.get("folder");
    const id = params.get("ds");
    if (id && id !== DS.selected) selectDataset(id);
    else if (!id && !DS.selected && state.datasets.length) selectDataset(state.datasets[0].id);
    else applyDatasetView();
  },
};
