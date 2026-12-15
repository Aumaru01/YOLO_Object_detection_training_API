/* Datasets tab, Images view: box overlays and the paginated preview grid. */
"use strict";

// ---------------------------------------------------------------------------
// Box overlay rendering (preview grid + lightbox)
// ---------------------------------------------------------------------------
function boxesHtml(boxes, names, showTags = true) {
  return boxes.map((b) => {
    const left = (b.x - b.w / 2) * 100, top = (b.y - b.h / 2) * 100;
    const color = classColor(b.cls);
    const name = names[b.cls] ?? `#${b.cls}`;
    return `<div class="box ${top < 7 ? "below" : ""}" style="left:${left}%;top:${top}%;width:${b.w * 100}%;height:${b.h * 100}%;border-color:${color}">${
      showTags ? `<span class="tag" style="background:${color}">${esc(name)}</span>` : ""}</div>`;
  }).join("");
}
const fileUrl = (ds, folder, path, thumb) =>
  `/datasets/file?ds=${encodeURIComponent(ds)}&folder=${encodeURIComponent(folder)}&path=${encodeURIComponent(path)}${thumb ? "&thumb=1" : ""}`;

// ---------------------------------------------------------------------------
// Dataset images view (preview grid + lightbox), shown on the Datasets tab
// ---------------------------------------------------------------------------
const PV = { ds: null, folder: null, cls: "", q: "", unlabeled: false, offset: 0, limit: 48, total: 0, items: [], lb: -1, req: 0 };

function pvSetDataset(id, folder) {
  const d = byId(id);
  if (!d) return;
  PV.ds = id;
  $("#pv-folder").innerHTML = d.folders.map((f) =>
    `<option value="${esc(f.key)}">${esc(f.key)} (${fmtInt(f.num_images)})</option>`).join("");
  PV.folder = folder && d.folders.some((f) => f.key === folder) ? folder : d.folders[0]?.key;
  $("#pv-folder").value = PV.folder || "";
  $("#pv-class").innerHTML = `<option value="">All classes</option>` +
    d.class_names.map((n, i) => `<option value="${i}">${i} · ${esc(n)}</option>`).join("");
  PV.cls = ""; PV.offset = 0;
  pvLoad();
}

async function pvLoad() {
  if (!PV.ds || !PV.folder) { $("#pv-grid").innerHTML = `<div class="empty">This dataset has no browsable folder.</div>`; return; }
  const req = ++PV.req;
  $("#pv-grid").innerHTML = `<p class="muted">${spinner("Loading images…")}</p>`;
  const q = new URLSearchParams({ id: PV.ds, folder: PV.folder, offset: PV.offset, limit: PV.limit });
  if (PV.cls !== "") q.set("class_id", PV.cls);
  if (PV.q) q.set("q", PV.q);
  if (PV.unlabeled) q.set("unlabeled", "true");
  try {
    const r = await api("/datasets/images?" + q);
    if (req !== PV.req) return;
    PV.total = r.total; PV.items = r.items;
    pvRender();
  } catch (e) {
    $("#pv-grid").innerHTML = `<div class="notice bad">${esc(e.message)}</div>`;
  }
}

function pvRender() {
  const names = byId(PV.ds)?.class_names || [];
  const grid = $("#pv-grid");
  grid.classList.toggle("hide-boxes", !$("#pv-boxes").checked);
  grid.innerHTML = PV.items.map((it, i) => `
    <button class="thumb" data-i="${i}" title="${esc(it.path)}">
      <div class="frame"><div class="imgbox">
        <img loading="lazy" src="${fileUrl(PV.ds, PV.folder, it.path, true)}" alt="${esc(it.path)}">
        ${boxesHtml(it.boxes, names)}
      </div></div>
      <div class="cap"><span class="fn">${esc(it.path)}</span>${
        !it.has_label ? `<span class="pill warn">no label</span>` : `<span class="pill">${it.boxes.length} box${it.boxes.length === 1 ? "" : "es"}</span>`}</div>
    </button>`).join("") || `<div class="empty">No images match.</div>`;
  const from = PV.total ? PV.offset + 1 : 0, to = Math.min(PV.offset + PV.limit, PV.total);
  const pager = `<span>${fmtInt(from)}–${fmtInt(to)} of ${fmtInt(PV.total)}</span>
    <button class="btn small" data-pg="-1" ${PV.offset <= 0 ? "disabled" : ""}>← Prev</button>
    <button class="btn small" data-pg="1" ${to >= PV.total ? "disabled" : ""}>Next →</button>`;
  $("#pv-pager").innerHTML = pager;
  $("#pv-pager-top").innerHTML = pager;
}

function pvPage(dir) {
  PV.offset = Math.max(0, PV.offset + dir * PV.limit);
  return pvLoad();
}
[$("#pv-pager"), $("#pv-pager-top")].forEach((p) => p.addEventListener("click", (e) => {
  const b = e.target.closest("[data-pg]");
  if (b) { pvPage(+b.dataset.pg); if (p.id === "pv-pager") $("#ds-preview").scrollIntoView({ block: "start" }); }
}));
$("#pv-folder").addEventListener("change", (e) => { PV.folder = e.target.value; PV.offset = 0; pvLoad(); });
$("#pv-class").addEventListener("change", (e) => { PV.cls = e.target.value; PV.offset = 0; pvLoad(); });
let pvSearchTimer;
$("#pv-search").addEventListener("input", (e) => {
  clearTimeout(pvSearchTimer);
  pvSearchTimer = setTimeout(() => { PV.q = e.target.value.trim(); PV.offset = 0; pvLoad(); }, 300);
});
$("#pv-unlabeled").addEventListener("change", (e) => { PV.unlabeled = e.target.checked; PV.offset = 0; pvLoad(); });
$("#pv-boxes").addEventListener("change", (e) => {
  $("#pv-grid").classList.toggle("hide-boxes", !e.target.checked);
  $("#lb-frame").classList.toggle("hide-boxes", !e.target.checked);
});
$("#pv-grid").addEventListener("click", (e) => {
  const t = e.target.closest(".thumb");
  if (t) lbOpen(+t.dataset.i);
});
