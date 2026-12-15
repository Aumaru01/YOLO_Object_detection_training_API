/* Full-size image viewer for the preview grid. */
"use strict";

// ---- Lightbox ---------------------------------------------------------------
function lbOpen(i) {
  PV.lb = i;
  const it = PV.items[i];
  if (!it) return;
  const names = byId(PV.ds)?.class_names || [];
  $("#lb-frame").classList.toggle("hide-boxes", !$("#pv-boxes").checked);
  $("#lb-frame").innerHTML = `<div class="imgbox"><img src="${fileUrl(PV.ds, PV.folder, it.path, false)}" alt="${esc(it.path)}">${boxesHtml(it.boxes, names)}</div>`;
  $("#lb-name").textContent = it.path;
  $("#lb-pos").textContent = `${fmtInt(PV.offset + i + 1)} of ${fmtInt(PV.total)} · ${PV.folder}`;
  $("#lb-boxes").innerHTML = !it.has_label
    ? `<div class="notice warn">No label file for this image.</div>`
    : it.boxes.length === 0 ? `<p class="muted">Label file is empty (background image).</p>`
      : `<ul class="box-list">${it.boxes.map((b) => `<li><span class="swatch" style="background:${classColor(b.cls)}"></span>
          <span>${b.cls} · ${esc(names[b.cls] ?? "unknown")}</span>
          <span class="coords" title="x_center y_center width height (normalized)">${b.x.toFixed(3)} ${b.y.toFixed(3)} ${b.w.toFixed(3)} ${b.h.toFixed(3)}</span></li>`).join("")}</ul>`;
  if (!$("#lightbox").open) $("#lightbox").showModal();
}
async function lbStep(dir) {
  let i = PV.lb + dir;
  if (i < 0) {
    if (PV.offset <= 0) return;
    await pvPage(-1); i = PV.items.length - 1;
  } else if (i >= PV.items.length) {
    if (PV.offset + PV.limit >= PV.total) return;
    await pvPage(1); i = 0;
  }
  lbOpen(i);
}
$("#lb-close").addEventListener("click", () => $("#lightbox").close());
$("#lb-edit").addEventListener("click", () => {
  const it = PV.items[PV.lb];
  if (!it) return;
  $("#lightbox").close();
  go("label", { ds: PV.ds, folder: PV.folder, path: it.path });
});
$("#lb-prev").addEventListener("click", () => lbStep(-1));
$("#lb-next").addEventListener("click", () => lbStep(1));
$("#lightbox").addEventListener("click", (e) => { if (e.target.id === "lightbox") $("#lightbox").close(); });
$("#lightbox").addEventListener("keydown", (e) => {
  if (e.key === "ArrowLeft") { e.preventDefault(); lbStep(-1); }
  else if (e.key === "ArrowRight") { e.preventDefault(); lbStep(1); }
  else if (e.key.toLowerCase() === "b") { $("#pv-boxes").click(); }
});
