/* Label tab: the box editor — draw / select / move / resize boxes, undo, zoom. */
"use strict";

// Boxes are YOLO-normalized {cls, x, y, w, h} (centre + size, 0..1 of the image).
const ED = {
  boxes: [], sel: -1, cls: 0, names: [],
  undo: [], redo: [], dirty: false,
  zoom: 1, natW: 0, natH: 0, loadSeq: 0,
  drag: null,
  onRender: null,   // set by label-tab.js: refresh side panels after every render
};
const ED_MIN_BOX_PX = 4;
const ED_HANDLES = ["nw", "n", "ne", "e", "se", "s", "sw", "w"];
const clamp01 = (v) => Math.min(1, Math.max(0, v));
const edEdges = (b) => ({ x1: b.x - b.w / 2, y1: b.y - b.h / 2, x2: b.x + b.w / 2, y2: b.y + b.h / 2 });
function edFromEdges(cls, x1, y1, x2, y2) {
  const l = clamp01(Math.min(x1, x2)), r = clamp01(Math.max(x1, x2));
  const t = clamp01(Math.min(y1, y2)), b = clamp01(Math.max(y1, y2));
  return { cls, x: (l + r) / 2, y: (t + b) / 2, w: r - l, h: b - t };
}

// ---- state + undo ----------------------------------------------------------
const edSnapshot = () => JSON.stringify(ED.boxes);
function edPushUndo(snap) {
  ED.undo.push(snap);
  if (ED.undo.length > 200) ED.undo.shift();
  ED.redo = [];
  ED.dirty = true;
}
/** Apply an edit to ED.boxes as one undo step. */
function edEdit(fn) {
  const snap = edSnapshot();
  fn();
  if (edSnapshot() !== snap) edPushUndo(snap);
  edRender();
}
function edUndo() {
  if (!ED.undo.length) return;
  ED.redo.push(edSnapshot());
  ED.boxes = JSON.parse(ED.undo.pop());
  ED.sel = -1; ED.dirty = true;
  edRender();
}
function edRedo() {
  if (!ED.redo.length) return;
  ED.undo.push(edSnapshot());
  ED.boxes = JSON.parse(ED.redo.pop());
  ED.sel = -1; ED.dirty = true;
  edRender();
}
function edSetClass(i) {
  if (i < 0 || i >= ED.names.length) return;
  ED.cls = i;
  if (ED.sel >= 0 && ED.boxes[ED.sel]) edEdit(() => { ED.boxes[ED.sel].cls = i; });
  else edRender();
}
function edDeleteSelected() {
  if (ED.sel < 0) return;
  edEdit(() => { ED.boxes.splice(ED.sel, 1); ED.sel = -1; });
}
function edSelect(i) { ED.sel = i; edRender(); }

// ---- rendering ---------------------------------------------------------------
function edRender() {
  $("#lt-boxes").innerHTML = ED.boxes.map((b, i) => {
    const top = (b.y - b.h / 2) * 100, sel = i === ED.sel;
    return `<div class="lt-box ${sel ? "sel" : ""} ${top < 6 ? "below" : ""}" data-i="${i}"
      style="left:${(b.x - b.w / 2) * 100}%;top:${top}%;width:${b.w * 100}%;height:${b.h * 100}%;--c:${classColor(b.cls)}">
      <span class="lt-tag">${esc(ED.names[b.cls] ?? `#${b.cls}`)}</span>${
      sel ? ED_HANDLES.map((h) => `<span class="lt-h lt-h-${h}" data-h="${h}"></span>`).join("") : ""}</div>`;
  }).join("");
  ED.onRender?.();
}

/** Show an image with its boxes (resets undo history and the dirty flag). */
function edOpen(url, boxes, names) {
  const seq = ++ED.loadSeq;
  ED.boxes = boxes.map((b) => ({ cls: b.cls, x: b.x, y: b.y, w: b.w, h: b.h }));
  ED.names = names; ED.sel = -1; ED.undo = []; ED.redo = []; ED.dirty = false; ED.drag = null;
  if (ED.cls >= names.length) ED.cls = 0;
  const img = $("#lt-img");
  $("#lt-empty").hidden = true;
  img.onload = () => {
    if (seq !== ED.loadSeq) return;
    ED.natW = img.naturalWidth; ED.natH = img.naturalHeight;
    $("#lt-canvas").hidden = false;
    edLayout();
  };
  img.onerror = () => { if (seq === ED.loadSeq) setStatus($("#lt-status"), "Could not load this image.", "err"); };
  img.src = url;
  edRender();
}
function edClose(message) {
  ED.loadSeq++; ED.boxes = []; ED.sel = -1; ED.dirty = false; ED.undo = []; ED.redo = [];
  $("#lt-canvas").hidden = true;
  $("#lt-empty").hidden = false;
  $("#lt-empty").textContent = message;
  edRender();
}

// ---- zoom ------------------------------------------------------------------
/** Size the canvas: fit the image in the stage, times ED.zoom. */
function edLayout() {
  if (!ED.natW) return;
  const stage = $("#lt-stage");
  const fit = Math.min((stage.clientWidth - 8) / ED.natW, (stage.clientHeight - 8) / ED.natH);
  const s = fit * ED.zoom;
  const c = $("#lt-canvas");
  c.style.width = `${Math.round(ED.natW * s)}px`;
  c.style.height = `${Math.round(ED.natH * s)}px`;
}
/** Zoom keeping the point under (clientX, clientY) — default the stage centre — in place. */
function edZoom(z, clientX, clientY) {
  const stage = $("#lt-stage"), c = $("#lt-canvas");
  if (c.hidden) return;
  const sr = stage.getBoundingClientRect();
  clientX ??= sr.left + sr.width / 2; clientY ??= sr.top + sr.height / 2;
  const r0 = c.getBoundingClientRect();
  const rx = (clientX - r0.left) / r0.width, ry = (clientY - r0.top) / r0.height;
  ED.zoom = Math.min(16, Math.max(0.25, z));
  edLayout();
  const r1 = c.getBoundingClientRect();
  stage.scrollLeft += r1.left + rx * r1.width - clientX;
  stage.scrollTop += r1.top + ry * r1.height - clientY;
}

// ---- mouse / pen interaction -------------------------------------------------
function edPoint(ev) {
  const r = $("#lt-canvas").getBoundingClientRect();
  return { x: clamp01((ev.clientX - r.left) / r.width), y: clamp01((ev.clientY - r.top) / r.height), r };
}

$("#lt-canvas").addEventListener("pointerdown", (ev) => {
  if (ev.button !== 0) return;
  const p = edPoint(ev), snap = edSnapshot();
  const handle = ev.target.closest("[data-h]"), boxEl = ev.target.closest(".lt-box");
  if (handle && ED.sel >= 0) {
    ED.drag = { mode: "resize", i: ED.sel, h: handle.dataset.h, e0: edEdges(ED.boxes[ED.sel]), snap };
  } else if (boxEl) {
    const i = +boxEl.dataset.i;
    ED.sel = i;
    ED.drag = { mode: "move", i, p0: p, b0: { ...ED.boxes[i] }, snap };
    edRender();
  } else {
    ED.sel = -1;
    ED.drag = { mode: "draw", i: -1, p0: p, snap };
    edRender();
  }
  $("#lt-canvas").setPointerCapture(ev.pointerId);
  ev.preventDefault();
});

$("#lt-canvas").addEventListener("pointermove", (ev) => {
  const d = ED.drag;
  if (!d) return;
  const p = edPoint(ev);
  if (d.mode === "draw") {
    if (d.i < 0) {
      if (Math.abs(p.x - d.p0.x) * p.r.width < ED_MIN_BOX_PX || Math.abs(p.y - d.p0.y) * p.r.height < ED_MIN_BOX_PX) return;
      ED.boxes.push(edFromEdges(ED.cls, d.p0.x, d.p0.y, p.x, p.y));
      d.i = ED.sel = ED.boxes.length - 1;
    } else {
      ED.boxes[d.i] = edFromEdges(ED.boxes[d.i].cls, d.p0.x, d.p0.y, p.x, p.y);
    }
  } else if (d.mode === "move") {
    const b = d.b0;
    ED.boxes[d.i] = {
      ...b,
      x: Math.min(1 - b.w / 2, Math.max(b.w / 2, b.x + p.x - d.p0.x)),
      y: Math.min(1 - b.h / 2, Math.max(b.h / 2, b.y + p.y - d.p0.y)),
    };
  } else {
    const e = { ...d.e0 };
    if (d.h.includes("w")) e.x1 = p.x;
    if (d.h.includes("e")) e.x2 = p.x;
    if (d.h.includes("n")) e.y1 = p.y;
    if (d.h.includes("s")) e.y2 = p.y;
    ED.boxes[d.i] = edFromEdges(ED.boxes[d.i].cls, e.x1, e.y1, e.x2, e.y2);
  }
  edRender();
});

function edEndDrag() {
  const d = ED.drag;
  if (!d) return;
  ED.drag = null;
  const b = ED.boxes[d.i];
  if (b) {
    const r = $("#lt-canvas").getBoundingClientRect();
    if (b.w * r.width < ED_MIN_BOX_PX || b.h * r.height < ED_MIN_BOX_PX) {
      if (d.mode === "resize") ED.boxes[d.i] = edFromEdges(b.cls, d.e0.x1, d.e0.y1, d.e0.x2, d.e0.y2);  // squashed: undo it
      else { ED.boxes.splice(d.i, 1); ED.sel = -1; }
    }
  }
  if (edSnapshot() !== d.snap) edPushUndo(d.snap);
  edRender();
}
$("#lt-canvas").addEventListener("pointerup", edEndDrag);
$("#lt-canvas").addEventListener("pointercancel", edEndDrag);

$("#lt-stage").addEventListener("wheel", (ev) => {
  if (!ev.ctrlKey || $("#lt-canvas").hidden) return;
  ev.preventDefault();
  edZoom(ED.zoom * (ev.deltaY < 0 ? 1.15 : 1 / 1.15), ev.clientX, ev.clientY);
}, { passive: false });
window.addEventListener("resize", () => { if (state.tab === "label") edLayout(); });
