/* Test tab: load a model, run it on images. */
"use strict";

// ---------------------------------------------------------------------------
// Tab: Test (1. model path -> 2. load -> 3. images)
// ---------------------------------------------------------------------------
const TS = { model: null, items: [], seq: 0, ready: false, projects: null };

function tsRenderModel() {
  const m = TS.model, el = $("#ts-model");
  $("#ts-unload").hidden = !m;
  const dz = $("#ts-drop");
  dz.setAttribute("aria-disabled", m ? "false" : "true");
  $(".dz-main", dz).textContent = m ? "Drop images here, click to choose, or paste" : "Load a model first";
  $(".muted", dz).textContent = m ? "JPG, PNG, WebP or BMP — several at once is fine" : "Then drop images here, click to choose files, or paste (Ctrl+V)";
  if (!m) { el.className = "status-line"; el.innerHTML = `<span class="muted">No model loaded.</span>`; return; }
  el.className = "status-line";
  el.innerHTML = `<div class="notice good"><b>Loaded:</b> ${esc(m.name)} · ${esc(m.task || "detect")} · ${esc(m.device)} · ${m.num_classes} classes · default imgsz ${m.imgsz}
    <div class="path">${esc(m.path)}</div>
    ${ckptEpochHtml(m.checkpoint, m.name)}
    <div class="muted small">Loaded ${esc(m.loaded_at)} in ${m.load_seconds}s · file modified ${esc(m.modified)}${m.file_size ? " · " + fmtBytes(m.file_size) : ""}</div></div>
    <div class="ts-classmap-head"><b>Label mapping</b> <span class="muted small">(class index – name, ${m.num_classes} classes)</span></div>
    <div class="ts-classmap">${
      m.class_names.map((n, i) => `<div class="ts-cm-row"><span class="swatch" style="background:${classColor(i)}"></span><span class="ts-cm-idx">${i}</span><span class="ts-cm-sep">-</span><span class="ts-cm-name">${esc(n)}</span></div>`).join("")}</div>
    ${m.train_args?.data ? `<div class="muted small" style="margin-top:6px">Trained on: <span class="mono">${esc(m.train_args.data)}</span>${m.train_args.epochs ? ` · ${m.train_args.epochs} epochs` : ""}</div>` : ""}`;
}

async function tsLoadOptions() {
  try {
    const [models, sys] = await Promise.all([api("/models/available"), api("/system/status")]);
    $("#test-model-options").innerHTML = models.models.filter((m) => m.kind !== "pretrained").map((m) =>
      `<option value="${esc(m.value)}">${esc(m.kind === "trained" ? "trained: " + m.label : "local: " + m.label)}</option>`).join("");
    $("#ts-device").innerHTML = sys.gpus.map((g) => `<option value="cuda:${g.index}">cuda:${g.index} · ${esc(g.name)}</option>`).join("") + `<option value="cpu">cpu</option>`;
  } catch { $("#ts-device").innerHTML = `<option>cpu</option><option>cuda:0</option>`; }
}

// ---- project picker: project folder -> its weights file -----------------------
async function tsLoadProjects() {
  try {
    const r = await api("/test/projects");
    TS.projects = r.projects;
  } catch (e) { TS.projects = []; $("#ts-project-hint").textContent = "Could not list projects: " + e.message; }
  const sel = $("#ts-project"), path = $("#ts-path").value.trim();
  sel.innerHTML = `<option value="">— choose a project (or type a path below) —</option>` + TS.projects.map((p, i) =>
    `<option value="${i}" ${p.weights ? "" : "disabled"}>${esc(p.name)}${p.status && p.status !== "finished" ? ` (${esc(p.status)})` : ""}${
      p.weights ? (p.weights_kind === "project" ? "" : " · best.pt") : " · no weights yet"}</option>`).join("");
  const i = TS.projects.findIndex((p) => p.weights && p.weights === path);
  sel.value = i >= 0 ? String(i) : "";
}
/** Pick a project: fill in its weights path. Auto-picks the newest project when no path is set. */
function tsPickProject(i) {
  const p = TS.projects?.[i];
  if (!p?.weights) return;
  $("#ts-project").value = String(i);
  $("#ts-path").value = p.weights;
  $("#ts-project-hint").innerHTML = `Using <span class="mono">${esc(p.weights.replace(p.dir + "/", ""))}</span> in <span class="mono">${esc(p.dir)}</span>`;
}
$("#ts-project").addEventListener("change", (e) => { if (e.target.value !== "") tsPickProject(+e.target.value); });
$("#ts-path").addEventListener("input", () => { $("#ts-project").value = ""; });

$("#ts-load").addEventListener("click", async () => {
  const btn = $("#ts-load"), el = $("#ts-model");
  const path = $("#ts-path").value.trim();
  if (!path) { setStatus(el, "Enter the model path first.", "err"); return; }
  btn.disabled = true;
  setStatus(el, spinner("Loading model…"));
  try {
    const r = await api("/test/load", { json: { path, device: $("#ts-device").value } });
    TS.model = r.model;
    store.set("ts-path", path);
    tsRenderModel();
    toast(`Model loaded: ${r.model.name}`, "ok");
  } catch (e) { TS.model = null; tsRenderModel(); setStatus(el, esc(e.message), "err"); }
  finally { btn.disabled = false; }
});
$("#ts-unload").addEventListener("click", async () => {
  try { await api("/test/unload", { method: "POST" }); } catch (e) { toast(e.message, "err"); }
  TS.model = null; tsRenderModel();
});
$("#ts-path").addEventListener("keydown", (e) => { if (e.key === "Enter") $("#ts-load").click(); });

for (const [id, out, d] of [["#ts-conf", "#ts-conf-v", 2], ["#ts-iou", "#ts-iou-v", 2]]) {
  $(id).addEventListener("input", () => { $(out).textContent = Number($(id).value).toFixed(d); });
}

function tsParams() {
  const q = new URLSearchParams({ conf: $("#ts-conf").value, iou: $("#ts-iou").value });
  if ($("#ts-imgsz").value) q.set("imgsz", $("#ts-imgsz").value);
  return q;
}

function tsDetBoxes(dets) {
  return dets.map((d) => {
    const left = (d.x - d.w / 2) * 100, top = (d.y - d.h / 2) * 100, color = classColor(d.cls);
    return `<div class="box ${top < 7 ? "below" : ""}" style="left:${left}%;top:${top}%;width:${d.w * 100}%;height:${d.h * 100}%;border-color:${color}">
      <span class="tag" style="background:${color}">${esc(d.name)} ${d.conf.toFixed(2)}</span></div>`;
  }).join("");
}

function tsRenderItem(it) {
  let el = $(`#ts-item-${it.id}`);
  if (!el) {
    el = document.createElement("div");
    el.className = "ts-item"; el.id = `ts-item-${it.id}`;
    $("#ts-results").prepend(el);
  }
  const r = it.result;
  const body = it.error ? `<div class="notice bad">${esc(it.error)}</div>`
    : !r ? `<p class="muted">${spinner("Detecting…")}</p>`
    : `<div><b>${r.detections.length}</b> detection${r.detections.length === 1 ? "" : "s"} · ${r.total_ms} ms
        <span class="muted small">(${Object.entries(r.speed_ms).map(([k, v]) => `${k} ${v}`).join(" · ")} ms)</span></div>
       <div class="muted small">${r.width}×${r.height}px · conf ≥ ${r.conf} · IoU ${r.iou} · imgsz ${r.imgsz} · ${esc(r.model)}</div>
       ${r.detections.length ? `<div class="table-wrap"><table><thead><tr><th>Class</th><th class="num">Conf</th><th class="num">Box (x y w h)</th></tr></thead><tbody>${
         r.detections.map((d) => `<tr><td style="white-space:nowrap"><span class="swatch" style="background:${classColor(d.cls)}"></span>${esc(d.name)} <span class="muted">#${d.cls}</span></td>
           <td class="num"><span class="conf-bar"><span style="width:${d.conf * 100}%"></span></span>${d.conf.toFixed(2)}</td>
           <td class="num mono" style="font-size:11px">${[d.x, d.y, d.w, d.h].map((v) => v.toFixed(3)).join(" ")}</td></tr>`).join("")}</tbody></table></div>`
         : `<p class="muted">Nothing detected at this confidence. Try lowering it.</p>`}`;
  el.innerHTML = `
    <div class="ts-img"><div class="imgbox"><img src="${it.url}" alt="${esc(it.name)}">${r ? tsDetBoxes(r.detections) : ""}</div></div>
    <div class="ts-meta"><div class="fn">${esc(it.name)}</div>${body}</div>`;
}

async function tsRun(it) {
  it.result = null; it.error = null;
  tsRenderItem(it);
  try {
    it.result = await api("/test/predict?" + tsParams(), { method: "POST", body: it.blob, headers: { "Content-Type": "application/octet-stream" } });
  } catch (e) { it.error = e.message; }
  tsRenderItem(it);
}

async function tsAddFiles(files) {
  if (!TS.model) { toast("Load a model first.", "err"); return; }
  const imgs = [...files].filter((f) => f.type.startsWith("image/") || /\.(jpe?g|png|webp|bmp)$/i.test(f.name));
  if (!imgs.length) { toast("No image files found.", "err"); return; }
  $("#ts-tools").hidden = false;
  for (const f of imgs) {                       // sequential: the server runs one inference at a time
    const it = { id: ++TS.seq, name: f.name || "pasted image", blob: f, url: URL.createObjectURL(f) };
    TS.items.push(it);
    await tsRun(it);
  }
}

const dz = $("#ts-drop");
dz.addEventListener("click", () => { if (TS.model) $("#ts-file").click(); });
dz.addEventListener("keydown", (e) => { if ((e.key === "Enter" || e.key === " ") && TS.model) { e.preventDefault(); $("#ts-file").click(); } });
$("#ts-file").addEventListener("change", (e) => { tsAddFiles(e.target.files); e.target.value = ""; });
dz.addEventListener("dragover", (e) => { e.preventDefault(); dz.classList.add("over"); });
dz.addEventListener("dragleave", () => dz.classList.remove("over"));
dz.addEventListener("drop", (e) => { e.preventDefault(); dz.classList.remove("over"); tsAddFiles(e.dataTransfer.files); });
document.addEventListener("paste", (e) => {
  if (state.tab !== "test" || !e.clipboardData) return;
  const files = [...e.clipboardData.items].filter((i) => i.kind === "file").map((i) => i.getAsFile()).filter(Boolean);
  if (files.length) { e.preventDefault(); tsAddFiles(files); }
});
$("#ts-rerun").addEventListener("click", async () => { for (const it of TS.items.slice()) await tsRun(it); });
$("#ts-clear").addEventListener("click", () => {
  TS.items.forEach((it) => URL.revokeObjectURL(it.url));
  TS.items = []; $("#ts-results").innerHTML = ""; $("#ts-tools").hidden = true;
});

Tabs.test = {
  async enter() {
    if (!TS.ready) {
      TS.ready = true;
      if (!$("#ts-path").value) $("#ts-path").value = store.get("ts-path");
      await tsLoadOptions();
    }
    try { const r = await api("/test/model"); TS.model = r.model; } catch { /* keep current */ }
    if (TS.model) { $("#ts-path").value = TS.model.path; $("#ts-device").value = TS.model.device; }
    const first = !TS.projects;
    await tsLoadProjects();   // every visit: new runs may have finished
    if (first && !TS.model && $("#ts-project").value === "") {
      // no model loaded and the last path isn't a project's weights: take the newest project
      const i = TS.projects.findIndex((p) => p.weights);
      if (i >= 0) tsPickProject(i);
    }
    if (TS.pendingPath) {  // from Export → "Test in Test tab": prefill, user clicks Load
      $("#ts-path").value = TS.pendingPath; TS.pendingPath = null;
      if (TS.model?.path !== $("#ts-path").value) $("#ts-path").focus();
    }
    tsRenderModel();
  },
};
