/* Export ONNX tab: convert .pt weights, verify, download. */
"use strict";

// ---------------------------------------------------------------------------
// Tab: Export ONNX
// ---------------------------------------------------------------------------
const EX = { ready: false, info: null, seq: 0 };

function exFileRow(label, f, kind) {
  if (!f) return "";
  return `<div class="ex-file">
    <div><b>${esc(label)}</b> ${f.stale ? `<span class="pill warn" title="Older than the .pt — convert again to update">older than .pt</span>` : ""}</div>
    <div class="mono small">${esc(f.path)}</div>
    <div class="muted small">${fmtBytes(f.size)} · ${esc(f.modified)}</div>
    <div class="btn-row" style="margin-top:4px">
      <a class="btn small" href="/export/download?path=${encodeURIComponent(f.path)}" download>Download${f.is_dir ? " (.zip)" : ""}</a>
      ${kind === "onnx" ? `<button class="btn small" data-ex-test="${esc(f.path)}">Test in Test tab</button>` : ""}
    </div></div>`;
}

function exClassMap(names) {
  if (!names?.length) return "";
  return `<div class="ts-classmap-head"><b>Label mapping</b> <span class="muted small">(${names.length} classes)</span></div>
    <div class="ts-classmap">${names.map((n, i) => `<div class="ts-cm-row"><span class="swatch" style="background:${classColor(i)}"></span><span class="ts-cm-idx">${i}</span><span class="ts-cm-sep">-</span><span class="ts-cm-name">${esc(n)}</span></div>`).join("")}</div>`;
}

async function exInspect() {
  const path = $("#ex-path").value.trim(), el = $("#ex-info"), seq = ++EX.seq;
  EX.info = null;
  if (!path) { setStatus(el, ""); return; }
  setStatus(el, spinner("Reading checkpoint…"));
  try {
    const r = await api("/export/inspect?" + new URLSearchParams({ path }));
    if (seq !== EX.seq) return;
    EX.info = r;
    const m = r.model, ex = r.existing;
    $("#ex-imgsz").placeholder = m.imgsz ? `as trained (${m.imgsz})` : "as trained";
    setStatus(el, `<div class="notice">${esc(m.name)} · ${fmtBytes(m.size)} · modified ${esc(m.modified)}${m.class_names ? ` · ${m.class_names.length} classes` : ""}${m.imgsz ? ` · trained at ${m.imgsz}px` : ""}
      ${ckptEpochHtml(m.checkpoint, m.name)}
      ${m.train_data ? `<div class="muted small">Trained on: <span class="mono">${esc(m.train_data)}</span></div>` : ""}
      ${m.error ? `<div class="muted small">${esc(m.error)}</div>` : ""}</div>
      ${ex.onnx || ex.openvino ? `<div class="muted small" style="margin-top:6px">Already exported next to it (converting again replaces it):</div>${exFileRow("ONNX", ex.onnx, "onnx")}${exFileRow("OpenVINO", ex.openvino, "ov")}` : ""}`);
  } catch (e) { if (seq === EX.seq) setStatus(el, esc(e.message), "err"); }
}

$("#ex-path").addEventListener("change", exInspect);
$("#ex-path").addEventListener("keydown", (e) => { if (e.key === "Enter") exInspect(); });
$("#ex-half").addEventListener("change", () => { if ($("#ex-half").checked) $("#ex-dynamic").checked = false; });
$("#ex-dynamic").addEventListener("change", () => { if ($("#ex-dynamic").checked) $("#ex-half").checked = false; });

$("#ex-go").addEventListener("click", async () => {
  const path = $("#ex-path").value.trim(), st = $("#ex-status"), btn = $("#ex-go");
  if (!path) { setStatus(st, "Enter the .pt path first.", "err"); return; }
  const num = (id) => ($(id).value ? Number($(id).value) : null);
  const body = {
    path, imgsz: num("#ex-imgsz"), batch: num("#ex-batch") || 1, opset: num("#ex-opset"),
    device: $("#ex-device").value, simplify: $("#ex-simplify").checked, dynamic: $("#ex-dynamic").checked,
    half: $("#ex-half").checked, openvino: $("#ex-openvino").checked,
  };
  btn.disabled = true;
  const t0 = Date.now();
  const tick = () => setStatus(st, spinner(`Converting… ${fmtDuration((Date.now() - t0) / 1000)}`));
  tick(); const timer = setInterval(tick, 1000);
  try {
    const r = await api("/export/onnx", { json: body });
    store.set("ex-path", path);
    exRenderResult(r);
    if (r.ok) { setStatus(st, `Done in ${r.seconds}s.`, "ok"); toast("Exported " + r.onnx.name, "ok"); }
    else setStatus(st, "Export failed — see the log on the right.", "err");
    exInspect();
  } catch (e) { setStatus(st, esc(e.message), "err"); }
  finally { clearInterval(timer); btn.disabled = false; }
});

function exRenderResult(r) {
  const el = $("#ex-result");
  const log = `<details ${r.ok ? "" : "open"}><summary class="muted small">Export log</summary><pre class="console ex-log">${esc(r.log || "")}</pre></details>`;
  if (!r.ok) { el.innerHTML = `<div class="notice bad"><b>Export failed:</b> ${esc(r.error)}</div>${log}`; return; }
  const v = r.verify || {}, shp = (x) => `${esc(x.name)} [${x.shape.map((d) => esc(String(d))).join(", ")}] ${esc(x.type.replace(/^tensor\((.*)\)$/, "$1"))}`;
  const o = r.options;
  el.innerHTML = `
    <div class="notice ${v.ok ? "good" : "bad"}"><b>${v.ok ? "Converted and verified" : "Converted, but onnxruntime couldn't run it"}</b> · ${r.seconds}s
      <div class="muted small">imgsz ${o.imgsz || "as trained"} · batch ${o.batch} · ${o.dynamic ? "dynamic" : "static"} · ${o.half ? "FP16" : "FP32"} · ${o.simplify ? "simplified" : "not simplified"}${o.opset ? ` · opset ${o.opset}` : ""} · ${esc(o.device)}</div></div>
    ${exFileRow("ONNX", r.onnx, "onnx")}
    ${r.openvino ? exFileRow("OpenVINO", r.openvino, "ov") : ""}
    ${r.openvino_error ? `<div class="notice bad">OpenVINO export failed: ${esc(r.openvino_error)}</div>` : ""}
    ${v.ok ? `<dl class="kv" style="margin-top:10px">
      <dt>Input</dt><dd>${v.inputs.map(shp).join("<br>")}</dd>
      <dt>Output</dt><dd>${v.outputs.map(shp).join("<br>")}</dd>
      ${v.metadata?.task ? `<dt>Task</dt><dd>${esc(v.metadata.task)}</dd>` : ""}
      ${v.metadata?.stride ? `<dt>Stride</dt><dd>${esc(v.metadata.stride)}</dd>` : ""}
      ${v.metadata?.version ? `<dt>Ultralytics</dt><dd>${esc(v.metadata.version)}</dd>` : ""}
      <dt>CPU test run</dt><dd>${v.cpu_inference_ms} ms (onnxruntime, one image)</dd>
    </dl>${exClassMap(v.class_names)}` : `<div class="err-pre">${esc(v.error || "")}</div>`}
    ${log}`;
}

$("#tab-export").addEventListener("click", (e) => {
  const b = e.target.closest("[data-ex-test]");
  if (!b) return;
  TS.pendingPath = b.dataset.exTest;
  location.hash = "#test";
});

Tabs.export = {
  async enter() {
    if (EX.ready) return;
    EX.ready = true;
    if (!$("#ex-path").value) $("#ex-path").value = store.get("ex-path");
    try {
      const [models, sys] = await Promise.all([api("/models/available"), api("/system/status")]);
      $("#export-model-options").innerHTML = models.models.filter((m) => m.kind !== "pretrained").map((m) =>
        `<option value="${esc(m.value)}">${esc(m.kind === "trained" ? "trained: " + m.label : "local: " + m.label)}</option>`).join("");
      $("#ex-device").innerHTML = `<option value="cpu">cpu</option>` + sys.gpus.map((g) => `<option value="cuda:${g.index}">cuda:${g.index} · ${esc(g.name)}</option>`).join("");
    } catch { $("#ex-device").innerHTML = `<option>cpu</option><option>cuda:0</option>`; }
    if ($("#ex-path").value) exInspect();
  },
};
