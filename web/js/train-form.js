/* Train tab, step 3: training options, augmentation presets, submit. */
"use strict";

function trDatasetInfo() {
  const d = byId($("#tr-dataset").value);
  const el = $("#tr-dataset-info");
  if (!d) { el.innerHTML = ""; return; }
  el.innerHTML = `${d.num_classes} classes · ` + d.folders.map((f) => `${esc(f.key)} ${fmtInt(f.num_images)}`).join(" · ") +
    ` · <a href="#datasets?ds=${encodeURIComponent(d.id)}">details</a>` +
    d.warnings.map((w) => `<div class="notice warn">${esc(w)}</div>`).join("");
}
$("#tr-dataset").addEventListener("change", trDatasetInfo);

const newJobName = () => {
  const p = (n) => String(n).padStart(2, "0");
  const d = new Date();
  return `job_${d.getFullYear()}${p(d.getMonth() + 1)}${p(d.getDate())}_${p(d.getHours())}${p(d.getMinutes())}${p(d.getSeconds())}`;
};

async function trLoadDefaults() {
  if (TR.defaultsLoaded) return;
  TR.defaultsLoaded = true;
  try {
    const [models, sys] = await Promise.all([api("/models/available"), api("/system/status")]);
    $("#model-options").innerHTML = models.models.map((m) =>
      `<option value="${esc(m.value)}">${esc(m.kind === "trained" ? "trained: " + m.label : m.kind === "local" ? "local: " + m.label : "download: " + m.label)}</option>`).join("");
    $("#tr-device").innerHTML = sys.gpus.map((g) => `<option value="cuda:${g.index}">cuda:${g.index} · ${esc(g.name)}</option>`).join("") +
      `<option value="cpu">cpu</option>`;
  } catch (e) {
    $("#tr-device").innerHTML = `<option>cuda:0</option><option>cpu</option>`;
  }
}

// Colour / flip augmentation presets
const AUG_PRESETS = {
  default: { v: { "#tr-hsv-h": 0.015, "#tr-hsv-s": 0.7, "#tr-hsv-v": 0.4, "#tr-fliplr": 0.5 },
    note: "ค่าเริ่มต้นของ Ultralytics: เปลี่ยนเฉดสีน้อยมาก (±1.5%) โมเดลจะจำโลโก้ตามสีที่มีในรูป train เป็นหลัก" },
  multicolor: { v: { "#tr-hsv-h": 0.4, "#tr-hsv-s": 0.7, "#tr-hsv-v": 0.6, "#tr-fliplr": 0 },
    note: "โลโก้ class เดียวกันแต่มีหลายสี / พื้นหลังต่างกัน: สุ่มเปลี่ยนเฉดสีเกือบทั้งวงล้อสี ให้โมเดลจำรูปร่างแทนสี และไม่กลับภาพซ้าย-ขวา (ตัวหนังสือในโลโก้จะไม่กลับด้าน) ควรเพิ่มรูปจริงของแต่ละสีด้วย โดยเฉพาะแบบสีกลับ (โลโก้สว่างบนพื้นเข้ม กับโลโก้เข้มบนพื้นสว่าง) ซึ่งการสุ่มสีสร้างให้ไม่ได้" },
  bycolor: { v: { "#tr-hsv-h": 0, "#tr-hsv-s": 0.3, "#tr-hsv-v": 0.3, "#tr-fliplr": 0 },
    note: "แยก class กันด้วยสีเท่านั้น: ไม่เปลี่ยนเฉดสีเลย เพื่อให้สียังใช้แยก class ได้ (ส่วนใหญ่แม่นกว่าถ้าใช้ class เดียว แล้วค่อยตรวจสีหลัง detect)" },
  custom: { note: "กำหนดค่าเอง" },
};
const AUG_FIELDS = ["#tr-hsv-h", "#tr-hsv-s", "#tr-hsv-v", "#tr-fliplr"];
function applyAugPreset(name, setValues = true) {
  const p = AUG_PRESETS[name] || AUG_PRESETS.default;
  $("#tr-aug-preset").value = name;
  if (setValues && p.v) for (const [id, val] of Object.entries(p.v)) $(id).value = val;
  $("#tr-aug-note").textContent = p.note;
  store.set("tr-aug", JSON.stringify({ preset: name, values: AUG_FIELDS.map((id) => $(id).value) }));
}
$("#tr-aug-preset").addEventListener("change", (e) => applyAugPreset(e.target.value, e.target.value !== "custom"));
AUG_FIELDS.forEach((id) => $(id).addEventListener("input", () => {
  const match = Object.keys(AUG_PRESETS).find((k) => AUG_PRESETS[k].v && AUG_FIELDS.every((f) => Number($(f).value) === AUG_PRESETS[k].v[f]));
  applyAugPreset(match || "custom", false);
}));
(function restoreAug() {
  try {
    const saved = JSON.parse(store.get("tr-aug") || "null");
    if (saved?.values?.length === AUG_FIELDS.length) AUG_FIELDS.forEach((id, i) => ($(id).value = saved.values[i]));
    applyAugPreset(saved?.preset || "default", false);
  } catch { applyAugPreset("default"); }
})();

$("#tr-submit").addEventListener("click", async () => {
  const st = $("#tr-status"), btn = $("#tr-submit");
  try {
    const d = byId($("#tr-dataset").value);
    if (!d) throw new Error("Choose a prepared dataset (build one on the left if needed).");
    const job = $("#tr-job").value.trim();
    if (!/^[A-Za-z0-9_-]+$/.test(job)) throw new Error("Job name may only contain letters, digits, '_' and '-'.");
    const num = (id) => Number($(id).value);
    const training = {
      model: $("#tr-model").value.trim() || "yolov8m.pt",
      epochs: num("#tr-epochs"), img_size: num("#tr-imgsz"), batch_size: num("#tr-batch"), patience: num("#tr-patience"),
      optimizer: $("#tr-optimizer").value, lr0: num("#tr-lr0"), scale: num("#tr-scale"),
      mosaic: num("#tr-mosaic"), mixup: num("#tr-mixup"), copy_paste: num("#tr-copypaste"),
      hsv_h: num("#tr-hsv-h"), hsv_s: num("#tr-hsv-s"), hsv_v: num("#tr-hsv-v"), fliplr: num("#tr-fliplr"),
      plots: $("#tr-plots").checked, cache: $("#tr-cache").checked, device: $("#tr-device").value,
    };
    const q = new URLSearchParams({ job_name: job, dataset_path: d.path });
    const out = $("#tr-output").value.trim();
    if (out) q.set("output_path", out);
    btn.disabled = true;
    setStatus(st, spinner("Validating dataset and queueing…"));
    const r = await api("/train_local_data?" + q, { json: { training } });
    setStatus(st, `Queued <b>${esc(r.job_name)}</b> (position ${r.position}).`, "ok");
    toast(`Job ${r.job_name} queued`, "ok");
    $("#tr-job").value = newJobName();
    go("monitor", { job: r.job_id });
  } catch (e) { setStatus(st, esc(e.message), "err"); }
  finally { btn.disabled = false; }
});

Tabs.train = {
  enter(params) {
    trLoadDefaults();
    if (!$("#tr-job").value) $("#tr-job").value = newJobName();
    const ds = params.get("ds");
    if (ds && byId(ds)?.trainable) $("#tr-dataset").value = ds;
    const sources = params.get("sources");
    if (sources) { sources.split(",").forEach((s) => TR.selectedSources.add(s)); renderSourceChecklist(); }
    $("#tab-train").dataset.ready = "1";
    refreshPipelineDetails();
    trDatasetInfo();
  },
};
