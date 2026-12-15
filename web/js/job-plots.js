/* Monitor tab: result plots (confusion matrix, PR/F1 curves) of a finished job. */
"use strict";

// ---- Result plots (confusion matrix etc.) of a finished job ----------------
const PLOT_SPLIT_LABEL = { val: "Validation split", test: "Test split", train: "End of training (val)" };
const PLOT_LABEL = {
  "confusion_matrix_normalized.png": "Confusion matrix (normalized)", "confusion_matrix.png": "Confusion matrix (counts)",
  "results.png": "Training curves", "BoxPR_curve.png": "PR curve", "BoxF1_curve.png": "F1 curve",
  "BoxP_curve.png": "Precision curve", "BoxR_curve.png": "Recall curve",
};
const PLOTS = { key: null, split: null, name: "confusion_matrix_normalized.png" };

function renderJobPlots(d) {
  const el = $("#jd-plots");
  const plots = d.plots || [];
  const key = d.job_id + "|" + plots.map((p) => p.url).join(",");
  if (key === PLOTS.key && el.innerHTML) return;  // unchanged: don't reload images on every poll
  PLOTS.key = key;
  if (!plots.length) { el.innerHTML = ""; return; }
  const splits = [...new Set(plots.map((p) => p.split))];
  if (!splits.includes(PLOTS.split)) PLOTS.split = splits[0];
  const names = plots.filter((p) => p.split === PLOTS.split).map((p) => p.name);
  if (!names.includes(PLOTS.name)) PLOTS.name = names.includes("confusion_matrix_normalized.png") ? "confusion_matrix_normalized.png" : names[0];
  const cur = plots.find((p) => p.split === PLOTS.split && p.name === PLOTS.name);
  el.innerHTML = `
    <div class="plots-card">
      <div class="plots-head">
        <h3>${esc(PLOT_LABEL[PLOTS.name] || PLOTS.name)}</h3>
        ${splits.length > 1 ? `<div class="seg" role="tablist">${splits.map((s) =>
          `<button type="button" class="seg-btn ${s === PLOTS.split ? "active" : ""}" data-plot-split="${s}">${esc(PLOT_SPLIT_LABEL[s] || s)}</button>`).join("")}</div>` : `<span class="muted small">${esc(PLOT_SPLIT_LABEL[PLOTS.split] || PLOTS.split)}</span>`}
      </div>
      <div class="plot-names">${names.map((n) =>
        `<button type="button" class="btn small ${n === PLOTS.name ? "primary" : ""}" data-plot-name="${esc(n)}">${esc(PLOT_LABEL[n] || n)}</button>`).join("")}</div>
      <a href="${esc(cur.url)}" target="_blank" rel="noopener" title="Open full size"><img class="plot-img" src="${esc(cur.url)}" alt="${esc(PLOT_LABEL[cur.name] || cur.name)} — ${esc(cur.split)}"></a>
      ${PLOTS.name.startsWith("confusion_matrix") ? `<p class="muted small">แถว = class ที่โมเดลทาย, คอลัมน์ = class จริง · เส้นทแยงคือทายถูก · แถว <b>background</b> (ล่างสุด) = โลโก้ที่โมเดลหาไม่เจอ · คอลัมน์ <b>background</b> (ขวาสุด) = ทายว่ามีโลโก้ทั้งที่ไม่มี (false positive) · ช่องนอกเส้นทแยง = สับสนระหว่าง class</p>` : ""}
    </div>`;
}
$("#tab-monitor").addEventListener("click", (e) => {
  const s = e.target.closest("[data-plot-split]"), n = e.target.closest("[data-plot-name]");
  if (!s && !n) return;
  if (s) PLOTS.split = s.dataset.plotSplit;
  if (n) PLOTS.name = n.dataset.plotName;
  PLOTS.key = null;
  if (MON.detail) renderJobPlots(MON.detail);
});
