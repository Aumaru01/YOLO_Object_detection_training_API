/* Folder details: how a dataset folder was built (dataset_info.json). */
"use strict";

// ---------------------------------------------------------------------------
// Folder details (dataset_info.json + what the folder contains)
// ---------------------------------------------------------------------------
const SPLIT_COLORS = { train: "--series-1", val: "--series-2", test: "--series-3" };
const ROLE_LABEL = { prepared: "Prepared (split) dataset", reindexed: "Re-indexed folder", labeled: "Labeled folder" };
const fmtRatio = (r) => ["train", "val", "test"].map((k) => {
  const t = (r?.[k] ?? 0).toFixed(2).replace(/0$/, "");
  return t.endsWith(".") ? t + "0" : t;
}).join("-");

function detailsHtml(d, { history = false } = {}) {
  let html = `<div class="fd-summary"><b>${esc(ROLE_LABEL[d.role] || d.role)}</b> · ${fmtInt(d.num_images)} images · ${d.num_classes} classes`;
  if (d.role === "prepared") {
    const c = d.split_counts, total = d.num_images || 1;
    const ratio = d.configured_ratio || d.actual_ratio;
    html += `<div>Split train-val-test <b>${fmtRatio(ratio)}</b>${d.configured_ratio ? "" : ` <span class="muted">(measured from the folders)</span>`}`;
    const drift = d.configured_ratio && ["train", "val", "test"].some((k) => Math.abs(d.configured_ratio[k] - d.actual_ratio[k]) >= 0.03);
    if (drift) html += ` · actual now ${fmtRatio(d.actual_ratio)}`;
    html += `</div><div class="fd-ratio" role="img" aria-label="train ${c.train}, val ${c.val}, test ${c.test} images">${
      ["train", "val", "test"].filter((k) => c[k]).map((k) => `<span style="width:${(c[k] / total) * 100}%;background:var(${SPLIT_COLORS[k]})"></span>`).join("")}</div>
      <div class="fd-legend">${["train", "val", "test"].map((k) =>
        `<span><i style="background:var(${SPLIT_COLORS[k]})"></i>${k} ${fmtInt(c[k])} (${Math.round((c[k] / total) * 100)}%)</span>`).join("")}</div>`;
  }
  if (d.sources?.length) {
    const shown = d.sources.slice(0, 8).map((x) => `${esc(x.name)} (${fmtInt(x.images)})`).join(", ");
    html += `<div class="fd-sources">${d.role === "prepared" ? "Split from" : "Merged from"}: ${shown}${d.sources.length > 8 ? ` +${d.sources.length - 8} more` : ""}</div>`;
  }
  const info = d.info || {};
  html += `<div class="fd-sources">${info.updated_at ? `Last updated ${esc(info.updated_at)} via this UI` : "No dataset_info.json yet — details measured from the folder; it is written on the next run"}</div></div>`;
  if (history && d.history?.length) {
    html += `<details style="margin-top:8px"><summary class="muted">Run history (${d.history.length})</summary><div class="table-wrap" style="margin-top:6px;max-height:260px;overflow:auto"><table>
      <thead><tr><th>Time</th><th>Action</th><th>Sources</th><th>Ratio</th><th class="num">Added</th></tr></thead><tbody>${
      d.history.slice().reverse().map((h) => `<tr><td>${esc(h.time)}</td><td>${esc(h.action)}</td><td>${(h.sources || []).map(esc).join("<br>")}</td>
        <td>${h.ratio ? fmtRatio(h.ratio) : "–"}</td>
        <td class="num">${typeof h.added === "object" ? `${fmtInt(h.added.train)} / ${fmtInt(h.added.val)} / ${fmtInt(h.added.test)}` : fmtInt(h.added)}</td></tr>`).join("")}
      </tbody></table></div></details>`;
  }
  return html;
}

async function showDetails(id, el, opts = {}) {
  el.dataset.for = id || "";
  if (!id) { el.innerHTML = ""; return null; }
  el.innerHTML = `<span class="muted small">${spinner("Reading folder details…")}</span>`;
  try {
    const d = await api(`/datasets/details?id=${encodeURIComponent(id)}`);
    if (el.dataset.for !== id) return null;
    el.innerHTML = detailsHtml(d, opts);
    return d;
  } catch (e) {
    if (el.dataset.for === id) el.innerHTML = `<div class="notice bad">${esc(e.message)}</div>`;
    return null;
  }
}
