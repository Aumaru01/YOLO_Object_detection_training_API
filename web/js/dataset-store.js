/* Loading the dataset list and filling the dataset <select>s. */
"use strict";

// ---------------------------------------------------------------------------
// Datasets: loading + shared selects
// ---------------------------------------------------------------------------
async function loadDatasets() {
  const data = await api("/datasets");
  state.datasets = data.datasets;
  state.groups = data.groups;
  state.baseDir = data.base_dir;
  $("#ds-base").textContent = "Scanning " + data.base_dir;
  $("#group-options").innerHTML = data.groups.map((g) => `<option value="${esc(g)}">`).join("");
  renderDatasetList();
  fillDatasetSelects();
}

function groupLabel(g) { return g || "(root folder)"; }

function datasetOptions(filterFn, selected) {
  const groups = new Map();
  for (const d of state.datasets.filter(filterFn)) {
    if (!groups.has(d.group)) groups.set(d.group, []);
    groups.get(d.group).push(d);
  }
  let html = "";
  for (const [g, list] of groups) {
    html += `<optgroup label="${esc(groupLabel(g))}">` + list.map((d) =>
      `<option value="${esc(d.id)}" ${d.id === selected ? "selected" : ""}>${esc(d.name)} — ${fmtInt(d.num_images)} img</option>`
    ).join("") + "</optgroup>";
  }
  return html;
}

function fillDatasetSelects() {
  const keep = (sel) => $(sel).value;
  const lsd = keep("#ls-dataset"), tr = keep("#tr-dataset");
  $("#ls-dataset").innerHTML = datasetOptions(() => true, lsd);
  const trainable = datasetOptions((d) => d.trainable, tr);
  $("#tr-dataset").innerHTML = trainable || `<option value="">No prepared datasets yet — build one on the left</option>`;
  fillPipelineSelects();
}
