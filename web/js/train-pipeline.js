/* Train tab, steps 1-2: re-index labeled folders and split into a prepared dataset. */
"use strict";

// ---------------------------------------------------------------------------
// Tab: Train
// ---------------------------------------------------------------------------
const TR = { selectedSources: new Set(), defaultsLoaded: false };

// Sensible defaults for the 1.labeled -> 2.re_index_label -> 3.preprocessed layout.
const looksReindex = (d) => d.kind === "flat" && /re_?index/i.test(d.id);
const looksLabeledGroup = (d) => d.kind === "flat" && !looksReindex(d);

function fillPipelineSelects() {
  const flat = (d) => d.kind === "flat";
  const pick = (sel, fallback) => { const v = $(sel).value; return v && byId(v) ? v : fallback; };
  const riDefault = pick("#ri-existing", state.datasets.find(looksReindex)?.id);
  $("#ri-existing").innerHTML = datasetOptions(flat, riDefault) || `<option value="">No flat folders yet — create a new one</option>`;
  const spSource = pick("#sp-source", $("#ri-existing").value || state.datasets.find(looksReindex)?.id);
  $("#sp-source").innerHTML = datasetOptions(flat, spSource) || `<option value="">No flat folders</option>`;
  const spTarget = pick("#sp-existing", state.datasets.find((d) => d.preprocess_target)?.id);
  $("#sp-existing").innerHTML = datasetOptions((d) => d.preprocess_target, spTarget) ||
    `<option value="">None built by splitting yet — create a new one</option>`;
  if (!state.datasets.some((d) => d.preprocess_target)) { $('input[name="sp-target"][value="new"]').click(); }
  renderSourceChecklist();
  refreshPipelineDetails();
}

function refreshPipelineDetails() {
  if (state.tab !== "train") return;
  showDetails($("#ri-existing").value, $("#ri-details"));
  showDetails($("#sp-source").value, $("#sp-source-details"));
  spTargetDetails();
}

async function spTargetDetails() {
  const id = $('input[name="sp-target"]:checked').value === "existing" ? $("#sp-existing").value : "";
  const d = await showDetails(id, $("#sp-details"));
  const note = $("#sp-ratio-note");
  if (!d || d.role !== "prepared") {
    if (!id) note.textContent = "Ratios apply to the newly added images only.";
    return;
  }
  const r = d.configured_ratio || d.actual_ratio;
  if (TR.ratioFor !== id) {          // fill once per chosen target; later edits are the user's
    TR.ratioFor = id;
    $("#sp-val").value = r.val;
    $("#sp-test").value = r.test;
  }
  note.innerHTML = `Filled from <b>${esc(id)}</b>'s split (train-val-test ${fmtRatio(r)}) so new images are split the same way. Ratios apply to newly added images only.`;
}

function renderSourceChecklist() {
  const f = $("#ri-filter").value.trim().toLowerCase();
  const target = $('input[name="ri-target"]:checked').value === "existing" ? $("#ri-existing").value : null;
  const list = state.datasets.filter((d) => d.kind === "flat" && d.id !== target && (!f || d.id.toLowerCase().includes(f)));
  let html = "", last = null;
  for (const d of list) {
    if (d.group !== last) { html += `<div class="group-label">${esc(groupLabel(d.group))}</div>`; last = d.group; }
    html += `<label class="check"><input type="checkbox" value="${esc(d.id)}" ${TR.selectedSources.has(d.id) ? "checked" : ""}>
      <span>${esc(d.name)}</span><span class="meta">${fmtInt(d.num_images)} img · ${d.num_classes} cls</span></label>`;
  }
  $("#ri-sources").innerHTML = html || `<p class="muted small">No labeled folders (images/ + labels/) found.</p>`;
  $("#ri-count").textContent = TR.selectedSources.size ? `${TR.selectedSources.size} selected` : "";
}
$("#ri-filter").addEventListener("input", renderSourceChecklist);
$("#ri-existing").addEventListener("change", () => {
  TR.selectedSources.delete($("#ri-existing").value);
  renderSourceChecklist();
  showDetails($("#ri-existing").value, $("#ri-details"));
});
$("#sp-source").addEventListener("change", () => showDetails($("#sp-source").value, $("#sp-source-details")));
$("#sp-existing").addEventListener("change", spTargetDetails);
$("#ri-sources").addEventListener("change", (e) => {
  if (e.target.type !== "checkbox") return;
  if (e.target.checked) TR.selectedSources.add(e.target.value); else TR.selectedSources.delete(e.target.value);
  $("#ri-count").textContent = TR.selectedSources.size ? `${TR.selectedSources.size} selected` : "";
});
for (const [name, attr] of [["ri-target", "riTarget"], ["sp-target", "spTarget"]]) {
  $$(`input[name="${name}"]`).forEach((r) => r.addEventListener("change", () => {
    const v = $(`input[name="${name}"]:checked`).value;
    $$(`[data-${name}]`).forEach((el) => (el.hidden = el.dataset[attr] !== v));
    if (name === "ri-target") renderSourceChecklist();
    if (name === "sp-target") spTargetDetails();
  }));
}

$("#ri-run").addEventListener("click", async () => {
  const st = $("#ri-status"), btn = $("#ri-run");
  try {
    if (!TR.selectedSources.size) throw new Error("Select at least one labeled folder.");
    const body = { sources: [...TR.selectedSources] };
    if ($('input[name="ri-target"]:checked').value === "existing") {
      body.output_id = $("#ri-existing").value;
      if (!body.output_id) throw new Error("Choose the re-index folder, or create a new one.");
      body.sources = body.sources.filter((s) => s !== body.output_id);
    } else {
      body.output_name = $("#ri-name").value.trim();
      body.output_group = $("#ri-group").value.trim();
      if (!body.output_name) throw new Error("Enter a name for the new folder.");
    }
    btn.disabled = true;
    setStatus(st, spinner("Copying images and remapping labels…"));
    const r = await api("/datasets/reindex", { json: body });
    const rows = r.sources.map((x) => `<tr><td>${esc(x.source)}</td><td class="num">${fmtInt(x.added)}</td><td class="num">${fmtInt(x.already_merged)}</td><td class="num">${fmtInt(x.no_label)}</td></tr>`).join("");
    setStatus(st, `<div class="notice good"><b>${esc(r.id)}</b>: added ${fmtInt(r.added)} images · now ${r.class_names.length} classes` +
      (r.new_classes.length ? `<br>New classes appended: ${r.new_classes.map(esc).join(", ")}` : "") + `</div>
      <div class="table-wrap"><table><thead><tr><th>Source</th><th class="num">Added</th><th class="num">Already merged</th><th class="num">No label</th></tr></thead><tbody>${rows}</tbody></table></div>`);
    TR.selectedSources.clear();
    await loadDatasets();
    $("#ri-existing").value = r.id;
    $("#sp-source").value = r.id;
    renderSourceChecklist();
  } catch (e) { setStatus(st, esc(e.message), "err"); }
  finally { btn.disabled = false; }
});

async function runSplit(extra = {}) {
  const st = $("#sp-status"), btn = $("#sp-run");
  const source = $("#sp-source").value;
  const body = { sources: [source], val_ratio: +$("#sp-val").value || 0, test_ratio: +$("#sp-test").value || 0, ...extra };
  try {
    if (!source) throw new Error("Choose the re-indexed folder to split.");
    if ($('input[name="sp-target"]:checked').value === "existing") {
      body.output_id = $("#sp-existing").value;
      if (!body.output_id) throw new Error("Choose a prepared dataset, or create a new one.");
    } else {
      body.output_name = $("#sp-name").value.trim();
      body.output_group = $("#sp-group").value.trim();
      if (!body.output_name) throw new Error("Enter a name for the new dataset.");
    }
    btn.disabled = true;
    setStatus(st, spinner("Splitting…"));
    const r = await api("/datasets/preprocess", { json: body });
    const a = r.added;
    setStatus(st, `<div class="notice good"><b>${esc(r.id)}</b>: added ${fmtInt(a.train)} train / ${fmtInt(a.val)} val / ${fmtInt(a.test)} test images. Now ${r.num_classes} classes.` +
      (a.new_classes.length ? `<br>New classes: ${a.new_classes.map(esc).join(", ")}` : "") +
      (a.skipped_no_label.length ? `<br>${a.skipped_no_label.length} image(s) skipped (no label file).` : "") +
      (a.train + a.val + a.test === 0 ? `<br>No new images — everything was already split.` : "") + `</div>`);
    await loadDatasets();
    $("#tr-dataset").value = r.id;
    trDatasetInfo();
  } catch (e) {
    if (e.detail?.code === "stale_state") {
      const box = document.createElement("div");
      box.className = "notice warn";
      box.innerHTML = `${esc(e.message)}<br><button class="btn small">Repoint ${fmtInt(e.detail.count)} records to ${esc(source)}, then split</button>
        <span class="muted small">(a backup of the records file is kept)</span>`;
      $("button", box).addEventListener("click", async (ev) => {
        ev.target.disabled = true;
        try {
          const r = await api("/datasets/repoint-state", { json: { target_id: body.output_id, source_id: source } });
          toast(`Repointed ${r.repointed} records`, "ok");
          runSplit();
        } catch (err) { setStatus(st, esc(err.message), "err"); }
      });
      setStatus(st, box);
    } else setStatus(st, esc(e.message), "err");
  } finally { btn.disabled = false; }
}
$("#sp-run").addEventListener("click", () => runSplit());
