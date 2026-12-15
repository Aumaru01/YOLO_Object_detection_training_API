/* Label Studio tab: export zip / push to a Label Studio instance. */
"use strict";

// ---------------------------------------------------------------------------
// Tab: Label Studio
// ---------------------------------------------------------------------------
function lsSetDataset(id) {
  const d = byId(id);
  if (!d) return;
  $("#ls-dataset").value = id;
  $("#ls-folders").innerHTML = d.folders.filter((f) => !f.key.includes("/")).map((f) =>
    `<label class="check"><input type="checkbox" value="${esc(f.key)}" checked> ${esc(f.key)} <span class="muted">(${fmtInt(f.num_images)})</span></label>`).join("");
  $("#ls-title").value = d.name.slice(0, 50);
  $("#ls-storage").placeholder = d.folders[0]?.path || d.path;
}
function lsMode() { return $('input[name="ls-mode"]:checked').value; }
$$('input[name="ls-mode"]').forEach((r) => r.addEventListener("change", () => {
  $$("[data-mode]").forEach((el) => (el.hidden = el.dataset.mode !== lsMode()));
}));
$("#ls-dataset").addEventListener("change", (e) => lsSetDataset(e.target.value));
function lsBody() {
  const folders = $$("#ls-folders input:checked").map((i) => i.value);
  if (!folders.length) throw new Error("Select at least one folder.");
  const body = {
    id: $("#ls-dataset").value,
    folders,
    mode: lsMode(),
    as_predictions: $('input[name="ls-as"]:checked').value === "predictions",
    include_unlabeled: $("#ls-unlabeled").checked,
  };
  if (body.mode === "url") body.api_base_url = $("#ls-base").value.trim() || location.origin;
  else {
    body.document_root = $("#ls-docroot").value.trim();
    if (!body.document_root) throw new Error("Enter Label Studio's LOCAL_FILES_DOCUMENT_ROOT.");
  }
  store.set("ls-base", $("#ls-base").value.trim());
  store.set("ls-docroot", $("#ls-docroot").value.trim());
  return body;
}
$("#ls-download").addEventListener("click", async () => {
  const st = $("#ls-download-status"), btn = $("#ls-download");
  try {
    const body = lsBody();
    btn.disabled = true;
    setStatus(st, spinner("Building tasks (reads every image's size)…"));
    const res = await api("/datasets/labelstudio/export", { json: body, raw: true });
    const blob = await res.blob();
    const name = (res.headers.get("content-disposition") || "").match(/filename="([^"]+)"/)?.[1] || "labelstudio_export.zip";
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob); a.download = name;
    document.body.appendChild(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(a.href), 10000);
    setStatus(st, `Downloaded ${esc(name)} — ${fmtInt(res.headers.get("x-task-count"))} tasks.`, "ok");
  } catch (e) { setStatus(st, esc(e.message), "err"); }
  finally { btn.disabled = false; }
});
$("#ls-push").addEventListener("click", async () => {
  const st = $("#ls-push-status"), btn = $("#ls-push");
  try {
    const body = lsBody();
    body.ls_url = $("#ls-url").value.trim();
    body.token = $("#ls-token").value.trim();
    body.title = $("#ls-title").value.trim();
    if (!body.ls_url || !body.token || !body.title) throw new Error("Label Studio URL, API token and project title are required.");
    if (body.mode === "local_files") body.storage_path = $("#ls-storage").value.trim() || $("#ls-storage").placeholder;
    store.set("ls-url", body.ls_url);
    btn.disabled = true;
    setStatus(st, spinner("Creating project and importing tasks…"));
    const r = await api("/datasets/labelstudio/push", { json: body });
    const frag = document.createElement("div");
    frag.innerHTML = `Imported ${fmtInt(r.tasks)} tasks into <a href="${esc(r.project_url)}" target="_blank" rel="noopener">project #${esc(r.project_id)}</a>.` +
      (r.warnings || []).map((w) => `<div class="notice warn">${esc(w)}</div>`).join("");
    setStatus(st, frag, "ok");
  } catch (e) { setStatus(st, esc(e.message), "err"); }
  finally { btn.disabled = false; }
});

Tabs.labelstudio = {
  enter(params) {
    if (!$("#ls-base").value) $("#ls-base").value = store.get("ls-base") || location.origin;
    if (!$("#ls-docroot").value) $("#ls-docroot").value = store.get("ls-docroot") || state.baseDir;
    if (!$("#ls-url").value) $("#ls-url").value = store.get("ls-url");
    const id = params.get("ds") || $("#ls-dataset").value || DS.selected;
    if (id) lsSetDataset(id);
  },
};
