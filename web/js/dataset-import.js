/* Datasets tab: import dialog (zip upload or server folder). */
"use strict";

// ---- Import dialog ---------------------------------------------------------
const Imp = { src: "zip" };
$("#ds-import-open").addEventListener("click", () => {
  setStatus($("#imp-status"), "");
  $("#imp-progress").hidden = true;
  $("#imp-go").disabled = false;
  $("#import-dialog").showModal();
});
$("#imp-cancel").addEventListener("click", () => $("#import-dialog").close());
$$(".seg-btn").forEach((b) => b.addEventListener("click", () => {
  Imp.src = b.dataset.src;
  $$(".seg-btn").forEach((x) => x.classList.toggle("active", x === b));
  $$("[data-src-panel]").forEach((p) => (p.hidden = p.dataset.srcPanel !== Imp.src));
}));
const suggestName = (s) => s.replace(/\.zip$/i, "").replace(/[^A-Za-z0-9_.-]+/g, "_").replace(/^[^A-Za-z0-9]+/, "").slice(0, 80);
$("#imp-file").addEventListener("change", (e) => {
  const f = e.target.files[0];
  if (f && !$("#imp-name").value) $("#imp-name").value = suggestName(f.name);
});
$("#imp-path").addEventListener("change", (e) => {
  const last = e.target.value.replace(/\/+$/, "").split("/").pop();
  if (last && !$("#imp-name").value) $("#imp-name").value = suggestName(last);
});
$("#imp-go").addEventListener("click", async () => {
  const name = $("#imp-name").value.trim();
  const group = $("#imp-group").value.trim();
  const status = $("#imp-status");
  if (!name) { setStatus(status, "Enter a dataset name.", "err"); return; }
  const btn = $("#imp-go");
  btn.disabled = true;
  try {
    let result;
    if (Imp.src === "zip") {
      const file = $("#imp-file").files[0];
      if (!file) throw new Error("Choose a zip file.");
      const bar = $("#imp-progress");
      bar.hidden = false; bar.value = 0;
      result = await new Promise((resolve, reject) => {
        const xhr = new XMLHttpRequest();
        xhr.open("POST", `/datasets/import/upload?name=${encodeURIComponent(name)}&group=${encodeURIComponent(group)}`);
        xhr.setRequestHeader("Content-Type", "application/zip");
        xhr.upload.onprogress = (e) => {
          if (e.lengthComputable) bar.value = (e.loaded / e.total) * 100;
          setStatus(status, e.loaded < e.total ? spinner(`Uploading… ${fmtBytes(e.loaded)} / ${fmtBytes(e.total)}`) : spinner("Extracting…"));
        };
        xhr.onload = () => {
          let body = {};
          try { body = JSON.parse(xhr.responseText); } catch { /* ignore */ }
          if (xhr.status >= 200 && xhr.status < 300) resolve(body);
          else reject(new Error(typeof body.detail === "string" ? body.detail : `Upload failed (${xhr.status})`));
        };
        xhr.onerror = () => reject(new Error("Network error during upload."));
        xhr.send(file);
      });
    } else {
      const source = $("#imp-path").value.trim();
      if (!source) throw new Error("Enter the folder path on the server.");
      setStatus(status, spinner("Importing…"));
      const mode = $('input[name="imp-mode"]:checked').value;
      result = await api("/datasets/import/folder", { json: { source_path: source, name, group, mode } });
    }
    $("#import-dialog").close();
    $("#imp-name").value = ""; $("#imp-file").value = ""; $("#imp-path").value = "";
    toast(`Imported ${result.datasets.length} dataset(s) into ${result.id}`, "ok");
    await loadDatasets();
    go("datasets", { ds: result.datasets[0]?.id || result.id });
  } catch (e) {
    setStatus(status, esc(e.message), "err");
  } finally {
    btn.disabled = false;
  }
});
