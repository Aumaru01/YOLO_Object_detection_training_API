/* Monitor tab: job list, progress, charts, live log, system status. */
"use strict";

// ---------------------------------------------------------------------------
// Tab: Monitor
// ---------------------------------------------------------------------------
const MON = { jobs: [], selected: null, detail: null, log: "", logOffset: -1, histLen: -1, timer: null, sysTimer: null, autoscroll: true, renderedFor: null };

const STATUS_LABEL = { queued: "Queued", started: "Running", finished: "Finished", failed: "Failed", canceled: "Canceled" };
const STAGE_LABEL = {
  starting: "Starting worker", downloading: "Downloading dataset", loading: "Loading model", preparing: "Preparing data",
  training: "Training", validating: "Validating", trained: "Training done", evaluating: "Final evaluation", finished: "Complete",
};

async function monRefreshQueue() {
  try {
    const q = await api("/queue");
    MON.jobs = q.jobs.sort((a, b) => (parseTime(b.created_at) || 0) - (parseTime(a.created_at) || 0));
    const active = q.started + q.queued;
    const badge = $("#queue-badge");
    badge.hidden = !active;
    badge.textContent = active;
    badge.title = `${q.started} running, ${q.queued} queued`;
    $("#queue-summary").textContent = `${q.started} running · ${q.queued} queued`;
    if (state.tab === "monitor") monRenderList();
  } catch { /* API unreachable; retry next tick */ }
}

function monRenderList() {
  $("#job-list").innerHTML = MON.jobs.map((j) => `
    <button class="job-item ${j.job_id === MON.selected ? "active" : ""}" data-id="${esc(j.job_id)}">
      <div class="jn">${esc(j.job_name || j.job_id)}</div>
      <div class="jm"><span class="status ${j.status}">${STATUS_LABEL[j.status] || j.status}</span><span>${fmtTime(j.created_at)}</span></div>
    </button>`).join("") || `<p class="muted small">No jobs yet.</p>`;
}
$("#job-list").addEventListener("click", (e) => {
  const b = e.target.closest(".job-item");
  if (b) go("monitor", { job: b.dataset.id });
});

function monSelect(id) {
  if (MON.selected === id) return;
  MON.selected = id; MON.detail = null; MON.log = ""; MON.logOffset = -1; MON.histLen = -1; MON.renderedFor = null;
  monRenderList();
  $("#job-detail").innerHTML = `<p class="muted">${spinner("Loading job…")}</p>`;
  monTick();
}

function cleanLog(raw) {
  return raw.replace(/\x1b\[[0-9;?]*[A-Za-z]/g, "").split("\n").map((line) => {
    if (!line.includes("\r")) return line;
    const parts = line.split("\r").filter((p) => p.length);
    return parts.length ? parts[parts.length - 1] : "";
  }).join("\n");
}

async function monTick() {
  const id = MON.selected;
  if (!id) return;
  try {
    const d = await api(`/jobs/${encodeURIComponent(id)}/monitor`);
    if (MON.selected !== id) return;
    MON.detail = d;
    monRenderDetail();
    if (d.log_size > MON.logOffset || MON.logOffset < 0) {
      const r = await api(`/jobs/${encodeURIComponent(id)}/logs?offset=${MON.logOffset}&max_bytes=400000`);
      if (MON.selected !== id) return;
      if (MON.logOffset < 0 && r.offset > 0) MON.log = `… (showing the last ${fmtBytes(r.next_offset - r.offset)}; earlier output in logs/jobs/${id}/train.log)\n`;
      MON.log += r.text;
      if (MON.log.length > 1_500_000) MON.log = MON.log.slice(-1_200_000);
      MON.logOffset = r.next_offset;
      monRenderLog();
    }
  } catch (e) {
    if (MON.selected === id && !MON.detail) $("#job-detail").innerHTML = `<div class="notice bad">${esc(e.message)}</div>`;
  }
}

function monRenderLog() {
  const pre = $("#job-log");
  if (!pre) return;
  const text = cleanLog(MON.log);
  const nearBottom = pre.scrollHeight - pre.scrollTop - pre.clientHeight < 40;
  pre.textContent = text || "(no output yet)";
  if (MON.autoscroll && (nearBottom || pre.dataset.init !== "1")) pre.scrollTop = pre.scrollHeight;
  pre.dataset.init = "1";
}

function monSkeleton(d) {
  $("#job-detail").innerHTML = `
    <div class="card">
      <div class="detail-head">
        <div class="grow"><h1 id="jd-name"></h1><div class="path" id="jd-dataset"></div></div>
        <span id="jd-status"></span>
        <button class="btn danger" id="jd-cancel" hidden>Cancel job</button>
        <button class="btn danger" id="jd-delete" title="Delete this run's folder (weights, plots) and its logs">Delete project</button>
      </div>
      <div id="jd-notice"></div>
      <div class="tiles" id="jd-tiles"></div>
      <div id="jd-progress"></div>
      <div class="losses" id="jd-losses"></div>
      <div class="charts">
        <div class="chart-card"><div class="chart-title">Training loss</div><div class="legend" id="lg-loss"></div><div class="chart" id="ch-loss"></div></div>
        <div class="chart-card"><div class="chart-title">Validation mAP</div><div class="legend" id="lg-map"></div><div class="chart" id="ch-map"></div></div>
      </div>
      <details id="jd-table"><summary class="muted">Epoch table</summary><div class="table-wrap" style="max-height:320px;overflow:auto;margin-top:8px"></div></details>
      <div id="jd-result"></div>
      <div id="jd-plots"></div>
      <div class="console-head">
        <h3>Worker output</h3>
        <label class="check"><input type="checkbox" id="jd-autoscroll" ${MON.autoscroll ? "checked" : ""}> Follow</label>
        <button class="btn small" id="jd-fulllog">Load full log</button>
      </div>
      <pre class="console" id="job-log">(loading…)</pre>
      <details style="margin-top:14px"><summary class="muted">Job configuration</summary><dl class="kv" id="jd-config" style="margin-top:8px"></dl></details>
    </div>`;
  $("#jd-cancel").addEventListener("click", async () => {
    const btn = $("#jd-cancel");
    if (btn.dataset.confirm !== "1") { btn.dataset.confirm = "1"; btn.textContent = "Click again to cancel"; setTimeout(() => { btn.dataset.confirm = ""; btn.textContent = "Cancel job"; }, 4000); return; }
    btn.disabled = true;
    try { const r = await api(`/jobs/${encodeURIComponent(d.job_id)}`, { method: "DELETE" }); toast(r.message, "ok"); monTick(); monRefreshQueue(); }
    catch (e) { toast(e.message, "err"); btn.disabled = false; }
  });
  $("#jd-delete").addEventListener("click", () => monDeleteProject(d.job_id));
  $("#jd-autoscroll").addEventListener("change", (e) => { MON.autoscroll = e.target.checked; });
  $("#jd-fulllog").addEventListener("click", async () => {
    try {
      const r = await api(`/jobs/${encodeURIComponent(d.job_id)}/logs?offset=0&max_bytes=5000000`);
      MON.log = (r.next_offset < r.size ? "… (first 5 MB only)\n" : "") + r.text;
      MON.logOffset = r.next_offset;
      $("#job-log").dataset.init = "";
      monRenderLog();
    } catch (e) { toast(e.message, "err"); }
  });
  for (const [id, series] of [["#lg-loss", LOSS_SERIES], ["#lg-map", MAP_SERIES]]) {
    $(id).innerHTML = series.map((s) => `<span><i style="background:var(${s.color})"></i>${esc(s.label)}</span>`).join("");
  }
}

async function monDeleteProject(id) {
  const d = MON.detail?.job_id === id ? MON.detail : { job_id: id, job_name: id, status: "" };
  const active = d.status === "queued" || d.status === "started";
  const name = d.job_name || id;
  if (!confirm(`Delete project "${name}"?\n\n` +
    (active ? `The job is ${STATUS_LABEL[d.status].toLowerCase()} — it will be canceled first.\n\n` : "") +
    `This removes its output folder (weights incl. ${name}.pt / best.pt, plots) and its training log.\nThe dataset is not touched. This cannot be undone.`)) return;
  const btn = $("#jd-delete");
  if (btn) { btn.disabled = true; btn.innerHTML = spinner("Deleting…"); }
  try {
    const r = await api(`/jobs/${encodeURIComponent(id)}/project?cancel=${active}`, { method: "DELETE" });
    toast(`Deleted project ${name}` + (r.removed.length ? "" : " (no files were left)"), "ok");
    MON.selected = null; MON.detail = null; MON.renderedFor = null;
    $("#job-detail").innerHTML = `<div class="empty">Project deleted. Select another job.</div>`;
    await monRefreshQueue();
    monRenderList();
    if (location.hash.includes("job=")) go("monitor");
    TS.projects = null;   // Test tab: re-list projects next time
  } catch (e) {
    toast(e.message, "err");
    if (btn) { btn.disabled = false; btn.textContent = "Delete project"; }
  }
}

const LOSS_SERIES = [
  { key: "train/box_loss", label: "box", color: "--series-1" },
  { key: "train/cls_loss", label: "cls", color: "--series-2" },
  { key: "train/dfl_loss", label: "dfl", color: "--series-3" },
];
const MAP_SERIES = [
  { key: "metrics/mAP50(B)", label: "mAP50", color: "--series-1" },
  { key: "metrics/mAP50-95(B)", label: "mAP50-95", color: "--series-2" },
];

function monRenderDetail() {
  const d = MON.detail;
  if (MON.renderedFor !== d.job_id) { monSkeleton(d); MON.renderedFor = d.job_id; }
  const p = d.progress || {};
  const hist = p.history || [];
  const running = d.status === "started";

  $("#jd-name").textContent = d.job_name || d.job_id;
  $("#jd-dataset").textContent = d.dataset_path ? "dataset: " + d.dataset_path : d.source === "roboflow" ? "dataset: Roboflow download" : "";
  $("#jd-status").innerHTML = `<span class="status ${d.status}">${STATUS_LABEL[d.status] || d.status}</span>`;
  $("#jd-cancel").hidden = !(d.status === "queued" || d.status === "started");

  // Notices
  let notice = "";
  if (d.status === "queued") notice = `<div class="notice">Waiting in queue${d.position ? ` — position ${d.position}` : ""}. Jobs run one at a time.</div>`;
  if (d.status === "failed" && d.error) notice = `<div class="notice bad"><b>Job failed.</b><pre class="err-pre">${esc(d.error.trim().split("\n").slice(-25).join("\n"))}</pre></div>`;
  if (d.status === "canceled") notice = `<div class="notice warn">Job was canceled.</div>`;
  $("#jd-notice").innerHTML = notice;

  // Tiles
  const started = parseTime(d.started_at), ended = parseTime(d.ended_at);
  const elapsed = started ? ((ended || new Date()) - started) / 1000 : null;
  const last = hist[hist.length - 1];
  let eta = null;
  if (running && p.train_started_at && last && p.epochs) {
    const perEpoch = (last.time - p.train_started_at) / hist.length;
    eta = perEpoch * (p.epochs - hist.length) - (Date.now() / 1000 - last.time);
  }
  const bestByMap = hist.reduce((b, h) => (h["metrics/mAP50-95(B)"] ?? -1) > (b?.["metrics/mAP50-95(B)"] ?? -1) ? h : b, null);
  const best = (p.best_epoch != null && hist.find((h) => h.epoch === p.best_epoch)) || bestByMap;
  const stage = running || d.status === "finished" ? (STAGE_LABEL[p.stage] || p.stage || "Starting") : (STATUS_LABEL[d.status] || d.status);
  const proc = d.process || {};
  $("#jd-tiles").innerHTML = [
    ["Stage", stage, true],
    ["Epoch", p.epochs ? `${p.epoch || 0} / ${p.epochs}` : "–"],
    ["Elapsed", fmtDuration(elapsed)],
    ["ETA (max)", running ? fmtDuration(eta) : "–"],
    ["best.pt = epoch", best ? `${best.epoch}` : "–", false, best ? `of ${hist.length} run${p.epochs && hist.length < p.epochs && !running ? ` (early stop, ${p.epochs} planned)` : ""}` : ""],
    ["Best mAP50-95", best ? `${fmtPct(best["metrics/mAP50-95(B)"])}` : "–", false, best ? `mAP50 ${fmtPct(best["metrics/mAP50(B)"])}` : ""],
    ...(p.final_val ? [["best.pt mAP50 / 50-95", `${fmtPct(p.final_val["metrics/mAP50(B)"])} / ${fmtPct(p.final_val["metrics/mAP50-95(B)"])}`, true, "final validation"]] : []),
    ["Precision / Recall", last ? `${fmtPct(last["metrics/precision(B)"], 0)} / ${fmtPct(last["metrics/recall(B)"], 0)}` : "–", true],
    ["Process", proc.pid ? `PID ${proc.pid}` : "–", true, proc.alive ? "alive" : proc.exitcode != null ? `exit code ${proc.exitcode}` : ""],
  ].map(([k, v, sm, sub]) => `<div class="tile"><div class="k">${k}</div><div class="v ${sm ? "sm" : ""}">${esc(v)}</div>${sub ? `<div class="k">${esc(sub)}</div>` : ""}</div>`).join("");

  // Progress bars
  let prog = "";
  if (p.epochs) {
    const done = Math.min(hist.length, p.epochs);
    const frac = Math.min(1, (done + (p.stage === "training" && p.batches ? (p.batch || 0) / p.batches : 0)) / p.epochs);
    prog += `<div class="progress-block"><div class="progress-label"><span>Overall · ${done} of ${p.epochs} epochs complete${p.stage_detail ? " · " + esc(p.stage_detail) : ""}</span><span>${(frac * 100).toFixed(1)}%</span></div>
      <div class="progress"><span style="width:${frac * 100}%"></span></div></div>`;
    if (running && p.batches && (p.stage === "training" || p.stage === "validating")) {
      const bf = Math.min(1, (p.batch || 0) / p.batches);
      prog += `<div class="progress-block"><div class="progress-label"><span>Epoch ${p.epoch} · batch ${p.batch} / ${p.batches}${p.stage === "validating" ? " · validating" : ""}</span><span>${(bf * 100).toFixed(0)}%</span></div>
        <div class="progress thin"><span style="width:${bf * 100}%"></span></div></div>`;
    }
  } else if (running) {
    prog = `<p class="muted">${spinner(p.stage_detail || STAGE_LABEL[p.stage] || "Starting worker…")}</p>`;
  }
  $("#jd-progress").innerHTML = prog;
  const losses = p.losses || {};
  $("#jd-losses").innerHTML = running && Object.keys(losses).length
    ? "current " + Object.entries(losses).map(([k, v]) => `<span>${esc(k.replace("train/", ""))}=${v.toFixed(4)}</span>`).join("") : "";

  // Charts + table only when history changes (or the chart is empty/resized)
  if (hist.length !== MON.histLen) {
    MON.histLen = hist.length;
    lineChart($("#ch-loss"), { series: LOSS_SERIES, data: hist });
    lineChart($("#ch-map"), { series: MAP_SERIES, data: hist, zeroBased: true, fmt: (v) => v.toFixed(3) });
    const cols = ["epoch", "train/box_loss", "train/cls_loss", "train/dfl_loss", "metrics/precision(B)", "metrics/recall(B)", "metrics/mAP50(B)", "metrics/mAP50-95(B)"];
    const heads = ["Epoch", "box", "cls", "dfl", "P", "R", "mAP50", "mAP50-95"];
    $("#jd-table .table-wrap").innerHTML = hist.length ? `<table><thead><tr>${heads.map((h) => `<th class="num">${h}</th>`).join("")}</tr></thead><tbody>${
      hist.slice().reverse().map((h) => `<tr class="${best && h.epoch === best.epoch ? "best-row" : ""}" ${best && h.epoch === best.epoch ? 'title="best.pt is saved from this epoch"' : ""}>${cols.map((c) => `<td class="num">${h[c] == null ? "–" : c === "epoch" ? (best && h.epoch === best.epoch ? `★ ${h[c]}` : h[c]) : h[c].toFixed(4)}</td>`).join("")}</tr>`).join("")}</tbody></table>`
      : `<p class="muted" style="padding:8px">No epochs yet.</p>`;
  }

  // Result
  const res = d.result;
  $("#jd-result").innerHTML = d.status === "finished" && res ? `
    <div class="notice good"><b>Training complete.</b> Weights and plots are in <code>${esc(res.model_dir)}</code>.</div>
    <dl class="kv">${Object.entries(res).map(([k, v]) => `<dt>${esc(k)}</dt><dd>${esc(typeof v === "number" && !Number.isInteger(v) ? v.toFixed(4) : v)}</dd>`).join("")}</dl>` : "";

  renderJobPlots(d);

  // Config
  const cfg = { job_id: d.job_id, source: d.source, dataset_path: d.dataset_path, output_path: d.output_path || "(default models/)",
    created: fmtTime(d.created_at), started: fmtTime(d.started_at), ended: fmtTime(d.ended_at), ...(d.training || {}) };
  $("#jd-config").innerHTML = Object.entries(cfg).map(([k, v]) => `<dt>${esc(k)}</dt><dd>${esc(v ?? "–")}</dd>`).join("");
}

async function monSystem() {
  try {
    const s = await api("/system/status");
    const meter = (label, frac, text) => `<div class="meter"><span>${label}</span><div class="progress thin"><span style="width:${Math.min(100, (frac || 0) * 100)}%"></span></div><span>${text}</span></div>`;
    let html = "";
    for (const g of s.gpus) {
      html += `<div title="${esc(g.name)}"><b>GPU ${g.index}</b> <span class="muted">${esc(g.name)}${g.temp_c != null ? ` · ${g.temp_c}°C` : ""}</span></div>`;
      html += meter("util", (g.util || 0) / 100, `${g.util ?? "–"}%`);
      html += meter("memory", g.mem_used_mb / g.mem_total_mb, `${(g.mem_used_mb / 1024).toFixed(1)} / ${(g.mem_total_mb / 1024).toFixed(0)} GB`);
    }
    if (!s.gpus.length) html += `<div class="muted">No NVIDIA GPU detected.</div>`;
    if (s.memory.total) html += meter("RAM", 1 - s.memory.available / s.memory.total, `${fmtBytes(s.memory.total - s.memory.available)} / ${fmtBytes(s.memory.total)}`);
    html += meter("disk", 1 - s.disk.free / s.disk.total, `${fmtBytes(s.disk.free)} free`);
    $("#sys-status").innerHTML = html;
  } catch { /* ignore */ }
}

Tabs.monitor = {
  enter(params) {
    monRenderList();
    const id = params.get("job");
    if (id) monSelect(id);
    else if (!MON.selected) {
      const pick = MON.jobs.find((j) => j.status === "started") || MON.jobs[0];
      if (pick) go("monitor", { job: pick.job_id });
    }
    monSystem();
  },
};

// Polling loops: fast while watching an active job, slow otherwise.
function scheduleMonitor() {
  clearTimeout(MON.timer);
  const watching = state.tab === "monitor" && !document.hidden;
  const active = MON.detail && ["queued", "started"].includes(MON.detail.status);
  MON.timer = setTimeout(async () => {
    await monRefreshQueue();
    if (state.tab === "monitor") {
      if (!MON.selected && MON.jobs.length) Tabs.monitor.enter(parseHash().params);
      else await monTick();
    }
    scheduleMonitor();
  }, watching ? (active || !MON.detail ? 2000 : 6000) : 10000);
}
setInterval(() => { if (state.tab === "monitor" && !document.hidden) monSystem(); }, 5000);
document.addEventListener("visibilitychange", () => { if (!document.hidden) scheduleMonitor(); });
let resizeTimer;
window.addEventListener("resize", () => { clearTimeout(resizeTimer); resizeTimer = setTimeout(() => { MON.histLen = -1; if (MON.detail) monRenderDetail(); }, 200); });
