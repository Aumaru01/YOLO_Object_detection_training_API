/* Utilities: DOM helpers, formatters, API client, toasts, class colours. */
"use strict";

// ---------------------------------------------------------------------------
// Utilities
// ---------------------------------------------------------------------------
const $ = (sel, el = document) => el.querySelector(sel);
const $$ = (sel, el = document) => Array.from(el.querySelectorAll(sel));
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const fmtInt = (n) => (n == null ? "–" : Number(n).toLocaleString());
const fmtPct = (v, d = 1) => (v == null ? "–" : (v * 100).toFixed(d) + "%");
const fmtBytes = (b) => {
  if (b == null) return "–";
  const u = ["B", "KB", "MB", "GB", "TB"]; let i = 0;
  while (b >= 1024 && i < u.length - 1) { b /= 1024; i++; }
  return b.toFixed(i ? 1 : 0) + " " + u[i];
};
const fmtDuration = (sec) => {
  if (sec == null || !isFinite(sec)) return "–";
  sec = Math.max(0, Math.round(sec));
  const h = Math.floor(sec / 3600), m = Math.floor((sec % 3600) / 60), s = sec % 60;
  return h ? `${h}h ${String(m).padStart(2, "0")}m` : m ? `${m}m ${String(s).padStart(2, "0")}s` : `${s}s`;
};
// The API stores naive UTC timestamps.
const parseTime = (s) => (s ? new Date(/[zZ]|[+-]\d\d:?\d\d$/.test(s) ? s : s + "Z") : null);
const fmtTime = (s) => { const d = parseTime(s); return d ? d.toLocaleString() : "–"; };

const store = {
  get(k, d = "") { try { return localStorage.getItem("yolo-ui:" + k) ?? d; } catch { return d; } },
  set(k, v) { try { localStorage.setItem("yolo-ui:" + k, v); } catch { /* storage unavailable */ } },
};

async function api(path, opts = {}) {
  const init = { ...opts, headers: { ...(opts.headers || {}) } };
  if (opts.json !== undefined) {
    init.body = JSON.stringify(opts.json);
    init.headers["Content-Type"] = "application/json";
    init.method = init.method || "POST";
  }
  const res = await fetch(path, init);
  if (!res.ok) {
    let msg = `${res.status} ${res.statusText}`;
    try {
      const body = await res.json();
      if (typeof body.detail === "string") msg = body.detail;
      else if (body.detail && body.detail.message) {
        const err = new Error(body.detail.message);
        err.detail = body.detail;
        throw err;
      }
      else if (Array.isArray(body.detail)) msg = body.detail.map((d) => `${(d.loc || []).slice(1).join(".")}: ${d.msg}`).join("\n");
    } catch (e) { if (e.detail) throw e; /* not JSON */ }
    throw new Error(msg);
  }
  if (opts.raw) return res;
  const ct = res.headers.get("content-type") || "";
  return ct.includes("json") ? res.json() : res.text();
}

function toast(msg, kind = "") {
  const el = document.createElement("div");
  el.className = "toast " + kind;
  el.textContent = msg;
  $("#toasts").appendChild(el);
  setTimeout(() => el.remove(), kind === "err" ? 9000 : 4500);
}

function setStatus(el, msg, kind = "") {
  el.className = "status-line " + kind;
  if (msg instanceof Node) { el.replaceChildren(msg); } else { el.innerHTML = msg; }
}
const spinner = (text) => `<span class="spinner"></span> ${esc(text)}`;

// "best.pt saved at epoch 37 of 100 · mAP50 0.912 · mAP50-95 0.701" from checkpoint_epoch_info()
function ckptEpochHtml(c, name) {
  if (!c || c.saved_epoch == null) return "";
  const kind = /^best/i.test(name || "") ? "Best epoch" : "Saved at epoch";
  const m = [c.mAP50 != null ? `mAP50 ${c.mAP50.toFixed(3)}` : "", c.mAP50_95 != null ? `mAP50-95 ${c.mAP50_95.toFixed(3)}` : ""].filter(Boolean).join(" · ");
  const total = c.epochs_run ? `of ${c.epochs_run} trained${c.epochs_planned && c.epochs_planned > c.epochs_run ? ` (early stop, ${c.epochs_planned} planned)` : ""}` : "";
  return `<div class="ckpt-epoch"><b>${kind}: ${c.saved_epoch}</b>${total ? ` <span class="muted">${total}</span>` : ""}${m ? ` <span class="muted small">· ${m}</span>` : ""}</div>`;
}

// Box colours: dark enough for white tag text; class names are always shown
// on the tag, so identity never relies on colour alone.
const CLASS_COLORS = ["#2a78d6", "#d4572a", "#12875f", "#a87000", "#c2457a", "#2f7d32",
  "#6250d6", "#c53b3a", "#0e8a96", "#8d5a2b", "#7b3fa0", "#4f6475"];
const classColor = (i) => CLASS_COLORS[((i % CLASS_COLORS.length) + CLASS_COLORS.length) % CLASS_COLORS.length];
