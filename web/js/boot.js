/* Start-up: load settings and datasets, then route to the current tab. */
"use strict";

// ---------------------------------------------------------------------------
// Boot
// ---------------------------------------------------------------------------
(async function boot() {
  window.addEventListener("hashchange", route);
  try { ROOT.settings = await api("/settings"); renderRoots(); } catch (e) { toast("Could not load settings: " + e.message, "err"); }
  try { await loadDatasets(); } catch (e) { toast("Could not load datasets: " + e.message, "err"); }
  await monRefreshQueue();
  route();
  scheduleMonitor();
})();
