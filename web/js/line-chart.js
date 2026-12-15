/* SVG line chart with crosshair tooltip (monitor charts). */
"use strict";

// ---------------------------------------------------------------------------
// Charts (SVG line chart with crosshair tooltip)
// ---------------------------------------------------------------------------
function niceTicks(min, max, count = 4) {
  if (min === max) { max = min + 1; }
  const span = max - min;
  const step0 = span / count;
  const mag = Math.pow(10, Math.floor(Math.log10(step0)));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => span / s <= count) || mag * 10;
  const lo = Math.floor(min / step) * step, hi = Math.ceil(max / step) * step;
  const ticks = [];
  for (let v = lo; v <= hi + step / 2; v += step) ticks.push(+v.toFixed(10));
  return ticks;
}

const tickFmt = (v) => String(Number(v.toPrecision(4)));

function lineChart(el, { series, data, fmt = (v) => v.toFixed(3), zeroBased = false }) {
  const pts = series.map((s) => data.map((d) => ({ x: d.epoch, y: d[s.key] })).filter((p) => p.y != null && isFinite(p.y)));
  if (!pts.some((p) => p.length)) { el.innerHTML = `<div class="chart-empty">Waiting for the first epoch…</div>`; return; }
  const W = Math.max(280, el.clientWidth || 480), H = 200, m = { l: 46, r: 12, t: 10, b: 24 };
  const ys = pts.flat().map((p) => p.y);
  let yMin = Math.min(...ys), yMax = Math.max(...ys);
  if (zeroBased) yMin = 0;
  const yt = niceTicks(yMin, yMax);
  yMin = yt[0]; yMax = yt[yt.length - 1];
  const xs = data.map((d) => d.epoch);
  const xMin = Math.min(...xs), xMax = Math.max(...xs, xMin + 1);
  const X = (v) => m.l + ((v - xMin) / (xMax - xMin)) * (W - m.l - m.r);
  const Y = (v) => m.t + (1 - (v - yMin) / (yMax - yMin || 1)) * (H - m.t - m.b);
  const xt = niceTicks(xMin, xMax, 5).filter((v) => v >= xMin && v <= xMax && Number.isInteger(v));

  let svg = `<svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="none" role="img" aria-label="${esc(series.map((s) => s.label).join(", "))} by epoch">`;
  for (const v of yt) svg += `<line class="gridline" x1="${m.l}" x2="${W - m.r}" y1="${Y(v)}" y2="${Y(v)}"/><text class="axis-text" x="${m.l - 6}" y="${Y(v) + 3.5}" text-anchor="end">${tickFmt(v)}</text>`;
  for (const v of xt) svg += `<text class="axis-text" x="${X(v)}" y="${H - 6}" text-anchor="middle">${v}</text>`;
  series.forEach((s, i) => {
    const p = pts[i];
    if (!p.length) return;
    svg += `<path class="line" stroke="var(${s.color})" d="${p.map((q, j) => `${j ? "L" : "M"}${X(q.x).toFixed(1)},${Y(q.y).toFixed(1)}`).join("")}"/>`;
    if (p.length === 1) svg += `<circle class="dot" r="4" cx="${X(p[0].x)}" cy="${Y(p[0].y)}" fill="var(${s.color})"/>`;
  });
  svg += `<g class="hover" visibility="hidden"><line class="xhair" y1="${m.t}" y2="${H - m.b}"/>${series.map((s) => `<circle class="dot" r="4" fill="var(${s.color})"/>`).join("")}</g>`;
  svg += `<rect x="${m.l}" y="0" width="${W - m.l - m.r}" height="${H}" fill="transparent" class="hit"/></svg>`;
  el.innerHTML = svg + `<div class="tooltip" hidden></div>`;

  const svgEl = $("svg", el), hover = $(".hover", el), tip = $(".tooltip", el);
  const move = (ev) => {
    const r = svgEl.getBoundingClientRect();
    const px = ((ev.clientX - r.left) / r.width) * W;
    let best = data[0];
    for (const d of data) if (Math.abs(X(d.epoch) - px) < Math.abs(X(best.epoch) - px)) best = d;
    const x = X(best.epoch);
    hover.setAttribute("visibility", "visible");
    $("line", hover).setAttribute("x1", x); $("line", hover).setAttribute("x2", x);
    $$("circle", hover).forEach((c, i) => {
      const v = best[series[i].key];
      c.setAttribute("visibility", v == null ? "hidden" : "visible");
      if (v != null) { c.setAttribute("cx", x); c.setAttribute("cy", Y(v)); }
    });
    tip.hidden = false;
    tip.innerHTML = `<div class="muted">Epoch ${best.epoch}</div>` + series.map((s) =>
      `<div class="t-row"><i class="swatch" style="background:var(${s.color});width:10px;height:2px"></i>${esc(s.label)}<b>${best[s.key] == null ? "–" : fmt(best[s.key])}</b></div>`).join("");
    const left = (x / W) * r.width;
    tip.style.top = "36px";
    tip.style.left = left > r.width / 2 ? "" : `${left + 26}px`;
    tip.style.right = left > r.width / 2 ? `${r.width - left + 2}px` : "";
  };
  svgEl.addEventListener("pointermove", move);
  svgEl.addEventListener("pointerleave", () => { hover.setAttribute("visibility", "hidden"); tip.hidden = true; });
}
