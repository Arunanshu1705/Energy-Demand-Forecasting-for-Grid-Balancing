/* GridPulse AI — lightweight SVG charts (no external dependencies) */
(function () {
  const NS = "http://www.w3.org/2000/svg";
  const PALETTE = ["#2dd4bf", "#38bdf8", "#fbbf24", "#f87171", "#a78bfa", "#34d399", "#fb923c", "#f472b6"];

  function el(tag, attrs, parent) {
    const n = document.createElementNS(NS, tag);
    for (const k in attrs) n.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(n);
    return n;
  }
  function niceTicks(min, max, count = 5) {
    if (!isFinite(min) || !isFinite(max) || min === max) return [min || 0];
    const span = max - min;
    const step = Math.pow(10, Math.floor(Math.log10(span / count)));
    const err = (span / count) / step;
    const nice = err >= 5 ? 10 * step : err >= 2 ? 5 * step : err >= 1 ? 2 * step : step;
    const start = Math.ceil(min / nice) * nice;
    const ticks = [];
    for (let v = start; v <= max + 1e-9; v += nice) ticks.push(+v.toFixed(10));
    return ticks;
  }

  /**
   * Multi-series line/area chart.
   * opts: { series:[{name,color,points:[[x,y]..],fill?}], height, yFmt, xFmt, yLabel }
   * x may be numbers or strings (category or ISO timestamps).
   */
  function lineChart(container, opts) {
    container.innerHTML = "";
    const W = 900, H = opts.height || 280;
    const m = { t: 14, r: 14, b: 34, l: 58 };
    const pw = W - m.l - m.r, ph = H - m.t - m.b;
    const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, class: "chart" }, container);

    const series = (opts.series || []).map((s) => ({ ...s, points: s.points || [] }));
    const all = series.flatMap((s) => s.points);
    if (!all.length) { container.innerHTML = emptyBox("No data to chart"); return; }

    const xs = all.map((p) => p[0]);
    const ys = all.map((p) => p[1]).filter((v) => v !== null && v !== undefined && isFinite(v));
    if (!ys.length) { container.innerHTML = emptyBox("No plottable values"); return; }
    const xIsNum = xs.every((x) => typeof x === "number");
    // xMax is only meaningful for numeric axes; string/category axes use xVals indices.
    const xMin = xIsNum ? Math.min(...xs) : 0;
    const xMax = xIsNum ? Math.max(...xs) : 0;
    let yMin = Math.min(...ys), yMax = Math.max(...ys);
    if (yMin === yMax) { yMin -= 1; yMax += 1; }
    const pad = (yMax - yMin) * 0.06;
    yMin -= pad; yMax += pad;
    if (yMin > 0) yMin = 0;

    const X = (x) => {
      if (xIsNum) return m.l + ((x - xMin) / (xMax - xMin || 1)) * pw;
      const idx = xs.indexOf(x);
      const uniq = [...new Set(xs.map(String))];
      return m.l + (uniq.indexOf(String(x)) / Math.max(uniq.length - 1, 1)) * pw;
    };
    // For string x use ordered unique categories per series handled below.
    const xVals = xIsNum ? null : [...new Set(all.map((p) => String(p[0])))];
    const Xs = (x) => {
      if (xIsNum) return X(x);
      return m.l + (xVals.indexOf(String(x)) / Math.max(xVals.length - 1, 1)) * pw;
    };
    const Y = (y) => m.t + ph - ((y - yMin) / (yMax - yMin)) * ph;

    // grid + y ticks
    niceTicks(yMin, yMax, 5).forEach((t) => {
      const y = Y(t);
      el("line", { x1: m.l, x2: W - m.r, y1: y, y2: y, stroke: "#23404f", "stroke-width": 1 }, svg);
      const txt = el("text", { x: m.l - 8, y: y + 4, "text-anchor": "end", fill: "#93a9b5", "font-size": 10 }, svg);
      txt.textContent = (opts.yFmt || fmt)(t, 0);
    });
    // x ticks
    if (xIsNum) {
      niceTicks(xMin, xMax, 6).forEach((t) => {
        const x = X(t);
        el("line", { x1: x, x2: x, y1: m.t, y2: m.t + ph, stroke: "#1a2c3d", "stroke-width": 1 }, svg);
        const txt = el("text", { x, y: H - m.b + 16, "text-anchor": "middle", fill: "#93a9b5", "font-size": 10 }, svg);
        txt.textContent = opts.xFmt ? opts.xFmt(t) : t;
      });
    } else {
      const step = Math.max(1, Math.floor(xVals.length / 8));
      xVals.forEach((v, i) => {
        if (i % step !== 0 && i !== xVals.length - 1) return;
        const x = m.l + (i / Math.max(xVals.length - 1, 1)) * pw;
        const txt = el("text", { x, y: H - m.b + 16, "text-anchor": "middle", fill: "#93a9b5", "font-size": 9 }, svg);
        txt.textContent = v.length > 10 ? v.slice(5, 10) : v;
      });
    }
    // zero line if visible
    if (yMin < 0 && yMax > 0) {
      el("line", { x1: m.l, x2: W - m.r, y1: Y(0), y2: Y(0), stroke: "#3b5568", "stroke-width": 1.5, "stroke-dasharray": "4 3" }, svg);
    }

    series.forEach((s, si) => {
      const color = s.color || PALETTE[si % PALETTE.length];
      const pts = (s.points || []).filter((p) => p[1] !== null && p[1] !== undefined && isFinite(p[1]));
      if (pts.length < 2) return;
      let d = "";
      pts.forEach((p, i) => {
        const x = Xs(p[0]), y = Y(p[1]);
        d += (i === 0 ? "M" : "L") + x.toFixed(1) + "," + y.toFixed(1);
      });
      if (s.fill) {
        el("path", { d: d + `L${Xs(pts[pts.length - 1][0]).toFixed(1)},${Y(yMin).toFixed(1)}L${Xs(pts[0][0]).toFixed(1)},${Y(yMin).toFixed(1)}Z`, fill: color, opacity: 0.12 }, svg);
      }
      el("path", { d, fill: "none", stroke: color, "stroke-width": 1.8, "stroke-linejoin": "round" }, svg);
      if (s.dots && pts.length < 400) {
        pts.forEach((p) => el("circle", { cx: Xs(p[0]), cy: Y(p[1]), r: 2, fill: color }, svg));
      }
    });

    // legend
    const leg = document.createElement("div");
    leg.className = "legend";
    series.forEach((s, si) => {
      const color = s.color || PALETTE[si % PALETTE.length];
      leg.innerHTML += `<span><i style="display:inline-block;width:10px;height:10px;border-radius:2px;background:${color};margin-right:5px"></i>${esc(s.name)}</span>`;
    });
    container.appendChild(leg);
  }

  /** Vertical bar chart. opts: {labels:[], values:[], color, height, fmt} */
  function barChart(container, opts) {
    container.innerHTML = "";
    const vals = (opts.values || []).map((v) => (v === null || v === undefined || !isFinite(v) ? 0 : v));
    const labels = opts.labels || [];
    if (!vals.length) { container.innerHTML = emptyBox("No data to chart"); return; }
    const W = 900, H = opts.height || 260;
    const m = { t: 14, r: 10, b: 40, l: 58 };
    const pw = W - m.l - m.r, ph = H - m.t - m.b;
    const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, class: "chart" }, container);
    const max = Math.max(...vals, 0);
    const min = Math.min(...vals, 0);
    const lo = min < 0 ? min * 1.1 : 0;
    const hi = max > 0 ? max * 1.08 : 1;
    const Y = (v) => m.t + ph - ((v - lo) / (hi - lo || 1)) * ph;
    niceTicks(lo, hi, 5).forEach((t) => {
      el("line", { x1: m.l, x2: W - m.r, y1: Y(t), y2: Y(t), stroke: "#23404f" }, svg);
      const txt = el("text", { x: m.l - 8, y: Y(t) + 4, "text-anchor": "end", fill: "#93a9b5", "font-size": 10 }, svg);
      txt.textContent = (opts.fmt || fmt)(t, 0);
    });
    const bw = Math.min(60, (pw / vals.length) * 0.7);
    const step = pw / vals.length;
    vals.forEach((v, i) => {
      const x = m.l + i * step + (step - bw) / 2;
      const y0 = Y(Math.max(v, 0)), y1 = Y(Math.min(v, 0));
      const h = Math.abs(y1 - y0) || 1;
      el("rect", { x, y: Math.min(y0, y1), width: bw, height: h, rx: 3, fill: opts.color || PALETTE[0], opacity: 0.85 }, svg);
      if (vals.length <= 40) {
        const txt = el("text", { x: x + bw / 2, y: Math.min(y0, y1) - 4, "text-anchor": "middle", fill: "#c8d6de", "font-size": 9 }, svg);
        txt.textContent = (opts.fmt || fmt)(v, v > 100 ? 0 : 1);
      }
      const lx = el("text", { x: m.l + i * step + step / 2, y: H - m.b + 15, "text-anchor": "end", fill: "#93a9b5", "font-size": 9, transform: `rotate(-35 ${m.l + i * step + step / 2} ${H - m.b + 15})` }, svg);
      lx.textContent = String(labels[i] ?? "").slice(0, 14);
    });
  }

  /** Horizontal ranked bar list (feature importance style). opts: {items:[{label,value,color?}]} */
  function rankBars(container, items, opts = {}) {
    container.innerHTML = "";
    if (!items || !items.length) { container.innerHTML = emptyBox("No data"); return; }
    const max = Math.max(...items.map((i) => Math.abs(i.value)), 1e-9);
    const wrap = document.createElement("div");
    wrap.style.cssText = "display:flex;flex-direction:column;gap:6px";
    items.slice(0, opts.top || 20).forEach((it) => {
      const row = document.createElement("div");
      row.style.cssText = "display:grid;grid-template-columns:220px 1fr 90px;align-items:center;gap:10px;font-size:12.5px";
      const pct = Math.abs(it.value) / max * 100;
      row.innerHTML = `
        <div class="mono" title="${esc(it.label)}" style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${esc(it.label)}</div>
        <div style="background:var(--bg-2);border-radius:4px;height:14px;overflow:hidden">
          <div style="width:${pct.toFixed(1)}%;height:100%;background:${it.color || "linear-gradient(90deg,#14b8a6,#38bdf8)"}"></div>
        </div>
        <div class="num muted">${(opts.fmt || fmt)(it.value, 3)}</div>`;
      wrap.appendChild(row);
    });
    container.appendChild(wrap);
  }

  window.GPCharts = { lineChart, barChart, rankBars, PALETTE };
})();
