// Small inline-SVG chart helpers for the deck. All numbers come from the
// report fragments in ../report (see the data-source comment on each chart).
(function () {
  const NS = "http://www.w3.org/2000/svg";
  const C = {
    teal: "#00949f", rust: "#c0462a", neutral: "#a3acb7",
    ink: "#18212b", ink2: "#4a5563", ink3: "#7b8592", rule: "#e3e7ec",
  };

  function el(tag, attrs, parent, text) {
    const n = document.createElementNS(NS, tag);
    for (const k in attrs) n.setAttribute(k, attrs[k]);
    if (text !== undefined) n.textContent = text;
    if (parent) parent.appendChild(n);
    return n;
  }
  function svg(host, w, h) {
    return el("svg", { width: w, height: h, viewBox: `0 0 ${w} ${h}`, role: "img" }, host);
  }
  function tip(node, text) { el("title", {}, node, text); }

  // Horizontal bar: square at x0, 4px rounded end on the data side.
  function hbar(g, x0, y, w, h, dir, fill) {
    if (w <= 0.5) return null;
    const r = Math.min(4, w, h / 2);
    let d;
    if (dir > 0) {
      d = `M${x0},${y} h${w - r} a${r},${r} 0 0 1 ${r},${r} v${h - 2 * r} a${r},${r} 0 0 1 ${-r},${r} h${-(w - r)} z`;
    } else {
      d = `M${x0},${y} h${-(w - r)} a${r},${r} 0 0 0 ${-r},${r} v${h - 2 * r} a${r},${r} 0 0 0 ${r},${r} h${w - r} z`;
    }
    return el("path", { d, fill }, g);
  }

  function gridX(g, x, top, bottom) {
    el("line", { x1: x, x2: x, y1: top, y2: bottom, stroke: C.rule, "stroke-width": 1 }, g);
  }

  // Single- or grouped-color horizontal bars with value at the tip.
  // rows: [{label, value, color?, bold?, tip?}]
  window.barChart = function (id, rows, o) {
    const host = document.getElementById(id);
    const W = o.width, rowH = o.rowH || 44, barH = o.barH || 22;
    const labelW = o.labelW || 170, top = 6, axisH = 30, right = 70;
    const H = top + rows.length * rowH + axisH;
    const s = svg(host, W, H);
    const plotW = W - labelW - right;
    const x = (v) => labelW + (v / o.max) * plotW;
    const g = el("g", {}, s);
    for (const t of o.ticks) {
      gridX(g, x(t), top, top + rows.length * rowH);
      el("text", { x: x(t), y: H - 6, "text-anchor": "middle", "font-size": 15, fill: C.ink3 }, g, t + (o.unit || ""));
    }
    el("line", { x1: labelW, x2: labelW, y1: top, y2: top + rows.length * rowH, stroke: C.ink3, "stroke-width": 1 }, g);
    rows.forEach((r, i) => {
      const cy = top + i * rowH + rowH / 2;
      const grp = el("g", {}, g);
      el("rect", { x: 0, y: cy - rowH / 2, width: W, height: rowH, fill: "transparent" }, grp);
      el("text", {
        x: labelW - 12, y: cy + 6, "text-anchor": "end", "font-size": 18,
        "font-weight": r.bold ? 700 : 400, fill: r.bold ? C.ink : C.ink2,
      }, grp, r.label);
      hbar(grp, labelW, cy - barH / 2, x(r.value) - labelW, barH, 1, r.color || C.teal);
      el("text", {
        x: x(r.value) + 8, y: cy + 6, "font-size": 18,
        "font-weight": r.bold ? 700 : 400, fill: r.bold ? C.ink : C.ink2,
      }, grp, r.value.toFixed(1) + (o.unit || ""));
      tip(grp, r.tip || `${r.label}: ${r.value.toFixed(1)}${o.unit || ""}`);
    });
  };

  // Diverging bars: correct->wrong to the left (rust), wrong->correct to the right (teal),
  // plus a net-loss column. rows: [{label, cw, wc, loss, bold?}]
  window.transitionChart = function (id, rows, o) {
    const host = document.getElementById(id);
    const W = o.width, rowH = 54, barH = 24, labelW = 150, lossW = 120, top = 36, axisH = 28;
    const H = top + rows.length * rowH + axisH;
    const s = svg(host, W, H);
    const plotL = labelW + 30, plotR = W - lossW - 10;
    const mid = (plotL + plotR) / 2, half = (plotR - plotL) / 2;
    const sc = (v) => (v / o.max) * half;
    const g = el("g", {}, s);
    for (const t of o.ticks) {
      for (const sgn of t === 0 ? [1] : [-1, 1]) {
        const xx = mid + sgn * sc(t);
        if (t !== 0) gridX(g, xx, top, top + rows.length * rowH);
        el("text", { x: xx, y: H - 6, "text-anchor": "middle", "font-size": 15, fill: C.ink3 }, g, String(t));
      }
    }
    el("text", { x: mid - 12, y: 18, "text-anchor": "end", "font-size": 16, "font-weight": 700, fill: C.ink2 }, g, "◀ correct → wrong");
    el("text", { x: mid + 12, y: 18, "font-size": 16, "font-weight": 700, fill: C.ink2 }, g, "wrong → correct ▶");
    el("text", { x: W - lossW / 2, y: 18, "text-anchor": "middle", "font-size": 16, "font-weight": 700, fill: C.ink2 }, g, "Acc. change");
    rows.forEach((r, i) => {
      const cy = top + i * rowH + rowH / 2;
      const grp = el("g", {}, g);
      el("rect", { x: 0, y: cy - rowH / 2, width: W, height: rowH, fill: r.bold ? "#f4f6f8" : "transparent", rx: 6 }, grp);
      el("text", { x: labelW, y: cy + 6, "text-anchor": "end", "font-size": 18, "font-weight": r.bold ? 700 : 400, fill: r.bold ? C.ink : C.ink2 }, grp, r.label);
      hbar(grp, mid - 1, cy - barH / 2, sc(r.cw), barH, -1, C.rust);
      hbar(grp, mid + 1, cy - barH / 2, sc(r.wc), barH, 1, C.teal);
      el("text", { x: mid - sc(r.cw) - 8, y: cy + 6, "text-anchor": "end", "font-size": 16, fill: C.ink2 }, grp, String(r.cw));
      el("text", { x: mid + sc(r.wc) + 8, y: cy + 6, "font-size": 16, fill: C.ink2 }, grp, String(r.wc));
      const lossTxt = (r.loss > 0 ? "−" : "+") + Math.abs(r.loss).toFixed(1) + " pt";
      el("text", {
        x: W - lossW / 2, y: cy + 6, "text-anchor": "middle", "font-size": 18,
        "font-weight": r.bold || Math.abs(r.loss) >= 4 ? 700 : 400,
        fill: Math.abs(r.loss) >= 4 ? C.ink : C.ink2,
      }, grp, lossTxt);
      tip(grp, `${r.label}: ${r.cw} correct→wrong, ${r.wc} wrong→correct; accuracy change ${lossTxt}`);
    });
    el("line", { x1: mid, x2: mid, y1: top, y2: top + rows.length * rowH, stroke: C.ink3, "stroke-width": 1 }, g);
  };

  // Dot plot: rows x series, on a shared x scale that need not start at 0.
  // rows: [{label, values:[...]}], series: [{name, color}]
  window.dotPlot = function (id, rows, series, o) {
    const host = document.getElementById(id);
    const W = o.width, rowH = o.rowH || 56, labelW = o.labelW || 200, top = 8, axisH = 30, right = 24;
    const H = top + rows.length * rowH + axisH;
    const s = svg(host, W, H);
    const x = (v) => labelW + ((v - o.min) / (o.max - o.min)) * (W - labelW - right);
    const g = el("g", {}, s);
    for (const t of o.ticks) {
      gridX(g, x(t), top, top + rows.length * rowH);
      el("text", { x: x(t), y: H - 6, "text-anchor": "middle", "font-size": 15, fill: C.ink3 }, g, t + (o.unit || ""));
    }
    rows.forEach((r, i) => {
      const cy = top + i * rowH + rowH / 2;
      el("text", { x: labelW - 14, y: cy + 6, "text-anchor": "end", "font-size": 18, fill: C.ink2 }, g, r.label);
      el("line", { x1: x(Math.min(...r.values)), x2: x(Math.max(...r.values)), y1: cy, y2: cy, stroke: C.neutral, "stroke-width": 2 }, g);
      r.values.forEach((v, j) => {
        const grp = el("g", {}, g);
        el("circle", { cx: x(v), cy, r: 9, fill: series[j].color, stroke: "#fff", "stroke-width": 2 }, grp);
        const above = j === 0;
        el("text", {
          x: x(v), y: above ? cy - 15 : cy + 28, "text-anchor": "middle", "font-size": 15, fill: C.ink2,
        }, grp, v.toFixed(1));
        tip(grp, `${series[j].name}, ${r.label}: ${v.toFixed(1)}${o.unit || ""}`);
      });
    });
  };
})();
