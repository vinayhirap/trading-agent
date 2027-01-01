/* Draws a Pine script's boxes, lines, labels and level paths over the candles
   (a Lightweight Charts series primitive). */
"use strict";
function PineDraw(chart, series, getRows, floor = () => 1) {
  let shapes = {boxes: [], lines: [], labels: [], paths: []}, visible = true, redraw = () => {}, index = new Map(), seen = null;
  const DASH = {style_dashed: [6, 4], style_dotted: [2, 3]};

  /* a point is [candle time, candles to the right of it] */
  const x = ([time, ahead]) => {
    const rows = getRows();
    if (seen !== rows || index.size !== rows.length) { seen = rows; index = new Map(rows.map((r, i) => [r.time, i])); }
    return index.has(time) ? chart.timeScale().logicalToCoordinate(index.get(time) + ahead) : null;
  };
  const y = price => series.priceToCoordinate(price);
  const known = (...v) => v.every(n => n !== null && n !== undefined);

  function segment(c, x1, y1, x2, y2, color, dash, width) {
    c.strokeStyle = color; c.lineWidth = width || 1; c.setLineDash(dash || []);
    c.beginPath(); c.moveTo(x1, y1); c.lineTo(x2, y2); c.stroke();
  }

  function back(c, size) {
    for (const b of shapes.boxes) {
      const x1 = x(b.from), y1 = y(b.top), y2 = y(b.bottom), x2 = b.extend ? size.width : x(b.to);
      if (!known(x1, x2, y1, y2)) continue;
      if (b.fill) { c.fillStyle = b.fill; c.fillRect(x1, y1, x2 - x1, y2 - y1); }
      if (b.border) { c.strokeStyle = b.border; c.lineWidth = b.width || 1; c.setLineDash([]); c.strokeRect(x1, y1, x2 - x1, y2 - y1); }
      if (b.text) {
        c.fillStyle = b.textColor || "#b3bdca"; c.font = "10px sans-serif"; c.textAlign = "right"; c.textBaseline = "middle";
        c.fillText(b.text, Math.min(x2, size.width) - 4, (y1 + y2) / 2);
      }
    }
  }

  function front(c, size) {
    for (const l of shapes.lines) {
      const x1 = x(l.from), x2 = x(l.to), y1 = y(l.y1), y2 = y(l.y2);
      if (!known(x1, x2, y1, y2) || !l.color) continue;
      const slope = x2 === x1 ? 0 : (y2 - y1) / (x2 - x1);
      const right = l.extend === "r" || l.extend === "b", left = l.extend === "l" || l.extend === "b";
      segment(c, left ? 0 : x1, left ? y1 - slope * x1 : y1, right ? size.width : x2, right ? y2 + slope * (size.width - x2) : y2, l.color, DASH[l.style], l.width);
    }
    for (const p of shapes.paths) {
      for (let i = 1; i < p.points.length; i++) {
        const a = p.points[i - 1], b = p.points[i];
        if (!a || !b) continue;                       // a gap between trades stays a gap
        const x1 = x([a[0], 0]), x2 = x([b[0], 0]), y1 = y(a[1]), y2 = y(b[1]);
        if (known(x1, x2, y1, y2)) segment(c, x1, y1, x2, y1, p.color);
        if (known(x2, y1, y2) && y1 !== y2) segment(c, x2, y1, x2, y2, p.color);
      }
    }
    // zoomed far out the words only cover each other
    const spacing = chart.timeScale().logicalToCoordinate(1) - chart.timeScale().logicalToCoordinate(0);
    c.font = "10px sans-serif"; c.textAlign = "center";
    for (const l of spacing >= 4 ? shapes.labels : []) {
      const px = x(l.at), py = y(l.price);
      if (!known(px, py)) continue;
      const below = l.style === "style_label_up";
      c.textBaseline = below ? "top" : "bottom"; c.fillStyle = l.color || "#b3bdca";
      c.fillText(l.text, px, py + (below ? 3 : -3));
    }
  }

  const view = (paint, z) => ({zOrder: () => z, renderer: () => ({draw: target => target.useMediaCoordinateSpace(({context, mediaSize}) => {
    if (!visible) return;
    context.save();
    context.beginPath(); context.rect(0, 0, mediaSize.width, mediaSize.height * floor()); context.clip();   // stay out of the RSI panel
    paint(context, mediaSize); context.restore();
  })})});
  const views = [view(back, "bottom"), view(front, "top")];
  series.attachPrimitive({attached: api => { redraw = api.requestUpdate; }, updateAllViews() {}, paneViews: () => views});

  return {
    set(next) { shapes = next || {boxes: [], lines: [], labels: [], paths: []}; index = new Map(); redraw(); },
    show(on) { visible = on; redraw(); },
  };
}
