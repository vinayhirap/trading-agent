/* Runs a Pine script on the Charts page's candles with PineTS. No DOM, so the tests can run it under Node. */
"use strict";
const PineRun = (() => {
  const IST = 19800, DAY = 86400, MINUTES = {"1m": "1", "5m": "5", "15m": "15"};

  /* Chart rows carry IST wall-clock seconds; PineTS wants UTC milliseconds. */
  const toBars = (rows, seconds) => rows.map(r => ({openTime: (r.time - IST) * 1000, closeTime: (r.time - IST + seconds) * 1000 - 1,
    open: r.open, high: r.high, low: r.low, close: r.close, volume: r.volume}));

  /* Larger candles, counted from the session open as TradingView does. Given the wrong ones,
     request.security() answers with wrong values and no error. */
  function aggregate(bars, tf, open) {
    const out = [];
    for (const b of bars) {
      const local = b.openTime / 1000 + IST, day = Math.floor(local / DAY);
      let start = day * DAY + open, length = DAY / 4;
      if (/W$/.test(tf)) start = (day - (day + 3) % 7) * DAY + open;
      else if (/M$/.test(tf)) { const d = new Date(day * DAY * 1000); start = Date.UTC(d.getUTCFullYear(), d.getUTCMonth(), 1) / 1000 + open; }
      else if (!/D$/.test(tf)) { length = +tf * 60; start += Math.floor((local - start) / length) * length; }
      const at = (start - IST) * 1000;
      let last = out[out.length - 1];
      if (!last || last.openTime !== at) out.push(last = {...b, openTime: at, closeTime: at + length * 1000 - 1});
      else Object.assign(last, {high: Math.max(last.high, b.high), low: Math.min(last.low, b.low), close: b.close,
        volume: last.volume + b.volume, closeTime: Math.max(last.closeTime, b.closeTime)});
    }
    return out;
  }

  function provider({symbol, tf, bars, minute, commodity}) {
    const open = commodity ? 9 * 3600 : 9 * 3600 + 15 * 60, chartTf = MINUTES[tf];
    return {
      async getMarketData(_, asked, limit, from, to) {
        const want = String(asked).replace(/^1(?=[DWM]$)/, "");
        let data = want === chartTf ? bars : want === "1" ? minute : aggregate(bars, want, open);
        if (from) data = data.filter(b => b.closeTime >= from);
        if (to) data = data.filter(b => b.openTime <= to);
        return limit ? data.slice(-limit) : data;
      },
      async getSymbolInfo() {
        return {ticker: symbol, tickerid: "NSE:" + symbol, prefix: "NSE", root: symbol, type: "index", currency: "INR",
          mintick: 0.05, pricescale: 20, minmove: 1, pointvalue: 1, timezone: "Asia/Kolkata", session: commodity ? "0900-2330" : "0915-1530"};
      },
      configure() {},
    };
  }

  /* The arguments of a call starting at `from` (just after its bracket), and where the bracket closes. */
  function callArguments(text, from) {
    const list = [];
    let depth = 0, start = from, quote = "";
    for (let i = from; i < text.length; i++) {
      const c = text[i];
      if (quote) { if (c === "\\") i++; else if (c === quote) quote = ""; continue; }
      if (c === '"' || c === "'") quote = c;
      else if (c === "(" || c === "[") depth++;
      else if (c === ")" && depth === 0) { list.push(text.slice(start, i)); return {list, end: i}; }
      else if (c === ")" || c === "]") depth--;
      else if (c === "," && depth === 0) { list.push(text.slice(start, i)); start = i + 1; }
    }
    return null;
  }

  /* PineTS loses a box passed by position into a user type, so deleted zones stayed for ever.
     Passed by name it is kept: name every positional argument of Type.new(..). */
  function nameArguments(source) {
    const types = [...source.matchAll(/^type[ \t]+(\w+)[^\n]*\n((?:[ \t]+[^\n]*\n|[ \t]*\n)+)/gm)].map(([, name, body]) =>
      [name, body.split("\n").map(line => line.replace(/\/\/.*/, "").split("=")[0].trim().split(/\s+/).pop()).filter(Boolean)]);
    for (const [name, fields] of types) {
      const call = new RegExp(`\\b${name}\\.new\\(`, "g");
      let match;
      while ((match = call.exec(source))) {
        const from = match.index + match[0].length, args = callArguments(source, from);
        if (!args || args.list.some((a, i) => i >= fields.length && a.trim())) continue;
        const named = args.list.map((a, i) => /^\s*\w+\s*=(?!=)/.test(a) || !a.trim() ? a.trim() : `${fields[i]} = ${a.trim()}`);
        source = source.slice(0, from) + named.join(", ") + source.slice(args.end);
      }
    }
    return source;
  }

  /* Places where PineTS 0.13.1 differs from TradingView, put right before it runs the script. */
  function prepare(source, commodity) {
    const end = 'time + timeframe.in_seconds() * 1000, "Asia/Kolkata"';
    return nameArguments(source.replace(/\r\n?/g, "\n"))
      // "var table t = on ? table.new(..) : na" is rebuilt on every candle and ends up empty
      .replace(/^([ \t]*var[ \t]+table[ \t]+\w+[ \t]*=)[^?\n]+\?[ \t]*(table\.new\(.*\))[ \t]*:[ \t]*na[ \t]*$/gm, "$1 $2")
      // session.islastbar_regular is true on the newest candle even at midday, which forces the end-of-day exit
      .replace(/session\.islastbar_regular/g, `(hour(${end}) * 100 + minute(${end}) >= ${commodity ? 2330 : 1530})`);
  }

  /* NSE and BSE candles from 15:30 are the closing auction: the script sees normal trading only. */
  const session = (rows, commodity) => commodity ? rows : rows.filter(r => r.time % DAY < 15 * 3600 + 30 * 60);

  /* What the script drew, as plain data for the chart. */
  function collect(plots, rows) {
    const marks = [], levels = [], table = [];
    for (const [name, plot] of Object.entries(plots)) {
      if (name.startsWith("__")) continue;
      if (plot.options?.style === "shape") {
        plot.data.forEach((d, i) => {
          if (!d.value || !rows[i]) return;
          marks.push({time: rows[i].time, text: d.options?.text || name, above: /above/i.test(plot.options.location) || /Short|SELL/.test(name),
            kind: name === "BUY" ? "buy" : name === "SELL" ? "sell" : "exit"});
        });
      } else if (/^(Entry|SL|TP[123])$/.test(name)) {
        const value = plot.data[rows.length - 1]?.value;
        if (Number.isFinite(value)) levels.push([name, value]);
      }
    }
    for (const label of plots.__labels__?.data.flatMap(d => d.value) || [])
      if (!label._deleted && /^(TP|EXIT)/.test(label.text || "") && rows[label.x])
        marks.push({time: rows[label.x].time, text: label.text, above: label.style === "style_label_down", kind: "exit"});
    for (const t of plots.__tables__?.data.flatMap(d => d.value) || [])
      if (!t._deleted) table.push(t.cells.map(row => (row || []).map(c => c?.text || "")).filter(row => row.some(Boolean)));
    return {marks: marks.sort((a, b) => a.time - b.time), levels, tables: table.filter(t => t.length), drawings: drawings(plots, rows)};
  }

  /* Boxes, lines, labels and level paths, placed by candle time rather than the script's bar numbers. */
  function drawings(plots, rows) {
    const last = rows.length - 1;
    const at = i => i > last ? [rows[last].time, i - last] : [rows[Math.max(0, i)].time, 0];
    const live = name => (plots[name]?.data.flatMap(d => d.value) || []).filter(o => o && !o._deleted);
    const paths = Object.entries(plots).filter(([name]) => /^(Entry|SL|TP[123]|PDH|PDL)$/.test(name)).map(([name, plot]) => ({
      color: name === "SL" ? "#f2707a" : name === "Entry" ? "#b3bdca" : /^PD/.test(name) ? "#4c7ef3" : "#35c795",
      points: plot.data.slice(0, rows.length).map((d, i) => Number.isFinite(d.value) ? [rows[i].time, d.value] : null)}));
    // scripts create empty drawings (box.new(na, na, na, na)) to move later: there is nothing to show for those
    const set = (...v) => v.every(Number.isFinite);
    return {
      boxes: live("__boxes__").filter(b => set(b.left, b.right, b.top, b.bottom)).map(b => ({from: at(b.left), to: at(b.right), top: b.top, bottom: b.bottom, extend: b.extend === "r" || b.extend === "b",
        fill: b.bgcolor, border: b.border_color, width: b.border_width, text: b.text, textColor: b.text_color})),
      lines: live("__lines__").filter(l => set(l.x1, l.x2, l.y1, l.y2)).map(l => ({from: at(l.x1), to: at(l.x2), y1: l.y1, y2: l.y2,
        extend: l.extend, color: l.color, style: l.style, width: l.width})),
      // TP and EXIT labels are already shown as marks
      labels: live("__labels__").filter(l => l.text && set(l.x, l.y) && !/^(TP|EXIT)/.test(l.text))
        .map(l => ({at: at(l.x), price: l.y, text: l.text, color: l.textcolor, style: l.style})),
      paths,
    };
  }

  async function run(lib, {source, symbol, tf, rows, minuteRows, commodity, inputs}) {
    const seconds = +MINUTES[tf] * 60, regular = session(rows, commodity), bars = toBars(regular, seconds);
    const minute = tf === "1m" ? bars : toBars(session(minuteRows, commodity), 60);
    const engine = new lib.PineTS(provider({symbol, tf, bars, minute, commodity}), "NSE:" + symbol, MINUTES[tf], bars.length);
    const result = await engine.run(new lib.Indicator(prepare(source, commodity), inputs));
    return {...collect(result.plots, regular), candles: regular.length};
  }

  return {toBars, aggregate, provider, prepare, session, collect, run};
})();
if (typeof module !== "undefined") module.exports = PineRun;
