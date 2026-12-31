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
      if (!label._deleted && /^(TP|EXIT)/.test(label.text) && rows[label.x])
        marks.push({time: rows[label.x].time, text: label.text, above: label.style === "style_label_down", kind: "exit"});
    for (const t of plots.__tables__?.data.flatMap(d => d.value) || [])
      if (!t._deleted) table.push(t.cells.map(row => (row || []).map(c => c?.text || "")).filter(row => row.some(Boolean)));
    return {marks: marks.sort((a, b) => a.time - b.time), levels, tables: table.filter(t => t.length)};
  }

  async function run(lib, {source, symbol, tf, rows, minuteRows, commodity, inputs}) {
    const seconds = +MINUTES[tf] * 60, bars = toBars(rows, seconds), minute = tf === "1m" ? bars : toBars(minuteRows, 60);
    const engine = new lib.PineTS(provider({symbol, tf, bars, minute, commodity}), "NSE:" + symbol, MINUTES[tf], bars.length);
    const result = await engine.run(new lib.Indicator(source, inputs));
    return collect(result.plots, rows);
  }

  return {toBars, aggregate, provider, collect, run};
})();
if (typeof module !== "undefined") module.exports = PineRun;
