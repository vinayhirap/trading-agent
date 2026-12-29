/* Indicator arithmetic for the Charts page. No DOM, so the tests can run it under Node. */
"use strict";
const ChartMath = (() => {
  const point = (rows, values) => values.map((v, i) => v == null ? null : {time: rows[i].time, value: v}).filter(Boolean);

  /* Seeded with the average of the first n closes, the usual charting convention. */
  function ema(rows, n) {
    const k = 2 / (n + 1); let v = null, sum = 0;
    return point(rows, rows.map((r, i) => {
      if (i < n) { sum += r.close; if (i === n - 1) v = sum / n; } else v = r.close * k + v * (1 - k);
      return i < n - 1 ? null : v;
    }));
  }

  /* Wilder's RSI. */
  function rsi(rows, n = 14) {
    let up = 0, down = 0;
    return point(rows, rows.map((r, i) => {
      if (!i) return null;
      const move = r.close - rows[i - 1].close, gain = Math.max(move, 0), loss = Math.max(-move, 0);
      if (i <= n) { up += gain / n; down += loss / n; }
      else { up = (up * (n - 1) + gain) / n; down = (down * (n - 1) + loss) / n; }
      return i < n ? null : down === 0 ? (up === 0 ? 50 : 100) : 100 - 100 / (1 + up / down);
    }));
  }

  /* Volume-weighted average price, restarting each day. Intraday rows only (numeric IST time).
     Empty when there is no volume, as for an index. */
  function vwap(rows) {
    let day = null, money = 0, volume = 0;
    return point(rows, rows.map(r => {
      const d = Math.floor(r.time / 86400);
      if (d !== day) { day = d; money = 0; volume = 0; }
      money += (r.high + r.low + r.close) / 3 * r.volume; volume += r.volume;
      return volume > 0 ? money / volume : null;
    }));
  }

  return {ema, rsi, vwap};
})();
if (typeof module !== "undefined") module.exports = ChartMath;
