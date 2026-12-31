"""
Intraday rules from the saved items, on 5-minute candles. Definitions are fixed in docs/notes/rules_lab.md.
Each rule returns (signals, exits) for nsp_backtest.simulate. A signal uses only bars up to its own.
Signal = (bar, "BUY"|"SELL", stop, target).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _days(df):
    pos = np.arange(len(df))
    for day, g in df.groupby(df.index.date):
        yield day, pos[df.index.date == day], g


def _rsi(close: pd.Series, n: int = 14) -> pd.Series:
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    down = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    return 100 - 100 / (1 + up / down)


def _signal(bar, side, price, stop, rr):
    d = 1 if side == "BUY" else -1
    return (int(bar), side, float(stop), float(price + d * rr * abs(price - stop)))


def r1_first_candle(df):
    """Item 18: close beyond the 09:15 candle; stop its other end; target one range."""
    out = []
    for _, idx, g in _days(df):
        hi, lo = g.high.iloc[0], g.low.iloc[0]
        for i, c in zip(idx[1:], g.close.iloc[1:]):
            if c > hi:
                out.append((int(i), "BUY", float(lo), float(c + (hi - lo))))
                break
            if c < lo:
                out.append((int(i), "SELL", float(hi), float(c - (hi - lo))))
                break
    return out, {}


def r3_prev_day_sweep(df):
    """Items 38, 39, 23: trade beyond yesterday's high/low and close back inside."""
    out, prev = [], None
    for _, idx, g in _days(df):
        if prev:
            hi, lo = prev
            done = set()
            for i, row in zip(idx, g.itertuples()):
                if "s" not in done and row.high > hi and row.close < hi and row.close > lo:
                    out.append((int(i), "SELL", float(row.high), float(lo)))
                    done.add("s")
                elif "b" not in done and row.low < lo and row.close > lo and row.close < hi:
                    out.append((int(i), "BUY", float(row.low), float(hi)))
                    done.add("b")
        prev = (g.high.max(), g.low.min())
    return out, {}


def r4_bollinger_stochastic(df):
    """Item 21: close at or below the lower band and %K crosses above %D under 20."""
    mid, sd = df.close.rolling(20).mean(), df.close.rolling(20).std(ddof=0)
    low, high = df.low.rolling(14).min(), df.high.rolling(14).max()
    k = (100 * (df.close - low) / (high - low)).rolling(3).mean()
    d = k.rolling(3).mean()
    hit = (df.close <= mid - 2 * sd) & (k > d) & (k.shift() <= d.shift()) & (k < 20)
    upper = mid + 2 * sd
    return [(int(i), "BUY", float(df.low.iloc[i]), float(upper.iloc[i])) for i in np.flatnonzero(hit)], {}


def r5_rsi_55_45(df):
    """Item 25: RSI crosses above 55 buy, below 45 sell; leave on the opposite cross."""
    r = _rsi(df.close)
    up = (r > 55) & (r.shift() <= 55)
    down = (r < 45) & (r.shift() >= 45)
    out, exits = [], {}
    for i in np.flatnonzero(up | down):
        c = df.close.iloc[i]
        side, stop = ("BUY", df.low.iloc[i]) if up.iloc[i] else ("SELL", df.high.iloc[i])
        out.append((int(i), side, float(stop), float(c * (2 if side == "BUY" else 0.5))))
        exits[int(i)] = "SELL" if side == "BUY" else "BUY"
    return out, exits


def r6_rsi_at_level(df):
    """Item 34: on closed 15-minute bars, RSI 30/70 within 0.25% of yesterday's low/high; 1:2."""
    q = df.resample("15min", origin="start_day", offset="9h15min").agg({"close": "last", "high": "max", "low": "min"}).dropna()
    r = _rsi(q.close)
    levels, prev = {}, None
    for day, _, g in _days(df):
        levels[day], prev = prev, (g.high.max(), g.low.min())
    where = {t: i for i, t in enumerate(df.index)}
    out = []
    for t, row in q.iterrows():
        bar = where.get(t + pd.Timedelta(minutes=10))      # the 5-minute bar that completes this one
        if bar is None or not levels.get(t.date()) or np.isnan(r[t]):
            continue
        hi, lo = levels[t.date()]
        if r[t] <= 30 and abs(row.low - lo) <= 0.0025 * lo:
            out.append(_signal(bar, "BUY", row.close, row.low, 2))
        elif r[t] >= 70 and abs(row.high - hi) <= 0.0025 * hi:
            out.append(_signal(bar, "SELL", row.close, row.high, 2))
    return out, {}


def r7_expiry_noon_sweep(df, expiry_weekday: int = 1):
    """Item 40: after 12:00 on a Tuesday, failed break of the morning high/low; target the other side."""
    out = []
    for day, idx, g in _days(df):
        if day.weekday() != expiry_weekday:
            continue
        noon = g.index.hour >= 12
        if noon.all() or not noon.any():
            continue
        hi, lo = g.high[~noon].max(), g.low[~noon].min()
        for i, row in zip(idx[noon], g[noon].itertuples()):
            if row.high > hi and row.close < hi:
                out.append((int(i), "SELL", float(row.high), float(lo)))
                break
            if row.low < lo and row.close > lo:
                out.append((int(i), "BUY", float(row.low), float(hi)))
                break
    return out, {}


def r8_sweep_shift_gap(df):
    """Items 8, 41: previous-day level swept, last 5-bar swing broken, then a fair value gap retest; 1:3."""
    out, prev = [], None
    for _, idx, g in _days(df):
        if prev:
            h, l, c = g.high.to_numpy(), g.low.to_numpy(), g.close.to_numpy()
            for side, level in (("BUY", prev[1]), ("SELL", prev[0])):
                d = 1 if side == "BUY" else -1
                sweep = shift = gap = None
                for n in range(5, len(g)):
                    if sweep is None:
                        if (l[n] < level < c[n]) if d == 1 else (h[n] > level > c[n]):
                            sweep, stop, swing = n, (l[n] if d == 1 else h[n]), (h[n - 5:n].max() if d == 1 else l[n - 5:n].min())
                        continue
                    if (l[n] < stop) if d == 1 else (h[n] > stop):
                        break
                    if shift is None:
                        if d * (c[n] - swing) > 0:
                            shift = n
                    if shift is not None and gap is None and n >= shift and (l[n] > h[n - 2] if d == 1 else h[n] < l[n - 2]):
                        gap = (n, l[n] if d == 1 else h[n])
                        continue
                    if gap and ((l[n] <= gap[1]) if d == 1 else (h[n] >= gap[1])) and d * (c[n] - stop) > 0:
                        out.append(_signal(idx[n], side, c[n], stop, 3))
                        break
        prev = (g.high.max(), g.low.min())
    return sorted(out), {}


def first_candles_stat(df) -> dict:
    """Item 22: first 5 and 15 minutes agree; does the close beyond the 09:30 price go the same way?"""
    hits = days = 0
    for _, _, g in _days(df):
        if len(g) < 4:
            continue
        a, b = g.close.iloc[0] - g.open.iloc[0], g.close.iloc[2] - g.open.iloc[0]
        if a * b <= 0:
            continue
        days += 1
        hits += (g.close.iloc[-1] - g.close.iloc[2]) * a > 0
    return {"days": days, "same_way_pct": round(100 * hits / days, 1) if days else 0.0}


RULES = {"R1": r1_first_candle, "R3": r3_prev_day_sweep, "R4": r4_bollinger_stochastic,
         "R5": r5_rsi_55_45, "R6": r6_rsi_at_level, "R7": r7_expiry_noon_sweep, "R8": r8_sweep_shift_gap}
