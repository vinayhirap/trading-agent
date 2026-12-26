"""Dated NIFTY direction signals for 1 day, 1 week and 1 month, with what really happened.
The three methods were fixed before testing. A signal made at a close covers the next N sessions."""
from datetime import date, datetime, time, timedelta

import numpy as np
import pandas as pd

from src.astro import backtest, engine
from src.utils.market_hours import NSE_HOLIDAYS

HORIZONS = {"1 day": 1, "1 week": 5, "1 month": 21}


def next_sessions(after: date, n: int) -> list[date]:
    out, d = [], after
    while len(out) < n:
        d += timedelta(days=1)
        if d.weekday() < 5 and d not in NSE_HOLIDAYS:
            out.append(d)
    return out


def signals(close: pd.Series, scores: np.ndarray, n: int) -> dict:
    """+1 UP or -1 DOWN at each close. scores[i] belongs to close.index[i]; 0 where there is too little history."""
    mean = close.rolling(200).mean()
    trend = np.where(mean.isna(), 0, np.where(close > mean, 1, -1))
    past = close / close.shift(max(n, 20)) - 1
    momentum = np.where(past.isna(), 0, np.where(past > 0, 1, -1))
    ahead = [scores[i + 1:i + 1 + n] for i in range(len(close))]
    short = next_sessions(close.index[-1].date(), n)
    for i in range(max(len(close) - n, 0), len(close)):  # windows that reach past the data
        extra = [engine.score(engine.features(d))[0] for d in short[:n - len(ahead[i])]]
        ahead[i] = np.r_[ahead[i], extra]
    astro = np.sign([a.sum() for a in ahead])
    return {"200-day trend": trend, "momentum": momentum, "astrology": astro}


def measure(close: pd.Series, signal: np.ndarray, n: int, since: str) -> dict:
    """Separate, non-overlapping windows. Long when UP, cash when DOWN, costs on every switch."""
    first = int(close.index.searchsorted(pd.Timestamp(since)))
    starts = list(range(first, len(close) - n, n))  # every window, so the returns stay continuous
    called = [i for i in starts if signal[i] != 0]  # NO VIEW is held as cash and not scored
    went_up = np.array([close.iloc[i + n] > close.iloc[i] for i in called])
    said_up = np.array([signal[i] > 0 for i in called])
    ret = close.pct_change().to_numpy()[starts[0] + 1:starts[-1] + n + 1]
    hold = np.concatenate([np.full(n, signal[i] > 0) for i in starts])
    return {"windows": len(called), "hit": round(float((said_up == went_up).mean() * 100), 1),
            "always_up": round(float(went_up.mean() * 100), 1),
            "cagr": backtest.long_flat(ret, hold)["cagr"],
            "buy_hold": backtest.long_flat(ret, np.ones(len(ret), bool))["cagr"]}


def ranges(close: pd.Series) -> list[dict]:
    """How far, not which way: a band meant to hold 8 moves in 10, built from past prices only."""
    vol = close.pct_change().ewm(alpha=0.06, min_periods=60).std()  # recent days count most
    out = []
    for horizon, n in HORIZONS.items():
        unit = vol * np.sqrt(n)
        actual = (close.shift(-n) / close - 1).abs()
        # the multiplier at each close comes only from windows that had already finished
        width = unit * (actual / unit).shift(n).expanding(250).quantile(0.8)
        done = actual.notna() & width.notna()
        inside = (actual <= width)[done]
        recent = inside[inside.index >= backtest.SPLIT]
        now, last = float(width.iloc[-1]), float(close.iloc[-1])
        if np.isnan(now):  # too little history for this time frame
            continue
        out.append({"horizon": horizon, "to": str(next_sessions(close.index[-1].date(), n)[-1]),
                    "low": round(last * (1 - now)), "high": round(last * (1 + now)), "pct": round(now * 100, 2),
                    "held_all": round(float(inside.mean() * 100), 1),
                    "held_recent": round(float(recent.mean() * 100), 1) if len(recent) else None})
    return out


def run(bars: pd.DataFrame, log: list | None = None, now: datetime | None = None) -> dict:
    """now (IST): a signal is recorded as live only before its first session opens."""
    close = bars["close"]
    scores = np.array([engine.score(engine.features(d.date()))[0] for d in close.index])
    asof = close.index[-1].date()
    out = {"asof": str(asof), "close": round(float(close.iloc[-1]), 2), "rows": [], "ranges": ranges(close)}
    log = list(log or [])
    seen = {(x["asof"], x["horizon"], x["method"]) for x in log}
    for horizon, n in HORIZONS.items():
        days = next_sessions(asof, n)
        for method, sig in signals(close, scores, n).items():
            old, new = measure(close, sig, n, "2008-01-01"), measure(close, sig, n, backtest.SPLIT)
            edge = all(m["hit"] > m["always_up"] and m["cagr"] > m["buy_hold"] for m in (old, new))
            word = "UP" if sig[-1] > 0 else "DOWN" if sig[-1] < 0 else "NO VIEW"
            last = [i for i in range(len(close) - 1 - n, -1, -n)][:8]
            prior = [{"from": str(close.index[i].date()), "to": str(close.index[i + n].date()),
                      "said": "UP" if sig[i] > 0 else "DOWN" if sig[i] < 0 else "NO VIEW",
                      "move": round(float(close.iloc[i + n] / close.iloc[i] - 1) * 100, 2)} for i in last]
            row = {"horizon": horizon, "method": method, "signal": word, "from": str(days[0]),
                   "to": str(days[-1]), "all": old, "recent": new, "edge": edge, "prior": prior}
            out["rows"].append(row)
            if (str(asof), horizon, method) not in seen and word != "NO VIEW" and (
                    now is None or now < datetime.combine(days[0], time(9, 15))):
                log.append({"asof": str(asof), "horizon": horizon, "method": method, "signal": word,
                            "to": str(days[-1]), "start": out["close"], "move": None})
    levels = {str(d.date()): float(v) for d, v in close.items()}
    for x in log:
        if x["move"] is None and x["to"] in levels:
            x["move"] = round((levels[x["to"]] / x["start"] - 1) * 100, 2)
    out["log"] = log
    return out
