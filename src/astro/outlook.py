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


def ranges(close: pd.Series, vix: pd.Series | None = None) -> list[dict]:
    """How far, not which way: a band meant to hold 8 moves in 10, built from past data only.

    India VIX sizes the 1-week band when today's value is there: it passed the test fixed in
    docs/notes/astro_prereg.md for that time frame only."""
    recent_vol = close.pct_change().ewm(alpha=0.06, min_periods=60).std()  # recent days count most
    implied = None
    if vix is not None and len(vix) and close.index[-1] in vix.index and np.isfinite(vix[close.index[-1]]):
        implied = vix.reindex(close.index).ffill(limit=3) / 100 / np.sqrt(252)
    out = []
    for horizon, n in HORIZONS.items():
        from_vix = implied is not None and n == 5 and int(implied.notna().sum()) >= 500
        unit = (implied if from_vix else recent_vol) * np.sqrt(n)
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
                    "based_on": "India VIX" if from_vix else "recent price swings",
                    "held_all": round(float(inside.mean() * 100), 1),
                    "held_recent": round(float(recent.mean() * 100), 1) if len(recent) else None})
    return out


def run(bars: pd.DataFrame, log: list | None = None, now: datetime | None = None,
        vix: pd.Series | None = None) -> dict:
    """now (IST): a signal is recorded as live only before its first session opens."""
    close = bars["close"]
    scores = np.array([engine.score(engine.features(d.date()))[0] for d in close.index])
    asof = close.index[-1].date()
    out = {"asof": str(asof), "close": round(float(close.iloc[-1]), 2), "rows": [], "ranges": ranges(close, vix)}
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
    settle(log, close)
    out["log"] = log
    out["record"] = record(log)
    return out


def settle(log: list, close: pd.Series) -> None:
    """Fill in what happened. A target date that turns out to have had no session (a holiday declared
    late) is replaced by the N-th session that did trade, so the call does not wait for ever."""
    levels = {str(d.date()): float(v) for d, v in close.items()}
    for x in log:
        if x["move"] is not None:
            continue
        end = x["to"]
        if end not in levels:
            after = [d for d in levels if d > x["asof"]]
            n = HORIZONS[x["horizon"]]
            # three later sessions first: a day the data source is only late with will have arrived
            if len(after) < n or sum(d > x["to"] for d in after) < 3:
                continue
            end = x["to"] = after[n - 1]
        x["move"] = round((levels[end] / x["start"] - 1) * 100, 2)


def record(log: list) -> list[dict]:
    """The live score of each method: calls made before the result was known, and finished."""
    out = []
    for horizon in HORIZONS:
        for method in ("200-day trend", "momentum", "astrology"):
            done = [x for x in log if x["horizon"] == horizon and x["method"] == method and x["move"] is not None]
            out.append({"horizon": horizon, "method": method, "finished": len(done),
                        "right": sum((x["signal"] == "UP") == (x["move"] > 0) for x in done),
                        "always_up": sum(x["move"] > 0 for x in done)})
    return out


def review(bars: pd.DataFrame, log: list) -> dict:
    """What was said about the latest finished session, and what NIFTY did."""
    close = bars["close"]
    day = close.index[-1]
    before, now = float(close.iloc[-2]), float(close.iloc[-1])
    move = round((now / before - 1) * 100, 2)
    score = engine.score(engine.features(day.date()))[0]
    calls = [{"method": x["method"], "said": x["signal"], "right": (x["signal"] == "UP") == (x["move"] > 0)}
             for x in log if x["horizon"] == "1 day" and x["to"] == str(day.date()) and x["move"] is not None]
    band = next((r for r in ranges(close.iloc[:-1]) if r["horizon"] == "1 day"), None)  # earlier prices only
    return {"date": str(day.date()), "close": round(now, 2), "previous": round(before, 2), "move": move,
            "open": round(float(bars["open"].iloc[-1]), 2), "calls": calls,
            "reading": {"said": engine.direction(score), "score": score,
                        "right": None if score == 0 else (score > 0) == (move > 0)},
            "range": band and {"low": band["low"], "high": band["high"],
                               "inside": bool(band["low"] <= now <= band["high"])}}
