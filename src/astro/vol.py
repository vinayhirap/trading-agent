"""How far NIFTY may move, and whether the sky adds anything to that. Method fixed in
docs/notes/astro_prereg.md before the first run."""
import numpy as np
import pandas as pd

from src.astro import engine
from src.astro.backtest import SPLIT

METHODS = ("current", "range", "vix", "blend")


def range_variance(bars: pd.DataFrame) -> pd.Series:
    """Garman-Klass variance inside the day plus the squared opening gap."""
    o, h, low, c = (np.log(bars[k]) for k in ("open", "high", "low", "close"))
    inside = 0.5 * (h - low) ** 2 - (2 * np.log(2) - 1) * (c - o) ** 2
    return inside.clip(lower=0) + (o - c.shift()) ** 2


def scales(bars: pd.DataFrame, vix: pd.Series, n: int) -> pd.DataFrame:
    """One volatility estimate per method, each using only what was known at that day's close."""
    close = bars["close"]
    rv = range_variance(bars)
    implied = vix.reindex(close.index).ffill(limit=3) / 100 / np.sqrt(252)
    out = pd.DataFrame(index=close.index)
    out["current"] = close.pct_change().ewm(alpha=0.06, min_periods=60).std()
    out["range"] = np.sqrt(rv.ewm(alpha=0.06, min_periods=60).mean())
    out["vix"] = implied
    x = pd.DataFrame({"one": 1.0, "d": rv, "w": rv.rolling(5).mean(), "m": rv.rolling(22).mean(),
                      "v": implied ** 2})
    move = close.pct_change()
    coming = (move ** 2).rolling(n).mean().shift(-n)        # mean daily variance of the next n sessions
    blend = pd.Series(np.nan, index=close.index)
    ready = x.notna().all(axis=1)
    for year in sorted(set(close.index.year)):
        first = close.index.searchsorted(pd.Timestamp(year=year, month=1, day=1))
        past = np.zeros(len(close), bool)
        past[:max(first - n, 0)] = True                     # their n sessions ended before this year
        past &= (ready & coming.notna()).to_numpy()
        now = ready.to_numpy() & (close.index.year == year)
        if past.sum() < 250 or not now.any():
            continue
        beta = np.linalg.lstsq(x[past].to_numpy(), coming[past].to_numpy(), rcond=None)[0]
        blend[now] = np.sqrt(np.maximum(x[now].to_numpy() @ beta, 0.1 * coming[past].mean()))
    out["blend"] = blend
    return out


def actual_move(close: pd.Series, n: int) -> pd.Series:
    return (close.shift(-n) / close - 1).abs()


def half_width(close: pd.Series, s: pd.Series, n: int, need: int = 500) -> pd.Series:
    ratio = actual_move(close, n) / s
    return s * ratio.shift(n).expanding(need).quantile(0.8)      # shift: finished windows only


def judge(width: pd.Series, move: pd.Series, used: pd.Series) -> dict:
    out = {}
    for name, part in (("old", used & (used.index < SPLIT)), ("new", used & (used.index >= SPLIT))):
        w, a = width[part], move[part]
        out[name] = {"days": int(part.sum()), "score": float((2 * w + 10 * (a - w).clip(lower=0)).mean() * 100),
                     "held": float((a <= w).mean() * 100), "width": float(w.mean() * 100)}
    return out


def compare_ranges(bars: pd.DataFrame, vix: pd.Series, n: int) -> dict:
    close = bars["close"]
    s = scales(bars, vix, n)
    move = actual_move(close, n)
    widths = {m: half_width(close, s[m], n) for m in METHODS}
    used = move.notna() & pd.DataFrame(widths).notna().all(axis=1)       # same days for every method
    table = {m: judge(widths[m], move, used) for m in METHODS}
    base = table["current"]
    passed = [m for m in METHODS[1:] if all(table[m][p]["score"] <= 0.97 * base[p]["score"]
                                            and 75 <= table[m][p]["held"] <= 85 for p in ("old", "new"))]
    return {"table": table, "passed": passed,
            "use": min(passed, key=lambda m: table[m]["old"]["score"]) if passed else "current",
            "best_old": min(METHODS, key=lambda m: table[m]["old"]["score"])}


def sky_table(days: pd.DatetimeIndex) -> pd.DataFrame:
    rows = [engine.features(d.date()) for d in days]
    frame = pd.DataFrame(rows, index=days).drop(columns=["weekday", "sun_sign"])
    frame["paksha_day"] = frame.pop("tithi").astype(str)
    return pd.get_dummies(frame.astype(str), dtype=float)


def multipliers(ratio: np.ndarray, x: np.ndarray, years: np.ndarray, penalty: float = 10.0) -> np.ndarray:
    """Predicted size relative to usual, each year fitted on earlier years only."""
    out = np.full(len(ratio), np.nan)
    for year in np.unique(years):
        past, now = (years < year) & np.isfinite(ratio), years == year
        if past.sum() < 500:
            continue
        mean_x, mean_y = x[past].mean(axis=0), ratio[past].mean()
        a = x[past] - mean_x
        beta = np.linalg.solve(a.T @ a + penalty * np.eye(x.shape[1]), a.T @ (ratio[past] - mean_y))
        out[now] = np.clip((mean_y + (x[now] - mean_x) @ beta) / mean_y, 0.5, 2.0)
    return out


def sky_and_size(bars: pd.DataFrame, vix: pd.Series, method: str, controls: int = 20, seed: int = 11) -> dict:
    close = bars["close"]
    s = scales(bars, vix, 1)[method]
    move = actual_move(close, 1)
    have = s.notna()
    close, s, move = close[have], s[have], move[have]
    # the sky and weekday of the session being predicted (the next one)
    ahead = close.index[1:].append(pd.DatetimeIndex([close.index[-1] + pd.offsets.BDay()]))
    weekday = pd.get_dummies(ahead.dayofweek, dtype=float).to_numpy()
    sky = sky_table(ahead).to_numpy()
    ratio = (move / s).to_numpy()
    years = close.index.year.to_numpy()
    shifts = np.random.default_rng(seed).integers(400, 3000, controls)

    def width_for(features):
        m = pd.Series(multipliers(ratio, features, years), index=close.index)
        scaled = s * m
        return half_width(close, scaled, 1)

    plain = width_for(weekday)
    real = width_for(np.hstack([weekday, sky]))
    fake = [width_for(np.hstack([weekday, np.roll(sky, k, axis=0)])) for k in shifts]
    used = move.notna() & plain.notna() & real.notna()
    for f in fake:
        used &= f.notna()
    a, b = judge(plain, move, used), judge(real, move, used)
    others = [judge(f, move, used) for f in fake]
    beaten = {p: sum(b[p]["score"] < o[p]["score"] for o in others) for p in ("old", "new")}
    return {"weekday_only": a, "with_sky": b, "beat_made_up_skies": beaten, "controls": controls,
            "passed": bool(all(b[p]["score"] < a[p]["score"] and beaten[p] >= controls - 1 for p in ("old", "new")))}
