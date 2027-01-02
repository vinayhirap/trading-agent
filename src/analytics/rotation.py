"""Relative rotation: is a share stronger than the market, and is that strength rising or falling?

A description of the past, not a buy signal. Run `forward_test` before giving it any weight.
"""
import numpy as np
import pandas as pd

QUADRANTS = ("leading", "weakening", "lagging", "improving")


def _z(frame: pd.DataFrame, window: int) -> pd.DataFrame:
    roll = frame.rolling(window)
    return (frame - roll.mean()) / roll.std().replace(0, np.nan)


def indicators(closes: pd.DataFrame, benchmark: pd.Series, long: int = 126, short: int = 21) -> tuple:
    """(strength, momentum), both centred on 100. Uses only data up to each day."""
    ratio = closes.div(benchmark, axis=0)
    strength = _z(ratio, long)
    momentum = _z(strength.diff(short), long)
    return 100 + strength, 100 + momentum


def quadrant(strength: float, momentum: float) -> str | None:
    if not (np.isfinite(strength) and np.isfinite(momentum)):
        return None
    if strength >= 100:
        return "leading" if momentum >= 100 else "weakening"
    return "improving" if momentum >= 100 else "lagging"


def latest(closes: pd.DataFrame, benchmark: pd.Series, **kw) -> pd.DataFrame:
    s, m = indicators(closes, benchmark, **kw)
    rows = [{"symbol": c, "strength": s[c].iloc[-1], "momentum": m[c].iloc[-1],
             "quadrant": quadrant(s[c].iloc[-1], m[c].iloc[-1])} for c in closes.columns]
    return pd.DataFrame(rows).dropna().sort_values(["quadrant", "strength"], ascending=[True, False])


def liquid_mask(turnover: pd.DataFrame, top: int = 200, window: int = 63) -> pd.DataFrame:
    """The `top` most traded shares as known on each day, so later winners are not picked with hindsight."""
    typical = turnover.rolling(window, min_periods=window // 2).median()
    return typical.rank(axis=1, ascending=False) <= top


def forward_test(closes: pd.DataFrame, benchmark: pd.Series, hold: int = 21, eligible: pd.DataFrame | None = None,
                 start: str | None = None, end: str | None = None, **kw) -> pd.DataFrame:
    """Average return minus the market after each quadrant: signal on one close, entry on the next,
    non-overlapping periods, before charges. The row `all` is the control: every eligible share.
    A share that stops trading exits at its last close (optimistic). `t` is across periods; below about 3
    it may be luck."""
    s, m = indicators(closes, benchmark, **kw)
    ahead = closes.ffill(limit=hold).shift(-(hold + 1)) / closes.shift(-1) - 1
    market = benchmark.shift(-(hold + 1)) / benchmark.shift(-1) - 1
    excess = ahead.sub(market, axis=0)
    periods = {q: [] for q in (*QUADRANTS, "all")}
    for i in range(0, len(closes), hold):
        day = closes.index[i]
        if (start and day < pd.Timestamp(start)) or (end and day > pd.Timestamp(end)):
            continue
        ok = np.isfinite(excess.iloc[i]) & s.iloc[i].notna() & m.iloc[i].notna()
        if eligible is not None:
            ok &= eligible.iloc[i]
        groups: dict = {}
        for c in ok.index[ok]:
            x = excess.at[day, c]
            groups.setdefault(quadrant(s.at[day, c], m.at[day, c]), []).append(x)
            groups.setdefault("all", []).append(x)
        for q, xs in groups.items():
            periods[q].append(float(np.mean(xs)))
    rows = []
    for q, v in periods.items():
        a = np.array(v)
        t = a.mean() / a.std(ddof=1) * np.sqrt(a.size) if a.size > 2 and a.std(ddof=1) > 0 else np.nan
        rows.append({"quadrant": q, "periods": a.size, "excess_pct": a.mean() * 100 if a.size else np.nan, "t": t})
    return pd.DataFrame(rows)
