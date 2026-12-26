"""
Ways of turning a ranking into holdings, compared under one simulator.

The list of variants was written before it was run. A variant is chosen on 2012-2019 only
and 2020 onward is shown beside it, so the choice cannot use the later years.
"""
import numpy as np
import pandas as pd

SPLIT = pd.Timestamp("2020-01-01")
VARIANTS = {
    "top3": dict(n=3, label="Top 3"),
    "top3_keep": dict(n=3, keep=True, label="Top 3, keep while in best tenth"),
    "top3_market": dict(n=3, market=True, label="Top 3, cash in weak market"),
    "top3_calm": dict(n=3, calm=True, label="Top 3, skip most volatile third"),
    "top3_all": dict(n=3, keep=True, market=True, calm=True, label="Top 3, all three rules"),
    "top10": dict(n=10, label="10 shares"),
    "top10_all": dict(n=10, keep=True, market=True, calm=True, label="10 shares, all three rules"),
}


def pick(day: pd.DataFrame, held: list, rule: dict) -> list:
    """day: universe rows for one date with score, vol (percentile) and breadth."""
    if rule.get("market") and day["breadth"].iloc[0] < 0.5:     # most shares are below their 200-day average
        return []
    pool = day[day["vol"] <= 2 / 3] if rule.get("calm") else day
    pool = pool.sort_values("score", ascending=False)
    kept = []
    if rule.get("keep"):
        best = set(pool["symbol"].head(max(int(len(day) * 0.1), rule["n"])))
        kept = [s for s in held if s in best]
    fresh = [s for s in pool["symbol"] if s not in kept]
    return (kept + fresh)[:rule["n"]]


def simulate(rows: pd.DataFrame, h: int, step: int, rule: dict, cost: float, closes: dict,
             calendar: pd.DatetimeIndex, offset: int = 0) -> pd.Series:
    """Daily account value. Rebalance every h market days; cash earns nothing."""
    dates = np.sort(rows["date"].unique())[offset::h // step]
    groups = dict(tuple(rows[rows["date"].isin(dates)].groupby("date")))
    level, held, days, values = 1.0, [], [], []
    for d in dates:
        day = groups[d].dropna(subset=["fwd", "score"])
        i = calendar.searchsorted(d)
        if len(day) < 50 or i + h >= len(calendar):
            continue
        chosen = pick(day, held, rule)
        window = calendar[i + 1:i + h + 1]
        fwd = day.set_index("symbol")["fwd"]
        slots = np.ones((rule["n"], h))                      # an empty slot stays in cash
        for slot, symbol in enumerate(chosen):
            path = closes[symbol].reindex(window, method="ffill").to_numpy(float)
            seen = path[~np.isnan(path)]
            if len(seen):
                path = path / seen[-1] * (1 + fwd[symbol])
                slots[slot] = np.where(np.isnan(path), 1.0, path)
            slots[slot] -= cost * (symbol not in held)       # charges only on newly bought shares
        value = level * slots.mean(axis=0)
        days.extend(window)
        values.extend(value)
        level, held = float(value[-1]), chosen
    return pd.Series(values, index=pd.DatetimeIndex(days), dtype=float)


def stats(curve: pd.Series) -> dict:
    """Yearly growth and worst fall of one stretch, restarted at 1."""
    if len(curve) < 250:
        return {"cagr_pct": None, "max_dd_pct": None}
    c = curve / curve.iloc[0]
    years = len(c) / 250
    return {"cagr_pct": round(float(c.iloc[-1] ** (1 / years) - 1) * 100, 1),
            "max_dd_pct": round(float((1 - c / c.cummax().clip(lower=1)).max()) * 100, 1)}


def compare(oos, panel, h, step, capital, cost_of, closes, calendar, bench) -> dict:
    """oos has date, symbol, score, fwd{h}; panel supplies volatility and market breadth."""
    extra = panel.loc[panel["in_universe"], ["date", "symbol", "vol21", "breadth"]]
    rows = oos.merge(extra, on=["date", "symbol"]).rename(columns={f"fwd{h}": "fwd", "vol21": "vol"})
    offsets = sorted({0, (h // step) // 3, 2 * (h // step) // 3})
    out = {}
    for key, rule in VARIANTS.items():
        curves = [simulate(rows, h, step, rule, cost_of(capital / rule["n"]), closes, calendar, o)
                  for o in offsets]
        parts = {}
        for name, cut in (("early", lambda c: c[c.index < SPLIT]), ("later", lambda c: c[c.index >= SPLIT])):
            s = [stats(cut(c)) for c in curves]
            parts[name] = {"cagr_pct": round(float(np.median([x["cagr_pct"] for x in s])), 1),
                           "max_dd_pct": max(x["max_dd_pct"] for x in s)}
        out[key] = {"label": rule["label"], "positions": rule["n"], **parts}
    eligible = {k: v for k, v in out.items() if v["positions"] <= 3}        # the owner's position limit
    chosen = max(eligible, key=lambda k: eligible[k]["early"]["cagr_pct"] / max(eligible[k]["early"]["max_dd_pct"], 1))
    market = bench.reindex(calendar, method="ffill")
    market = market[market.index >= rows["date"].min()].dropna()
    return {"chosen": chosen, "variants": out, "split": str(SPLIT.date()),
            "nifty": {"early": stats(market[market.index < SPLIT]), "later": stats(market[market.index >= SPLIT])}}


LIVE_RULES = ("top3", "top3_keep")      # the rule under test, and plain replacement to compare it with


def live_update(path, now: pd.DataFrame, horizon: str, h: int, cost: float, closes: dict,
                calendar: pd.DatetimeIndex) -> dict:
    """Forward test: decide holdings when a period is over, record them, and score the finished ones.

    Nothing already written is changed, so a later model cannot rewrite its own history.
    now: today's universe rows with symbol, score, vol and breadth.
    """
    cols = ["asof", "horizon", "rule", "symbol", "new"]
    book = pd.read_csv(path, parse_dates=["asof"]) if path.exists() else pd.DataFrame(columns=cols)
    today, out = calendar[-1], {}
    for key in LIVE_RULES:
        rule = VARIANTS[key]
        mine = book[(book["horizon"] == horizon) & (book["rule"] == key)]
        last = mine["asof"].max() if len(mine) else None
        if last is None or len(calendar) - 1 - calendar.searchsorted(last) >= h:
            held = list(mine.loc[mine["asof"] == last, "symbol"]) if len(mine) else []
            chosen = pick(now, held, rule)
            added = pd.DataFrame([(today, horizon, key, s, int(s not in held)) for s in chosen], columns=cols)
            book = added if book.empty else pd.concat([book, added], ignore_index=True)
            mine = book[(book["horizon"] == horizon) & (book["rule"] == key)]

        closed, holdings, left = [], [], 0
        for asof, g in mine.groupby("asof"):
            i = calendar.searchsorted(asof)
            done = i + h < len(calendar)
            returns, shares = [], []
            for r in g.itertuples():
                s = closes.get(r.symbol)
                move = None
                if s is not None and i + 1 < len(calendar):
                    a, b = s.asof(calendar[i + 1]), s.asof(calendar[min(i + h, len(calendar) - 1)])
                    if a == a and b == b and a > 0:
                        move = float(b / a - 1)
                shares.append({"symbol": r.symbol, "move_pct": None if move is None else round(move * 100, 1)})
                if move is not None:
                    returns.append(move - cost * r.new)
            if done and returns:
                closed.append(sum(returns) / rule["n"])          # an empty slot earns nothing
            elif not done:
                holdings, left = shares, int(i + h - len(calendar) + 1)
        total = float(np.prod([1 + r for r in closed]) - 1) if closed else None
        out[key] = {"label": rule["label"], "closed": len(closed),
                    "total_pct": None if total is None else round(total * 100, 1),
                    "since": str(mine["asof"].min().date()) if len(mine) else None,
                    "holdings": holdings, "days_left": left}
    path.parent.mkdir(parents=True, exist_ok=True)
    book.to_csv(path, index=False)
    return out
