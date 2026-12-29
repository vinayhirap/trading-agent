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
    # Added after the others had been seen. It applies the written risk rules: a stop on every position and
    # 2% of capital at risk per trade, so 2% / 10% = 20% of capital in each share. Never picked automatically.
    "safe": dict(n=3, keep=True, stop=0.10, weight=0.2, later_addition=True,
                 label="Top 3, keep, 10% stop, 20% each"),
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


def apply_stop(path: np.ndarray, stop: float) -> tuple[np.ndarray, bool]:
    """path: value per rupee put in. Once a close is `stop` below the entry, sell at the next close."""
    hit = np.nonzero(path <= 1 - stop)[0]
    if not len(hit):
        return path, False
    k = min(hit[0] + 1, len(path) - 1)
    path = path.copy()
    path[k:] = path[k]
    return path, True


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
        stopped = set()
        for slot, symbol in enumerate(chosen):
            path = closes[symbol].reindex(window, method="ffill").to_numpy(float)
            seen = path[~np.isnan(path)]
            if len(seen):
                path = path / seen[-1] * (1 + fwd[symbol])
                slots[slot] = np.where(np.isnan(path), 1.0, path)
                if rule.get("stop"):
                    slots[slot], out_early = apply_stop(slots[slot], rule["stop"])
                    stopped |= {symbol} if out_early else set()
            slots[slot] -= cost * (symbol not in held)       # charges only on newly bought shares
        value = level * (1 + rule.get("weight", 1 / rule["n"]) * (slots - 1).sum(axis=0))
        days.extend(window)
        values.extend(value)
        level, held = float(value[-1]), [s for s in chosen if s not in stopped]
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
    """oos: one table (date, symbol, score, fwd{h}) or one per weekly grid; every start day of each is tested.
    panel supplies volatility and market breadth for all those dates."""
    extra = panel.loc[panel["in_universe"], ["date", "symbol", "vol21", "breadth"]].drop_duplicates(["date", "symbol"])
    grids = [o.merge(extra, on=["date", "symbol"]).rename(columns={f"fwd{h}": "fwd", "vol21": "vol"})
             for o in ([oos] if isinstance(oos, pd.DataFrame) else oos)]

    def middle(found):
        cagr = [x["cagr_pct"] for x in found if x["cagr_pct"] is not None]
        fall = [x["max_dd_pct"] for x in found if x["max_dd_pct"] is not None]
        return {"cagr_pct": round(float(np.median(cagr)), 1) if cagr else None,
                "max_dd_pct": max(fall) if fall else None}
    out = {}
    for key, rule in VARIANTS.items():
        size = capital * rule.get("weight", 1 / rule["n"])
        curves = [simulate(rows, h, step, rule, cost_of(size), closes, calendar, o)
                  for rows in grids for o in range(h // step)]
        parts = {}
        for name, cut in (("early", lambda c: c[c.index < SPLIT]), ("later", lambda c: c[c.index >= SPLIT])):
            parts[name] = middle([stats(cut(c)) for c in curves])
        parts["all"] = middle([stats(c) for c in curves])
        out[key] = {"label": rule["label"], "positions": rule["n"],
                    "later_addition": rule.get("later_addition", False), **parts}
    eligible = {k: v for k, v in out.items() if v["positions"] <= 3 and not v["later_addition"]}
    chosen = max(eligible, key=lambda k: (eligible[k]["early"]["cagr_pct"] or 0) / max(eligible[k]["early"]["max_dd_pct"] or 0, 1))
    market = bench.reindex(calendar, method="ffill")
    market = market[market.index >= min(g["date"].min() for g in grids)].dropna()
    return {"chosen": chosen, "variants": out, "split": str(SPLIT.date()),
            "nifty": {"early": stats(market[market.index < SPLIT]), "later": stats(market[market.index >= SPLIT]),
                      "all": stats(market)}}


LIVE_RULES = ("top3", "top3_keep", "safe")      # plain replacement, the keep rule, and the risk-rule version


def _live_move(series, calendar, i: int, h: int, stop, opens=None):
    """(return since the next open, as in the backtest, whether the stop sold it) over the period that began on day i."""
    if series is None or i + 1 >= len(calendar):
        return None, False
    window = calendar[i + 1:min(i + h, len(calendar) - 1) + 1]
    path = series.reindex(window, method="ffill").to_numpy(float)
    if not len(path) or not path[0] > 0 or np.isnan(path).any():
        return None, False
    entry = np.nan if opens is None else opens.get(window[0], np.nan)
    path = path / (entry if entry > 0 else path[0])
    path, sold = apply_stop(path, stop) if stop else (path, False)
    return float(path[-1] - 1), sold


def live_update(path, now: pd.DataFrame, horizon: str, h: int, cost: float, closes: dict,
                calendar: pd.DatetimeIndex, cost_of=None, capital=None, opens=None) -> dict:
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
            if held and rule.get("stop"):
                i = calendar.searchsorted(last)
                held = [s for s in held if not _live_move(closes.get(s), calendar, i, h, rule["stop"], (opens or {}).get(s))[1]]
            chosen = pick(now, held, rule)
            added = pd.DataFrame([(today, horizon, key, s, int(s not in held)) for s in chosen], columns=cols)
            book = added if book.empty else pd.concat([book, added], ignore_index=True)
            mine = book[(book["horizon"] == horizon) & (book["rule"] == key)]

        if cost_of:
            cost_now = cost_of(capital * rule.get("weight", 1 / rule["n"]))
        else:
            cost_now = cost
        closed, holdings, left = [], [], 0
        for asof, g in mine.groupby("asof"):
            i = calendar.searchsorted(asof)
            done = i + h < len(calendar)
            returns, shares = [], []
            for r in g.itertuples():
                move, sold = _live_move(closes.get(r.symbol), calendar, i, h, rule.get("stop"),
                                        (opens or {}).get(r.symbol))
                shares.append({"symbol": r.symbol, "stopped": sold,
                               "move_pct": None if move is None else round(move * 100, 1)})
                if move is not None:
                    returns.append(move - cost_now * r.new)
            if done and returns:
                closed.append(sum(returns) * rule.get("weight", 1 / rule["n"]))      # the rest is cash
            elif not done:
                holdings, left = shares, int(i + h - len(calendar) + 1)
        total = float(np.prod([1 + r for r in closed]) - 1) if closed else None
        out[key] = {"label": rule["label"], "closed": len(closed),
                    "total_pct": None if total is None else round(total * 100, 1),
                    "since": str(mine["asof"].min().date()) if len(mine) else None,
                    "holdings": holdings, "days_left": left}
    from src.ml.engine import write_atomic        # engine imports this module
    write_atomic(path, book.to_csv(index=False))
    return out
