"""
Portfolio backtest of one rule with the live limits: 3 positions, risk-based size, charges, DP fee,
slippage, cooldown after losses. Plus the pass/fail verdict against NIFTY 50 with dividends.

The drawdown lock is NOT simulated: live, it stops trading until a person reviews.
"""
import numpy as np
import pandas as pd

from src.research.rules import GRID, STOP_ATR, features, pick
from src.risk.costs import leg_charges
from src.risk.guard import max_quantity
from src.risk.protections import entry_block

SLIPPAGE = 0.001
STALE_DAYS = 20          # no trade for this many sessions: assume it cannot be sold near its last price
STALE_HAIRCUT = 0.20     # assumption
WARMUP = 260
MIN_TRADES = 50


def simulate(prices: dict, market: pd.Series, rule: str, params: dict, eligible=None,
             capital: float = 25000, risk_pct: float = 0.01, max_positions: int = 3,
             audit: dict = None):
    """
    prices: {key: daily OHLCV}. eligible(day) -> keys allowed on a signal day (None = all).
    Returns (daily equity, closed trades, average share of the account invested).
    Pass a dict as `audit` to get the account at start and end and every day it moved 5% or more.
    """
    days = market.index
    keys = list(prices)
    feats = {k: features(prices[k], market, rule, params).reindex(days) for k in keys}
    cols = {k: {c: feats[k][c].to_numpy() for c in feats[k]} for k in keys}
    bars = {k: {c: prices[k][c].reindex(days).to_numpy(float) for c in ("open", "high", "low", "close")}
            for k in keys}
    signal_days = {}                        # day index -> keys with an entry signal
    for k in keys:
        for i in np.flatnonzero(feats[k]["entry"].to_numpy() == True):   # noqa: E712
            signal_days.setdefault(int(i), []).append(k)

    cash, held, trades, equity, invested = capital, {}, [], np.empty(len(days)), []
    last, silent = {}, {}

    def sell(k, price, i, reason):
        nonlocal cash
        pos = held.pop(k)
        fill = price * (1 - SLIPPAGE)
        fee = leg_charges(fill, pos["qty"], "SELL")["total"]
        cash += fill * pos["qty"] - fee
        trades.append({"symbol": k, "date": str(days[i].date()), "entry_date": pos["date"],
                       "pnl": (fill - pos["entry"]) * pos["qty"] - fee - pos["fee"], "reason": reason})

    jumps = []
    for i, day in enumerate(days):
        at_open = set(held)
        if i:
            for k in list(held):
                b, stop = bars[k], held[k]["stop"]
                if np.isnan(b["open"][i]):
                    silent[k] = silent.get(k, 0) + 1
                    if silent[k] >= STALE_DAYS:
                        sell(k, last[k] * (1 - STALE_HAIRCUT), i, "stopped trading")
                    continue
                silent[k] = 0
                if b["open"][i] <= stop:
                    sell(k, b["open"][i], i, "stop (gap)")
                elif cols[k]["exit"][i - 1] == True:                      # noqa: E712
                    sell(k, b["open"][i], i, "exit rule")
                elif b["low"][i] <= stop:
                    sell(k, stop, i, "stop")
            todays = signal_days.get(i - 1, [])
            if todays and len(held) < max_positions:
                allowed = set(todays) if eligible is None else eligible(days[i - 1])
                rows = {k: {c: cols[k][c][i - 1] for c in ("entry", "score", "atr", "close")} for k in todays}
                for k in pick(rows, held, allowed):
                    if len(held) >= max_positions:
                        break
                    b = bars[k]
                    if np.isnan(b["open"][i]):
                        continue
                    if entry_block(trades[-20:], capital, k, day.date(), lock=False):
                        continue
                    fill = b["open"][i] * (1 + SLIPPAGE)
                    stop = rows[k]["close"] - STOP_ATR * rows[k]["atr"]
                    if not 0 < stop < fill:
                        continue
                    value = cash + sum(p["qty"] * last.get(s, p["entry"]) for s, p in held.items())
                    qty = max_quantity(fill, stop, value, cash, risk_pct)
                    if qty < 1:
                        continue
                    fee = leg_charges(fill, qty, "BUY")["total"]
                    cash -= fill * qty + fee
                    held[k] = {"qty": qty, "entry": fill, "stop": stop, "fee": fee, "date": str(day.date())}
                    last[k] = fill
                    if b["low"][i] <= stop:
                        sell(k, stop, i, "stop")
        for k in held:
            if not np.isnan(bars[k]["close"][i]):
                last[k] = bars[k]["close"][i]
        stock = sum(p["qty"] * last[k] for k, p in held.items())
        equity[i] = cash + stock
        invested.append(stock / equity[i])
        if audit is not None and i > WARMUP and abs(equity[i] / equity[i - 1] - 1) >= 0.05:
            jumps.append({"date": str(day.date()), "change_pct": round((equity[i] / equity[i - 1] - 1) * 100, 1),
                          "shares": [{"symbol": k, "previous_close": _num(bars[k]["close"][i - 1]),
                                      "open": _num(bars[k]["open"][i]), "close": _num(bars[k]["close"][i])}
                                     for k in sorted(at_open | set(held), key=str)]})
    if audit is not None and len(days) > WARMUP:
        closed_pnl = sum(t["pnl"] for t in trades)
        audit.update(start=round(float(equity[WARMUP]), 2), end=round(float(equity[-1]), 2),
                     peak=round(float(equity[WARMUP:].max()), 2), closed_pnl=round(closed_pnl, 2),
                     open_pnl=round(float(equity[-1]) - capital - closed_pnl, 2),
                     jumps=sorted(jumps, key=lambda j: -abs(j["change_pct"]))[:5])
    return pd.Series(equity, index=days), trades, float(np.mean(invested[WARMUP:] or [0]))


def _num(x) -> float | None:
    return None if np.isnan(x) else round(float(x), 2)


def stats(curve: pd.Series) -> dict:
    years = max((curve.index[-1] - curve.index[0]).days / 365.25, 0.1)
    return {"cagr_pct": round(float((curve.iloc[-1] / curve.iloc[0]) ** (1 / years) - 1) * 100, 2),
            "max_drawdown_pct": round(float((curve / curve.cummax() - 1).min()) * 100, 2)}


def rank_ic(prices: dict, market: pd.Series, rule: str, params: dict, eligible=None, ahead: int = 20):
    """Average rank correlation between the score and the next `ahead` days, on separate periods."""
    days = market.index
    score = pd.DataFrame({k: features(df, market, rule, params)["score"].reindex(days)
                          for k, df in prices.items()})
    close = pd.DataFrame({k: df["close"].reindex(days) for k, df in prices.items()})
    opens = pd.DataFrame({k: df["open"].reindex(days) for k, df in prices.items()})
    values = []
    for i in range(WARMUP, len(days) - ahead - 1, ahead):
        keys = list(prices) if eligible is None else [k for k in eligible(days[i]) if k in score]
        pair = pd.DataFrame({"s": score.iloc[i][keys],
                             "r": close.iloc[i + ahead][keys] / opens.iloc[i + 1][keys] - 1}).dropna()
        if len(pair) >= 10:
            values.append(pair["s"].rank().corr(pair["r"].rank()))
    return round(float(np.nanmean(values)), 3) if values else None


def evaluate(prices: dict, market: pd.Series, benchmark: pd.Series, rule: str, eligible=None,
             capital: float = 25000, survivor_free: bool = False) -> dict:
    """Default setting plus neighbours. `benchmark` is a total-return series."""
    runs, audit = [], {}
    for params in GRID[rule]:
        equity, trades, exposure = simulate(prices, market, rule, params, eligible, capital,
                                            audit=None if runs else audit)
        traded = equity.iloc[WARMUP:]
        bench = benchmark.reindex(traded.index).ffill()
        half = len(traded) // 2
        halves = [{"rule": stats(a), "nifty": stats(bench.reindex(a.index))}
                  for a in (traded.iloc[:half + 1], traded.iloc[half:])]
        pnl = [t["pnl"] for t in trades]
        runs.append({"params": params, **stats(traded), "nifty": stats(bench), "halves": halves,
                     "trades": len(pnl), "expectancy_rs": round(sum(pnl) / len(pnl), 2) if pnl else 0.0,
                     "win_rate_pct": round(100 * sum(p > 0 for p in pnl) / len(pnl), 1) if pnl else None,
                     "invested_pct": round(exposure * 100, 1),
                     "from": str(traded.index[0].date()), "to": str(traded.index[-1].date())})
    main = runs[0]
    beating = sum(r["cagr_pct"] > r["nifty"]["cagr_pct"] for r in runs[1:])
    reasons = []
    if main["trades"] < MIN_TRADES:
        reasons.append(f"only {main['trades']} trades, need {MIN_TRADES}")
    if main["expectancy_rs"] <= 0:
        reasons.append("expectancy after costs is not positive")
    for name, h in zip(("first", "second"), main["halves"]):
        if h["rule"]["cagr_pct"] <= h["nifty"]["cagr_pct"]:
            reasons.append(f"behind NIFTY total return in the {name} half")
    if main["max_drawdown_pct"] < main["nifty"]["max_drawdown_pct"]:
        reasons.append("fell further than NIFTY")
    if beating < 0.75 * (len(runs) - 1):
        reasons.append(f"only {beating} of {len(runs) - 1} neighbouring settings beat NIFTY")
    if not survivor_free:
        reasons.append("data holds only today's companies, so no pass is possible")
    return {"rule": rule, "passed": not reasons, "reasons": reasons,
            "rank_ic": rank_ic(prices, market, rule, GRID[rule][0], eligible),
            "default": main, "neighbours": runs[1:], "audit": audit}
