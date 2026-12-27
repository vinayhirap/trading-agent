"""
Three quarterly portfolio rules. SETTINGS AND PASS CONDITIONS FIXED ON 27 DEC 2026, BEFORE ANY RUN.
Changing them after seeing a result makes the result worthless.

Universe: the 200 most traded NSE company shares at each month end (delisted ones included).
Decide at the last close of March, June, September and December; trade at the next open.
  low_vol        least volatile daily returns over 252 days
  risk_momentum  6 and 12 month return, each divided by volatility (the idea of NSE's momentum indices)
  mom_lowvol     sum of the ranks on 12-month momentum (skipping the latest month) and on low volatility
Keep a holding while it ranks in the best 20, fill free places from the top. Stop 15% below entry.

Sizing "limits" (THE ONE THAT DECIDES): 3 shares, each risking at most 2% of the account.
Sizing "full" (3 shares) and "full10" (10 shares): all money invested, for information. They break
the owner's limits.

PASS: beats NIFTY 50 with dividends in BOTH halves after charges, worst fall no deeper than NIFTY's,
at least 30 trades and a positive average trade. A pass earns paper trading only.
"""
import numpy as np
import pandas as pd

from src.risk.costs import leg_charges

RULES = ("low_vol", "risk_momentum", "mom_lowvol")
SIZING = {"limits": (3, 0.02 / 0.15), "full": (3, 1 / 3), "full10": (10, 1 / 10)}   # shares, part of equity each
STOP, KEEP_RANK, SLIPPAGE, WARMUP, GONE_AFTER, MIN_TRADES = 0.15, 20, 0.001, 252, 20, 30


def measures(close: pd.DataFrame) -> dict:
    """Wide frames (day x share). Every value uses that day's close and earlier only."""
    def own_days(fn):
        return pd.DataFrame({s: fn(close[s].dropna()) for s in close}).reindex(close.index)

    return {
        "vol": own_days(lambda c: c.pct_change().rolling(252).std() * np.sqrt(252)),
        "r6": own_days(lambda c: c / c.shift(126) - 1),
        "r12": own_days(lambda c: c / c.shift(252) - 1),
        "r12_1": own_days(lambda c: c.shift(21) / c.shift(252) - 1),
    }


def rank(rule: str, m: dict, day, members: list) -> list:
    """Best first."""
    f = pd.DataFrame({k: v.loc[day].reindex(members) for k, v in m.items()}).dropna()
    f = f[f["vol"] > 0]
    if rule == "low_vol":
        score = -f["vol"]
    elif rule == "risk_momentum":
        a, b = f["r6"] / f["vol"], f["r12"] / f["vol"]
        score = (a - a.mean()) / a.std() + (b - b.mean()) / b.std()
    elif rule == "mom_lowvol":
        score = f["r12_1"].rank() + (-f["vol"]).rank()
    else:
        raise ValueError(rule)
    return list(score.sort_values(ascending=False, kind="stable").index)


def quarter_ends(days: pd.DatetimeIndex) -> set:
    last = pd.Series(days, index=days).groupby(days.to_period("Q")).max()
    return set(last.iloc[:-1])          # the final quarter may not be over


def backtest(rule: str, sizing: str, bars: dict, m: dict, members: dict, capital: float):
    """
    bars: {"open"|"low"|"close": wide frame}. members: {decision day: shares}.
    Fractional shares: the question is whether the rule works, not what Rs 10,000 can buy.
    """
    slots, part = SIZING[sizing]
    days, names = bars["close"].index, list(bars["close"].columns)
    o, l, c = (bars[k].to_numpy() for k in ("open", "low", "close"))
    col = {s: i for i, s in enumerate(names)}
    cash, held, trades, equity, plan, invested = capital, {}, [], [], None, []

    def sell(s, price, reason):
        nonlocal cash
        p = held.pop(s)
        fill = price * (1 - SLIPPAGE)
        fee = leg_charges(fill, p["qty"], "SELL")["total"]
        cash += fill * p["qty"] - fee
        trades.append({"symbol": s, "reason": reason, "pnl": (fill - p["entry"]) * p["qty"] - fee - p["fee"]})

    for t, day in enumerate(days):
        for s in list(held):
            i = col[s]
            if not np.isnan(o[t, i]) and l[t, i] <= held[s]["stop"]:
                sell(s, min(o[t, i], held[s]["stop"]), "stop")
        if plan is not None:
            for s in list(held):
                if s not in plan[:KEEP_RANK] and not np.isnan(o[t, col[s]]):
                    sell(s, o[t, col[s]], "rank")
            value = cash + sum(p["qty"] * p["last"] for p in held.values())
            for s in plan:
                if len(held) >= slots:
                    break
                i = col[s]
                if s in held or np.isnan(o[t, i]):
                    continue
                fill = o[t, i] * (1 + SLIPPAGE)
                spend = min(value * part, cash / 1.005)
                if spend < 500:
                    break
                qty = spend / fill
                fee = leg_charges(fill, qty, "BUY")["total"]
                cash -= spend + fee
                held[s] = {"qty": qty, "entry": fill, "stop": fill * (1 - STOP), "fee": fee,
                           "last": fill, "silent": 0}
                if l[t, i] <= held[s]["stop"]:
                    sell(s, held[s]["stop"], "stop")
            plan = None
        for s in list(held):
            price = c[t, col[s]]
            if np.isnan(price):
                held[s]["silent"] += 1
                if held[s]["silent"] >= GONE_AFTER:
                    sell(s, held[s]["last"], "stopped trading")
            else:
                held[s].update(last=price, silent=0)
        worth = sum(p["qty"] * p["last"] for p in held.values())
        equity.append(cash + worth)
        invested.append(worth / (cash + worth))
        if day in members:
            plan = rank(rule, m, day, members[day])
    return pd.Series(equity, index=days), trades, float(np.mean(invested[WARMUP:]))


def stats(curve: pd.Series) -> dict:
    years = (curve.index[-1] - curve.index[0]).days / 365.25
    return {"cagr_pct": round(((curve.iloc[-1] / curve.iloc[0]) ** (1 / years) - 1) * 100, 2),
            "worst_fall_pct": round(float((curve / curve.cummax() - 1).min()) * 100, 1)}


def judge(equity: pd.Series, bench: pd.Series, trades: list) -> dict:
    e = equity.iloc[WARMUP:]
    b = bench.reindex(e.index).ffill()
    half = len(e) // 2
    periods = {name: {"rule": stats(e.iloc[a:z]), "nifty": stats(b.iloc[a:z])}
               for name, a, z in (("first_half", 0, half + 1), ("second_half", half, len(e)),
                                  ("whole", 0, len(e)))}
    average = sum(t["pnl"] for t in trades) / len(trades) if trades else 0.0
    reasons = [f"behind NIFTY in the {n.replace('_', ' ')}" for n in ("first_half", "second_half")
               if periods[n]["rule"]["cagr_pct"] <= periods[n]["nifty"]["cagr_pct"]]
    if periods["whole"]["rule"]["worst_fall_pct"] < periods["whole"]["nifty"]["worst_fall_pct"]:
        reasons.append("fell further than NIFTY")
    if len(trades) < MIN_TRADES:
        reasons.append(f"only {len(trades)} trades")
    if average <= 0:
        reasons.append("average trade loses after charges")
    return {"passed": not reasons, "reasons": reasons, "trades": len(trades), **periods}
