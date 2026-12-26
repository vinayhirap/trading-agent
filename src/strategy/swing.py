"""
Swing rule for NSE cash shares and its portfolio backtest.

The rule is fixed and deliberately simple. Do not tune it until it passes on the
same data: that only fits the past.

Entry (decided on a closed candle, filled at the next open):
  NIFTY 50 above its 200-day average; close > 50-day > 200-day average;
  close at a new 20-day closing high; 6-month return above NIFTY's;
  median daily turnover of at least Rs 10 crore.
Exit: stop 2 x ATR below entry, or a close below the 50-day average (next open).
"""
import pandas as pd

from src.risk.costs import leg_charges
from src.risk.guard import max_quantity

MIN_TURNOVER = 10e7
STOP_ATR = 2.0
SLIPPAGE = 0.001
MIN_TRADES = 50
GONE_AFTER = 20


def signals(df: pd.DataFrame, index_close: pd.Series) -> pd.DataFrame:
    """One row per day. Every value uses that day's close and earlier only."""
    c, h, l = df["close"], df["high"], df["low"]
    market = index_close.reindex(df.index).ffill()
    atr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()],
                    axis=1).max(axis=1).rolling(14).mean()
    sma50, sma200 = c.rolling(50).mean(), c.rolling(200).mean()
    strength = (c / c.shift(126)) - (market / market.shift(126))
    entry = ((market > market.rolling(200).mean())
             & (c > sma50) & (sma50 > sma200)
             & (c > c.shift().rolling(20).max())
             & (strength > 0)
             & ((c * df["volume"]).rolling(20).median() >= MIN_TURNOVER))
    return pd.DataFrame({"entry": entry, "exit": c < sma50, "atr": atr,
                         "strength": strength, "close": c}, index=df.index)


def backtest(prices: dict, index_close: pd.Series, capital: float,
             risk_pct: float = 0.01, max_positions: int = 3,
             allowed: dict | None = None) -> tuple[pd.Series, list]:
    """
    Returns (daily account value, closed trades), net of charges and slippage.
    allowed: per symbol, the days (True/False over index_close.index) it may be bought on.
    """
    days = index_close.index
    sig = {s: signals(df, index_close).reindex(days) for s, df in prices.items()}
    bars = {s: df.reindex(days) for s, df in prices.items()}
    cash, held, trades, equity, last = capital, {}, [], {}, {}
    silent: dict = {}   # held shares: sessions in a row without a price

    def sell(sym, price, day, reason):
        nonlocal cash
        pos = held.pop(sym)
        fill = price * (1 - SLIPPAGE)
        fee = leg_charges(fill, pos["qty"], "SELL")["total"]
        cash += fill * pos["qty"] - fee
        pnl = (fill - pos["entry"]) * pos["qty"] - fee - pos["fee"]
        trades.append({"symbol": sym, "entry_date": pos["date"], "exit_date": day,
                       "pnl": pnl, "reason": reason})

    for i, day in enumerate(days):
        if i:
            prev = days[i - 1]
            for sym in list(held):
                bar = bars[sym].loc[day]
                if pd.isna(bar["open"]):
                    continue
                stop = held[sym]["stop"]
                if bar["open"] <= stop:
                    sell(sym, bar["open"], day, "stop (gap)")
                elif sig[sym].at[prev, "exit"] == True:          # noqa: E712 (NaN-safe)
                    sell(sym, bar["open"], day, "below 50-day average")
                elif bar["low"] <= stop:
                    sell(sym, stop, day, "stop")
            wanted = [s for s in prices if s not in held and sig[s].at[prev, "entry"] == True   # noqa: E712
                      and (allowed is None or allowed[s].at[prev])]
            for sym in sorted(wanted, key=lambda s: -sig[s].at[prev, "strength"]):
                if len(held) >= max_positions:
                    break
                bar = bars[sym].loc[day]
                if pd.isna(bar["open"]):
                    continue
                fill = bar["open"] * (1 + SLIPPAGE)
                stop = sig[sym].at[prev, "close"] - STOP_ATR * sig[sym].at[prev, "atr"]
                if not 0 < stop < fill:
                    continue
                value = cash + sum(p["qty"] * last.get(s, p["entry"]) for s, p in held.items())
                qty = max_quantity(fill, stop, value, cash, risk_pct)
                if qty < 1:
                    continue
                fee = leg_charges(fill, qty, "BUY")["total"]
                cash -= fill * qty + fee
                held[sym] = {"qty": qty, "entry": fill, "stop": stop, "fee": fee, "date": day}
                if bar["low"] <= stop:                            # stopped on the entry day
                    sell(sym, stop, day, "stop")
        for sym in prices:
            if pd.notna(bars[sym].at[day, "close"]):
                last[sym] = bars[sym].at[day, "close"]
        for sym in list(held):
            silent[sym] = silent.get(sym, 0) + 1 if pd.isna(bars[sym].at[day, "close"]) else 0
            if silent[sym] >= GONE_AFTER:       # delisted or suspended: close at the last price seen
                sell(sym, last[sym], day, "stopped trading")
                silent[sym] = 0
        equity[day] = cash + sum(p["qty"] * last.get(s, p["entry"]) for s, p in held.items())
    return pd.Series(equity, dtype=float), trades


def _stats(curve: pd.Series) -> dict:
    years = max((curve.index[-1] - curve.index[0]).days / 365.25, 0.1)
    return {"return_pct": round((curve.iloc[-1] / curve.iloc[0] - 1) * 100, 2),
            "cagr_pct": round(((curve.iloc[-1] / curve.iloc[0]) ** (1 / years) - 1) * 100, 2),
            "max_drawdown_pct": round((curve / curve.cummax() - 1).min() * 100, 2)}


def judge(equity: pd.Series, index_close: pd.Series, trades: list) -> dict:
    """Pass needs: enough trades, and beating NIFTY in BOTH halves with positive expectancy."""
    traded = equity.iloc[200:]                       # the first 200 days only warm up
    half = len(traded) // 2
    periods = {}
    for name, part in (("first_half", traded.iloc[:half + 1]), ("second_half", traded.iloc[half:])):
        periods[name] = {"rule": _stats(part), "nifty": _stats(index_close.reindex(part.index))}
    expectancy = sum(t["pnl"] for t in trades) / len(trades) if trades else 0.0
    reasons = []
    if len(trades) < MIN_TRADES:
        reasons.append(f"only {len(trades)} trades, need {MIN_TRADES}")
    if expectancy <= 0:
        reasons.append("expectancy after costs is not positive")
    for name, p in periods.items():
        if p["rule"]["cagr_pct"] <= p["nifty"]["cagr_pct"]:
            reasons.append(f"did not beat NIFTY in the {name.replace('_', ' ')}")
    return {"passed": not reasons, "reasons": reasons, "trades": len(trades),
            "win_rate_pct": round(sum(t["pnl"] > 0 for t in trades) / len(trades) * 100, 1) if trades else None,
            "expectancy_rs": round(expectancy, 2), **periods}
