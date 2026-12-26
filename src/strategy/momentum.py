"""
Monthly momentum on NSE cash shares. SETTINGS FIXED ON 27 DEC 2026, BEFORE ANY RUN
ON REAL DATA. Changing them after seeing a result makes the result worthless.

At each month end, using only that day's close and earlier:
  score = average of the 6-month and 12-month return, both ending one month ago.
  If NIFTY 50 is below its 200-day average: sell everything, buy nothing.
  Otherwise hold up to 3 shares: keep a holding while it ranks in the top 10,
  fill free places with the highest ranked. Trade at the next open.
Stop: 15% below entry, checked daily.
Sizing: "rules" risks at most 2% of the account per share (the owner's limit);
"full" puts a third of the account in each and breaks that limit: information only.
"""
import pandas as pd

from src.risk.costs import leg_charges
from src.risk.guard import max_quantity
from src.strategy.swing import GONE_AFTER, SLIPPAGE

HOLD, KEEP_RANK, STOP, RISK = 3, 10, 0.15, 0.02


def scores(close: pd.Series) -> pd.Series:
    """One value per day, from that share's own trading days."""
    skipped = close.shift(21)
    return ((skipped / close.shift(126) - 1) + (skipped / close.shift(252) - 1)) / 2


def backtest(prices: dict, index_close: pd.Series, capital: float, members: dict,
             sizing: str = "rules") -> tuple[pd.Series, list]:
    """members: month-end day -> the shares in the universe decided that day."""
    days = index_close.index
    bars = {s: df.reindex(days) for s, df in prices.items()}
    score = {s: scores(df["close"]).reindex(days) for s, df in prices.items()}
    risk_on = index_close > index_close.rolling(200).mean()
    cash, held, trades, equity, last, silent, plan = capital, {}, [], {}, {}, {}, None

    def sell(sym, price, day, reason):
        nonlocal cash
        pos = held.pop(sym)
        fill = price * (1 - SLIPPAGE)
        fee = leg_charges(fill, pos["qty"], "SELL")["total"]
        cash += fill * pos["qty"] - fee
        trades.append({"symbol": sym, "entry_date": pos["date"], "exit_date": day, "reason": reason,
                       "pnl": (fill - pos["entry"]) * pos["qty"] - fee - pos["fee"]})

    for day in days:
        for sym in list(held):                                   # stops, including gaps
            bar, stop = bars[sym].loc[day], held[sym]["stop"]
            if pd.notna(bar["open"]) and bar["low"] <= stop:
                sell(sym, min(bar["open"], stop), day, "stop")
        if plan is not None:                                     # decided at the last month end
            for sym in list(held):
                if sym not in plan[:KEEP_RANK] and pd.notna(bars[sym].at[day, "open"]):
                    sell(sym, bars[sym].at[day, "open"], day, "monthly change")
            for sym in plan:
                if len(held) >= HOLD:
                    break
                bar = bars[sym].loc[day]
                if sym in held or pd.isna(bar["open"]):
                    continue
                fill = bar["open"] * (1 + SLIPPAGE)
                value = cash + sum(p["qty"] * last.get(s, p["entry"]) for s, p in held.items())
                if sizing == "rules":
                    qty = max_quantity(fill, fill * (1 - STOP), value, cash, RISK)
                else:
                    qty = int(min(cash, value / HOLD) / (fill * 1.003))
                if qty < 1:
                    continue
                fee = leg_charges(fill, qty, "BUY")["total"]
                cash -= fill * qty + fee
                held[sym] = {"qty": qty, "entry": fill, "stop": fill * (1 - STOP), "fee": fee, "date": day}
                if bar["low"] <= held[sym]["stop"]:
                    sell(sym, held[sym]["stop"], day, "stop")
            plan = None
        for sym in prices:
            if pd.notna(bars[sym].at[day, "close"]):
                last[sym] = bars[sym].at[day, "close"]
        for sym in list(held):
            silent[sym] = silent.get(sym, 0) + 1 if pd.isna(bars[sym].at[day, "close"]) else 0
            if silent[sym] >= GONE_AFTER:
                sell(sym, last[sym], day, "stopped trading")
                silent[sym] = 0
        equity[day] = cash + sum(p["qty"] * last.get(s, p["entry"]) for s, p in held.items())
        if day in members:                                       # month end: choose for tomorrow
            ranked = []
            if risk_on.at[day]:
                ranked = sorted((s for s in members[day] if s in score and score[s].at[day] > 0),
                                key=lambda s: -score[s].at[day])
            plan = ranked
    return pd.Series(equity, dtype=float), trades
