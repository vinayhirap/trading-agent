"""
Find days where the NSE store and Angel One disagree about a stock's daily move.
A big fall in the store that Angel One does not show usually means a missed split or bonus.
"""
from fractions import Fraction

import numpy as np
import pandas as pd

THRESHOLD = 0.12                      # difference in daily return worth looking at
# new shares per old for common splits and bonuses, as price factors
COMMON = sorted({float(Fraction(b, a + b)) for a in range(1, 11) for b in range(1, 6)}
                | {0.5, 0.25, 0.2, 0.1, 0.05, 0.04, 0.02, 0.01})


def liquid_securities(prices: pd.DataFrame, top: int) -> list[tuple[int, str]]:
    """(sid, latest symbol) of the most traded stocks over the last 90 days."""
    recent = prices[prices["date"] > prices["date"].max() - pd.Timedelta(days=90)]
    best = recent.groupby("sid")["turnover"].median().nlargest(top).index
    latest = prices.sort_values("date").groupby("sid")["symbol"].last()
    return [(int(s), latest[s]) for s in best]


def snap(factor: float) -> float | None:
    """The common split or bonus factor within 8% of `factor`, if any."""
    best = min(COMMON, key=lambda c: abs(np.log(factor / c)))
    return best if abs(np.log(factor / best)) <= 0.08 else None


def differences(store: pd.Series, angel: pd.Series, threshold: float = THRESHOLD) -> pd.DataFrame:
    """Both series are adjusted closes indexed by date."""
    days = store.index.intersection(angel.index).sort_values()
    a = store.loc[days] / store.loc[days].shift()
    b = angel.loc[days] / angel.loc[days].shift()
    gap = (a - b).abs()
    return pd.DataFrame({"date": days, "store_move": a.values, "angel_move": b.values})[gap.values > threshold]


def classify(symbol: str, row, demergers: set) -> tuple[str, float | None]:
    """(what it looks like, factor to add to the store or None)."""
    if (symbol, row.date) in demergers:
        return "demerger_estimate", None
    implied = row.store_move / row.angel_move
    factor = snap(implied) if implied < 1 else None
    if factor and factor < 0.95 and abs(row.angel_move - 1) < 0.25:
        return "missed_in_store", factor
    if abs(row.store_move - 1) < 0.25 and abs(row.angel_move - 1) >= 0.25:
        return "angel_not_adjusted", None
    return "other", None


def as_action(symbol: str, date: pd.Timestamp, factor: float) -> dict:
    """A line for data/nse/manual/*.csv. A split wording is used for bonuses too: the effect is the same."""
    return {"SYMBOL": symbol, "EX-DATE": f"{date:%d-%b-%Y}",
            "PURPOSE": f"FV SPLT FRM RS 100 TO RS {round(100 * factor, 4)}"}
