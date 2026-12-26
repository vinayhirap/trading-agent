"""
Simple baseline rules, and the ONE selection function used by both the backtest and the Today page.

Decided on a closed candle, filled at the next open. Stop 2 x ATR below the signal close.
Every value on a row uses that day and earlier only.
"""
import pandas as pd

STOP_ATR = 2.0

# The first setting of each rule is the default. The others are its neighbours, to see whether
# a result depends on one lucky number. Do not add settings until something passes.
GRID = {
    "momentum": [{"look": 126, "exit": 50}, {"look": 105, "exit": 50}, {"look": 147, "exit": 50},
                 {"look": 126, "exit": 40}, {"look": 126, "exit": 65}],
    "breakout": [{"look": 55, "exit": 50}, {"look": 45, "exit": 50}, {"look": 65, "exit": 50},
                 {"look": 55, "exit": 40}, {"look": 55, "exit": 65}],
    "trend200": [{"look": 200, "exit": 200}, {"look": 170, "exit": 170}, {"look": 230, "exit": 230},
                 {"look": 200, "exit": 170}, {"look": 200, "exit": 230}],
}


def features(df: pd.DataFrame, market: pd.Series, rule: str, params: dict) -> pd.DataFrame:
    """Columns: entry, exit, score (higher is picked first), atr, close."""
    c, h, l = df["close"], df["high"], df["low"]
    market = market.reindex(market.index.union(df.index)).ffill()
    market_ok = (market > market.rolling(200).mean()).reindex(df.index)
    atr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()],
                    axis=1).max(axis=1).rolling(14).mean()
    look = params["look"]
    six_month = c / c.shift(126) - 1
    if rule == "momentum":
        score = c / c.shift(look) - 1
        entry = (score > 0) & (c > c.rolling(200).mean())
    elif rule == "breakout":
        score = six_month
        entry = c > c.shift().rolling(look).max()
    elif rule == "trend200":
        avg = c.rolling(look).mean()
        score = six_month
        entry = (c > avg) & (c.shift() <= avg.shift())
    else:
        raise ValueError(f"unknown rule {rule}")
    return pd.DataFrame({"entry": entry & market_ok, "exit": c < c.rolling(params["exit"]).mean(),
                         "score": score, "atr": atr, "close": c}, index=df.index)


def pick(rows: dict, held, eligible) -> list:
    """`rows`: {key: feature row for one day}. Keys to buy, strongest first."""
    wanted = [k for k, r in rows.items()
              if k not in held and k in eligible and r["entry"] == True and r["score"] == r["score"]]  # noqa: E712
    return sorted(wanted, key=lambda k: (-rows[k]["score"], str(k)))
