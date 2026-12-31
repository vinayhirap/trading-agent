"""
Test the daily swing rules on every main-board share, delisted ones included.    python scripts/rule_lab_daily.py
Needs the history snapshot used by the models (data/ml). Definitions are in docs/notes/rules_lab.md.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from src.risk.costs import leg_charges

SLIPPAGE = 0.001
MIN_VALUE = 5e7          # Rs 5 crore median daily traded value over the previous 60 days
STAKE = 8_000            # one of three positions of a Rs 25,000 account
MAX_HOLD = 60


def net_return(entry: float, exit_: float) -> float:
    qty = int(STAKE // entry)
    if qty < 1:
        return np.nan
    buy, sell = entry * (1 + SLIPPAGE), exit_ * (1 - SLIPPAGE)
    fees = leg_charges(buy, qty, "BUY")["total"] + leg_charges(sell, qty, "SELL")["total"]
    return ((sell - buy) * qty - fees) / (buy * qty)


def trades(df: pd.DataFrame, rule: str) -> list:
    """(entry date, net return). Decide on a close, act at the next open; the stop is checked first."""
    df = df.reset_index(drop=True)
    o, h, low, c, v = (df[k].to_numpy(float) for k in ("open", "high", "low", "close", "volume"))
    close = df["close"]
    liquid = (close * df["volume"]).rolling(60).median().shift().to_numpy() >= MIN_VALUE
    quoted = (df["raw_close"].fillna(close) if "raw_close" in df else close).to_numpy(float)
    ema9, ema15 = close.ewm(span=9, adjust=False).mean().to_numpy(), close.ewm(span=15, adjust=False).mean().to_numpy()
    prior_high = df["high"].rolling(20).max().shift().to_numpy()
    deliv = df["deliv_pct"].to_numpy(float) if "deliv_pct" in df else np.full(len(df), np.nan)
    out, free_from, armed = [], 0, -100
    for i in range(61, len(df) - 2):
        stop = None
        if rule == "S1":
            if o[i] > c[i - 1] * 1.05 and c[i] > c[i - 1]:
                armed = i
                continue
            if 0 < i - armed <= 10 and c[i] > o[i] and (low[i] <= ema15[i]) and c[i] >= ema15[i]:
                stop, armed = low[i], -100
        else:
            fresh = c[i] > prior_high[i] and not c[i - 1] > prior_high[i - 1]
            if fresh and (rule == "S2_all" or deliv[i] >= 50):
                stop = low[i]
            if rule == "S2_all" and np.isnan(deliv[i]):
                stop = None            # compare the same days, with delivery known
        if stop is None or i < free_from or not liquid[i] or quoted[i] > STAKE:
            continue
        entry, j = o[i + 1], i + 1
        if not entry > stop:
            continue
        exit_ = None
        while j < len(df):
            if low[j] <= stop:
                exit_ = min(o[j], stop) if j > i + 1 else stop
                break
            if (c[j] < ema9[j] or j - i >= MAX_HOLD) and j + 1 < len(df):
                j += 1
                exit_ = o[j]
                break
            j += 1
        if exit_ is None:             # still open at the end, or delisted: last price
            j, exit_ = len(df) - 1, c[-1]
        r = net_return(entry, exit_)
        if np.isfinite(r):
            out.append((df["date"].iloc[i + 1], r))
        free_from = j
    return out


def summarise(rows: list) -> dict:
    if not rows:
        return {"trades": 0}
    t = pd.DataFrame(rows, columns=["date", "r"]).sort_values("date")
    mid = t["date"].iloc[len(t) // 2]
    a, b = t[t["date"] < mid]["r"], t[t["date"] >= mid]["r"]
    return {"trades": len(t), "per_trade_pct": round(100 * t.r.mean(), 3), "win_rate_pct": round(100 * (t.r > 0).mean(), 1),
            "first_half_pct": round(100 * a.mean(), 3) if len(a) else None,
            "second_half_pct": round(100 * b.mean(), 3) if len(b) else None,
            "from": str(t["date"].iloc[0])[:10], "to": str(t["date"].iloc[-1])[:10]}


def main() -> None:
    from src.ml.data import SNAPSHOT, stocks
    if not (SNAPSHOT / "symbol_master.parquet").exists():
        sys.exit("No history snapshot. Run win\\ml.ps1 first.")
    rows = {"S1": [], "S2": [], "S2_all": []}
    for _, _, df in stocks():
        if len(df) > 80:
            for rule in rows:
                rows[rule] += trades(df, rule)
    results = {k: summarise(v) for k, v in rows.items()}
    for k, r in results.items():
        print(k, r)
    print("A rule is worth a paper test only if per_trade is positive in both halves. "
          "S2 must also beat S2_all (the same breakout without the delivery filter).")
    print("This is a per-trade study, not a portfolio: it does not show the return on your account.")
    (ROOT / "data" / "rule_lab_daily.json").write_text(json.dumps(results, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
