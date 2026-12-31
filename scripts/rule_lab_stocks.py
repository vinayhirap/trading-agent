"""
Item 2, the 09:25 share breakout, on 5-minute candles of 25 large F&O shares.    python scripts/rule_lab_stocks.py
Definition fixed in docs/notes/rules_lab.md. Candles are kept in data/rule_lab/, so a rerun resumes.
"""
from __future__ import annotations

import argparse
import json
import sys
import time as time_module
from datetime import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd

from scripts.rule_lab_daily import summarise
from src.backtesting.nsp_backtest import prepare
from src.risk.costs import leg_charges

SHARES = ("RELIANCE TCS HDFCBANK INFY ICICIBANK SBIN WIPRO AXISBANK KOTAKBANK LT BAJFINANCE MARUTI SUNPHARMA "
          "BHARTIARTL TATASTEEL JSWSTEEL ONGC NTPC ASIANPAINT DRREDDY BAJAJFINSV ULTRACEMCO COALINDIA "
          "POWERGRID HINDALCO").split()
CACHE = ROOT / "data" / "rule_lab"
COOL_DOWN = 120
STAKE, STOP, SLIPPAGE, LAST_ENTRY, NEEDED = 25_000, 0.007, 0.0005, time(15, 0), 100


def trades(df: pd.DataFrame) -> list:
    """(day, net return) for each day the rule triggers."""
    ema = df["close"].ewm(span=5, adjust=False).mean()
    out, prior_high = [], None
    for day, g in df.groupby(df.index.date):
        high_before, prior_high = prior_high, g["high"].max()
        if high_before is None or len(g) < 4 or g.index[0].time() != time(9, 15) or g.index[1].time() != time(9, 20):
            continue
        a, b = g.iloc[0], g.iloc[1]
        rng = a.high - a.low
        if not (rng > 0 and a.close - a.open >= 0.6 * rng and b.high - b.low < rng
                and a.close > high_before and b.close > high_before):
            continue
        entry = exit_ = None
        for i in range(2, len(g)):
            row, t = g.iloc[i], g.index[i]
            if entry is None:
                if t.time() > LAST_ENTRY:
                    break
                if row.high <= b.high:
                    continue
                entry = max(row.open, b.high)
                stop = entry * (1 - STOP)
            elif t.time() >= time(15, 15):
                exit_ = row.open
                break
            if row.low <= stop:                  # also on the entry candle: assume the worse order
                exit_ = min(row.open, stop) if row.open < entry else stop
                break
            if row.close < ema.loc[t]:
                exit_ = g.iloc[i + 1].open if i + 1 < len(g) else row.close
                break
        if entry is None:
            continue
        exit_ = g.iloc[-1].close if exit_ is None else exit_
        qty = int(STAKE // entry)
        if qty < 1:
            continue
        buy, sell = entry * (1 + SLIPPAGE), exit_ * (1 - SLIPPAGE)
        fees = leg_charges(buy, qty, "BUY", "intraday")["total"] + leg_charges(sell, qty, "SELL", "intraday")["total"]
        out.append((pd.Timestamp(day), ((sell - buy) * qty - fees) / (buy * qty)))
    return out


def candles(symbol: str, days: int) -> pd.DataFrame | None:
    path = CACHE / f"{symbol}.csv"
    if path.exists():
        return prepare(pd.read_csv(path, index_col=0, parse_dates=True))
    from scripts.nsp_backtest import download
    try:
        raw = download(symbol, days)
    except SystemExit as e:
        print(f"{symbol}: {e}")
        return None
    CACHE.mkdir(parents=True, exist_ok=True)
    raw.to_csv(path)
    return prepare(raw)


def collect(symbols, days: int) -> tuple:
    """(trades of every share that downloaded, shares that did not)."""
    rows, missing = [], []
    for symbol in symbols:
        df = candles(symbol, days)
        if df is None:
            missing.append(symbol)
        else:
            rows += trades(df)
    return rows, missing


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=365)
    args = ap.parse_args()
    rows, missing = collect(SHARES, args.days)
    if missing:                                      # Angel One's limit clears after a short wait
        print(f"Waiting {COOL_DOWN}s, then retrying {', '.join(missing)}")
        time_module.sleep(COOL_DOWN)
        more, missing = collect(missing, args.days)
        rows += more
    if missing:
        sys.exit(f"No verdict: {len(missing)} shares not downloaded ({', '.join(missing)}). Run again to resume.")
    r = summarise(rows)
    passed = r["trades"] >= NEEDED and (r["first_half_pct"] or 0) > 0 and (r["second_half_pct"] or 0) > 0
    print("R2", r)
    print("R2: PASS (paper test next)" if passed else "R2: FAIL")
    print("These are today's large shares, which flatters the past.")
    (ROOT / "data" / "rule_lab_stocks.json").write_text(json.dumps(r, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
