"""
Test the swing rule against NIFTY 50, then list today's candidates.

    python scripts/swing.py                       # built-in large caps
    python scripts/swing.py --file stocks.txt     # one NSE symbol per line
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config.settings import settings
from run_pipeline_v3 import ASSET_CONFIG
from scripts._data import daily, quiet
from src.risk.guard import max_quantity
from src.strategy.swing import STOP_ATR, backtest, judge, signals


MIN_COVERAGE = 0.8        # fewer shares than this and the verdict is not about the list
WARMUP = 200              # the same days judge() leaves out


def extras(equity: pd.Series, index_close: pd.Series, trades: list) -> dict:
    """Trade quality, why trades ended, and weekly curves (both start at 100) for the page."""
    wins = [t["pnl"] for t in trades if t["pnl"] > 0]
    losses = [t["pnl"] for t in trades if t["pnl"] <= 0]
    exits: dict = {}
    for t in trades:
        exits[t["reason"]] = exits.get(t["reason"], 0) + 1
    both = pd.DataFrame({"rule": equity, "nifty": index_close.reindex(equity.index).ffill()}).iloc[WARMUP:]
    weekly = both.resample("W-FRI").last().dropna() if len(both) else both
    curve = None
    if len(weekly) > 1:
        based = (weekly / both.iloc[0] * 100).round(2)
        curve = {"from": str(both.index[0].date()), "to": str(both.index[-1].date()),
                 "rule": based["rule"].tolist(), "nifty": based["nifty"].tolist()}
    return {"profit_factor": round(sum(wins) / -sum(losses), 2) if sum(losses) < 0 else None,
            "avg_win_rs": round(sum(wins) / len(wins), 2) if wins else None,
            "avg_loss_rs": round(sum(losses) / len(losses), 2) if losses else None,
            "exits": exits, "curve": curve}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file")
    ap.add_argument("--days", type=int, default=2500)
    ap.add_argument("--capital", type=float, default=settings.INITIAL_CAPITAL)
    args = ap.parse_args()
    quiet()
    symbols = ([s.strip().upper() for s in Path(args.file).read_text().splitlines() if s.strip()]
               if args.file else ASSET_CONFIG["equity"]["symbols"])

    print("Downloading daily prices...")
    market = daily("NIFTY50", args.days)
    if len(market) < 500:
        sys.exit("Could not get enough NIFTY 50 history. Check your connection.")
    prices, skipped = {}, []
    for s in symbols:
        df = daily(s, args.days)
        if len(df) >= 260:
            prices[s] = df
        else:
            skipped.append(s)
            print(f"  skipped {s}: {len(df)} candles")
    if not prices or len(prices) < MIN_COVERAGE * len(symbols):
        sys.exit(f"Only {len(prices)} of {len(symbols)} shares loaded. "
                 "The last saved report was kept. Check your connection and run again.")

    equity, trades = backtest(prices, market["close"], args.capital)
    report = judge(equity, market["close"], trades)
    report.update(capital=args.capital, symbols=len(prices), skipped=skipped,
                  data_to=str(market.index[-1].date()))
    (ROOT / "data" / "swing_report.json").write_text(
        json.dumps({**report, **extras(equity, market["close"], trades)}))
    print(json.dumps(report, indent=2))
    print("\nBias in this test: the list is today's companies (survivors), and NIFTY excludes\n"
          "dividends. Both make the rule look better than it was.")

    print("\nPASSED: paper trade these for 3 months before any real money."
          if report["passed"] else
          "\nFAILED: the list below is for watching only. Do not buy from it.")
    found = []
    for s, df in prices.items():
        row = signals(df, market["close"]).iloc[-1]
        if row["entry"] and df.index[-1] == market.index[-1]:
            stop = row["close"] - STOP_ATR * row["atr"]
            qty = max_quantity(row["close"], stop, args.capital, args.capital, 0.01)
            found.append((row["strength"], s, row["close"], stop, qty))
    if not found:
        print(f"No candidates on the close of {market.index[-1].date()}.")
    for _, s, close, stop, qty in sorted(found, reverse=True)[:3]:
        size = f"qty {qty}, loss at stop about Rs {(close - stop) * qty:,.0f} before charges" if qty else "too large for 1% risk: skip"
        print(f"  {s:<12} close {close:>10.2f}  stop {stop:>10.2f}  {size}")


if __name__ == "__main__":
    main()
