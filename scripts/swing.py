"""
Test the swing rule against NIFTY 50, then list today's candidates.

    python scripts/swing.py                       # built-in large caps
    python scripts/swing.py --file stocks.txt     # one NSE symbol per line
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config.settings import settings
from run_pipeline_v3 import ASSET_CONFIG
from scripts._data import daily
from src.data.manager import DataManager
from src.risk.guard import max_quantity
from src.strategy.swing import STOP_ATR, backtest, judge, signals


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file")
    ap.add_argument("--days", type=int, default=2500)
    ap.add_argument("--capital", type=float, default=settings.INITIAL_CAPITAL)
    args = ap.parse_args()
    symbols = ([s.strip().upper() for s in Path(args.file).read_text().splitlines() if s.strip()]
               if args.file else ASSET_CONFIG["equity"]["symbols"])

    manager = DataManager()
    market = daily(manager, "NIFTY50", args.days)
    if len(market) < 500:
        sys.exit("Could not get enough NIFTY 50 history. Check your connection.")
    prices = {}
    for s in symbols:
        df = daily(manager, s, args.days)
        if len(df) >= 260:
            prices[s] = df
        else:
            print(f"  skipped {s}: {len(df)} candles")
    if not prices:
        sys.exit("No usable share data.")

    equity, trades = backtest(prices, market["close"], args.capital)
    report = judge(equity, market["close"], trades)
    report.update(capital=args.capital, symbols=len(prices),
                  data_to=str(market.index[-1].date()))
    (ROOT / "data" / "swing_report.json").write_text(json.dumps(report, indent=2))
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
