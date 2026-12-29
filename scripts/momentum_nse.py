"""
Test the monthly momentum rule (src/strategy/momentum.py) on the point-in-time NSE universe.

    python scripts/momentum_nse.py --capital 25000
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config.settings import settings
from scripts._data import daily, quiet
from scripts.swing_nse import prepare
from src.data import nse_store, nse_universe
from src.strategy.momentum import backtest
from src.strategy.swing import judge


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--capital", type=float, default=settings.INITIAL_CAPITAL)
    args = ap.parse_args()
    quiet()
    if not (nse_store.DATA_DIR / "universe.csv").exists():
        sys.exit("No universe yet. Run win\\nse_sync.ps1 and then win\\nse_universe.ps1.")
    print("Loading the NSE store...")
    store = nse_store.load_prices(adjusted=True)
    universe = nse_universe.load()
    nse_universe.check_matches(universe, store)
    market = daily("NIFTY50", (pd.Timestamp.now() - store["date"].min()).days + 5)
    if market.empty:
        sys.exit("Could not download NIFTY 50. Try again in a few minutes.")
    close = market["close"][(market.index >= store["date"].min()) & (market.index <= store["date"].max())]
    if len(close) < 500:
        sys.exit("Not enough overlapping history.")
    prices, _, _ = prepare(store, universe, close.index)
    members = {day: list(rows["sid"]) for day, rows in universe.groupby("as_of")}
    print(f"Testing {len(prices)} shares, {close.index[0].date()} to {close.index[-1].date()}. "
          "This takes a few minutes.")

    results = {}
    for sizing, title in (("rules", "Within your 2% risk limit (this one decides)"),
                          ("full", "Fully invested, breaks your risk limit (information only)")):
        equity, trades = backtest(prices, close, args.capital, members, sizing)
        r = results[sizing] = judge(equity, close, trades)
        r["data_to"] = str(close.index[-1].date())
        r["universe_checked"] = True
        print(f"\n{title}: {'PASSED' if r['passed'] else 'FAILED'}")
        print(f"  {r['trades']} trades, win rate {r['win_rate_pct']}%, expectancy Rs {r['expectancy_rs']}")
        for half in ("first_half", "second_half"):
            rule, nifty = r[half]["rule"], r[half]["nifty"]
            print(f"  {half.replace('_', ' '):<12} rule {rule['cagr_pct']:>7}% a year (worst fall {rule['max_drawdown_pct']}%)"
                  f"   NIFTY {nifty['cagr_pct']:>7}% a year (worst fall {nifty['max_drawdown_pct']}%)")
        for reason in r["reasons"]:
            print(f"  - {reason}")
    (nse_store.DATA_DIR.parent / "momentum_nse_report.json").write_text(json.dumps(results, indent=2))
    print("\nLimits: dividends are left out on both sides. Momentum was picked knowing it has\n"
          "worked in the past, so even a pass only earns paper trading.")


if __name__ == "__main__":
    main()
