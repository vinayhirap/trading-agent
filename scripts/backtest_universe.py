"""The Backtest rule on every share that was among the most traded. Needs the NSE store and universe."""
import argparse
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from loguru import logger

from src.backtesting.universe_test import evaluate
from src.data import nse_store, nse_universe


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--from", dest="start", type=date.fromisoformat, default=date(2018, 1, 1))
    a.add_argument("--split", type=date.fromisoformat, default=date(2023, 1, 1), help="later period starts here")
    a.add_argument("--random", type=int, default=2, help="random-entry runs per share")
    a.add_argument("--limit", type=int, default=0, help="only the first N shares, for a trial run")
    args = a.parse_args()
    if not (nse_store.DATA_DIR / "universe.csv").exists():
        sys.exit("No NSE data yet. Run win\\nse_sync.ps1, then win\\nse_universe.ps1.")
    logger.remove()
    prices, universe = nse_store.load_prices(), nse_universe.load()
    nse_universe.check_matches(universe, nse_store.load_prices(adjusted=False))
    end = prices["date"].max().date()
    periods = [("earlier", args.start, date.fromordinal(args.split.toordinal() - 1)), ("later", args.split, end)]
    results = evaluate(prices, universe, periods, seeds=args.random, limit=args.limit,
                       progress=lambda n, total: print(f"\r{n}/{total} shares", end="", file=sys.stderr))
    print(f"\n\nAverage result per trade, % of the money in it. Data to {end}. Dividends not included.")
    for (name, start, stop), r in zip(periods, results):
        print(f"\n{name}: {start} to {stop} | {r['shares']} shares | {r['trades']} trades")
        if r["trades"]:
            print(f"  before charges {r['gross']:+.2f}%   after charges {r['net']:+.2f}%   win rate {r['win_rate']:.0f}%")
            print(f"  95% range after charges {r['low']:+.2f}% to {r['high']:+.2f}%")
            if r["random"] is not None:
                print(f"  random entries, same exits {r['random']:+.2f}%")
            if r["big_moves"]:
                print(f"  {r['big_moves']} trades moved over 25%: check data\\nse\\quality.csv")
    if args.limit:
        print("\nTrial run on part of the list: no verdict.")
    elif all(r["passed"] for r in results):
        print("\nPASSED this screen in both periods. It still is not a portfolio test against NIFTY 50: paper only.")
    else:
        print("\nFAILED. No reliable profit after costs that beats random entries in both periods. Do not trade it.")


if __name__ == "__main__":
    main()
