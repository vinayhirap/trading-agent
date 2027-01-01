"""
The swing rule, unchanged, on the point-in-time NSE universe (delisted shares included).

    python scripts/swing_nse.py --capital 25000

Needs data/nse/prices.parquet and universe.csv (win\\nse_sync.ps1, win\\nse_universe.ps1).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config.settings import settings
from scripts._data import daily, quiet
from src.data import nse_store, nse_universe
from src.strategy.swing import backtest, judge

# corporate actions not yet confirmed: the result is shown with and without these
DOUBTFUL = {"ABIRLANUVO", "KPIT", "IDEA", "BCG"}


def prepare(store: pd.DataFrame, universe: pd.DataFrame, days: pd.DatetimeIndex):
    """Per security: its candles, the days it may be bought on, and its latest symbol."""
    months = pd.DatetimeIndex(sorted(universe["as_of"].unique()))
    in_force = np.searchsorted(months, days, side="left") - 1     # decided before that day
    wanted = set(universe["sid"])
    store = store[store["sid"].isin(wanted)].sort_values(["sid", "date"])
    member_months = universe.groupby("sid")["as_of"].apply(set).to_dict()
    prices, allowed, names = {}, {}, {}
    for sid, rows in store.groupby("sid"):
        rows = rows.drop_duplicates("date", keep="first").set_index("date")
        prices[sid] = rows[["open", "high", "low", "close", "volume"]]
        flags = np.array([months[i] in member_months[sid] if i >= 0 else False for i in in_force])
        allowed[sid] = pd.Series(flags, index=days)
        names[sid] = rows["symbol"].iloc[-1]
    return prices, allowed, names


def doubtful_names(store: pd.DataFrame, actions: pd.DataFrame, names: dict) -> set:
    """The listed ones plus every share with an action the store could not confirm or read."""
    bad = actions.loc[actions["status"].isin(["unconfirmed", "unreadable"]), "symbol"]
    return DOUBTFUL | {names[sid] for sid in store.loc[store["symbol"].isin(bad), "sid"] if sid in names}


def run(prices, allowed, names, index_close, capital, leave_out=frozenset()) -> dict:
    keep = {s: df for s, df in prices.items() if names[s] not in leave_out}
    equity, trades = backtest(keep, index_close, capital, allowed=allowed)
    report = judge(equity, index_close, trades)
    report["stopped_trading_exits"] = sum(t["reason"] == "stopped trading" for t in trades)
    report["shares"] = len(keep)
    report["data_to"] = str(index_close.index[-1].date())
    report["universe_checked"] = True
    return report


def show(title: str, r: dict) -> None:
    print(f"\n{title}: {'PASSED' if r['passed'] else 'FAILED'}")
    print(f"  {r['shares']} shares, {r['trades']} trades, win rate {r['win_rate_pct']}%, "
          f"expectancy Rs {r['expectancy_rs']}, {r['stopped_trading_exits']} exits because trading stopped")
    for half in ("first_half", "second_half"):
        rule, nifty = r[half]["rule"], r[half]["nifty"]
        print(f"  {half.replace('_', ' '):<12} rule {rule['cagr_pct']:>7}% a year (worst fall {rule['max_drawdown_pct']}%)"
              f"   NIFTY {nifty['cagr_pct']:>7}% a year (worst fall {nifty['max_drawdown_pct']}%)")
    for reason in r["reasons"]:
        print(f"  - {reason}")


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

    prices, allowed, names = prepare(store, universe, close.index)
    print(f"Testing {len(prices)} shares, {close.index[0].date()} to {close.index[-1].date()}. "
          "This takes a few minutes.")
    doubtful = doubtful_names(store, pd.read_csv(nse_store.DATA_DIR / "actions.csv"), names)
    results = {"all": run(prices, allowed, names, close, args.capital),
               "without_doubtful": run(prices, allowed, names, close, args.capital, doubtful)}
    (nse_store.DATA_DIR.parent / "swing_nse_report.json").write_text(json.dumps(results, indent=2))
    show("All shares", results["all"])
    show(f"Without {', '.join(sorted(doubtful))}", results["without_doubtful"])
    print("\nLimits: splits and bonuses are adjusted, dividends are not (NIFTY here has none either).\n"
          "A share that stopped trading is sold at its last price, which may be kinder than reality.\n"
          "A pass would still mean paper trading first.")


if __name__ == "__main__":
    main()
