"""
Backtest NSP on 5-minute candles.

  python scripts/nsp_backtest.py --symbol NIFTY50 --days 365 --capital 25000 --scale 0.01
  python scripts/nsp_backtest.py --csv candles.csv     (columns: timestamp,open,high,low,close,volume)
"""
import argparse
import json
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.backtesting.nsp_backtest import IST, prepare, signals, simulate  # noqa: E402


FULL_YEAR_DAYS = 330      # less than this is not the one-year test


def span_days(report: dict) -> int:
    try:
        return (datetime.fromisoformat(report["to"]) - datetime.fromisoformat(report["from"])).days
    except (KeyError, TypeError, ValueError):
        return 0


MAX_HOLE_DAYS = 10         # no run of market holidays is this long
TRIES = 6
PAUSE = 1.5                # seconds between chunks, to stay under Angel One's rate limit


def check_complete(index: pd.DatetimeIndex, until: datetime | None = None) -> None:
    """Stop if a stretch of candles is missing: a test with holes is a different test."""
    days = sorted({t.date() for t in index})
    if until is not None:
        days.append(until.date())
    for before, after in zip(days, days[1:]):
        if (after - before).days > MAX_HOLE_DAYS:
            sys.exit(f"Candles are missing between {before} and {after}. "
                     "The last saved report was kept. Run again.")


def download(symbol: str, days: int) -> pd.DataFrame:
    from src.data.adapters.angel_one_adapter import AngelOneAdapter
    from src.data.models import Interval
    adapter = AngelOneAdapter()
    if not adapter.connect():
        print("Angel One not connected: the fallback feed has about 60 days of 5-minute data.")
        days = min(days, 59)
    parts, end = [], datetime.now(IST)
    first = end - timedelta(days=days)
    while end > first:                       # request in chunks the API accepts
        start = max(first, end - timedelta(days=60))
        for attempt in range(1, TRIES + 1):  # a refused request comes back empty
            part = adapter.fetch_ohlcv(symbol, Interval.M5, start, end)
            if (part is not None and not part.empty) or attempt == TRIES:
                break
            time.sleep(3 * attempt)
        if part is not None and not part.empty:
            parts.append(part)
        end = start
        time.sleep(PAUSE)
    if not parts:
        sys.exit("No candles received.")
    candles = pd.concat(parts).sort_index()
    check_complete(candles.index, datetime.now(IST))
    return candles


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--symbol", default="NIFTY50")
    ap.add_argument("--days", type=int, default=365)
    ap.add_argument("--csv")
    ap.add_argument("--capital", type=float, default=25_000)
    ap.add_argument("--scale", type=float, default=1.0, help="0.01 to trade an index as an ETF")
    args = ap.parse_args()

    raw = pd.read_csv(args.csv, index_col=0, parse_dates=True) if args.csv else download(args.symbol, args.days)
    df = prepare(raw)
    if args.csv:
        check_complete(df.index)
    result = simulate(df, signals(df), args.capital, args.scale)
    result.pop("trade_list")
    monthly = result.pop("monthly_net_rs")
    for key, value in result.items():
        print(f"{key:24} {value}")
    print("Net P&L by month:", monthly)
    enough = result["trades"] >= 50
    beat = result["return_pct"] > result["buy_and_hold_pct"] and result["expectancy_rs"] > 0
    saved = Path(__file__).resolve().parents[1] / "data" / "nsp_backtest.json"
    full = span_days(result) >= FULL_YEAR_DAYS
    try:
        old = json.loads(saved.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        old = {}
    if not full and span_days(old) >= FULL_YEAR_DAYS:
        sys.exit(f"Only {span_days(result)} days of candles received. The saved one-year report was kept. "
                 "Connect Angel One and run again.")
    saved.write_text(json.dumps({**result, "trading_days": len(set(df.index.date)),
                                 "enough_history": full,
                                 "passed": bool(full and enough and beat)}, default=float), encoding="utf-8")
    print("VERDICT:", "NOT ENOUGH HISTORY" if not full else
          "PASSED" if enough and beat else "FAILED" if enough else "NOT ENOUGH TRADES")


if __name__ == "__main__":
    main()
