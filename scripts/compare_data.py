"""
Compare Angel One and Yahoo daily prices. Reads only; places no orders.

    python scripts/compare_data.py                     # NIFTY 50 and the 25 large caps
    python scripts/compare_data.py --symbols ITC LT --days 2500
"""
import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd
import yfinance as yf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from run_pipeline_v3 import ASSET_CONFIG  # noqa: E402
from scripts._data import daily, quiet  # noqa: E402
from src.data import angel_history as ah  # noqa: E402
from src.data.adapters.angel_one_adapter import ANGEL_TOKENS, AngelOneAdapter  # noqa: E402

OUT = ROOT / "data" / "angel"
RETRY_WAIT = 30


def dividends(symbol: str) -> pd.Series | None:
    """Cash dividends by ex-date; None when Yahoo does not answer, so nothing is excused."""
    if symbol == "NIFTY50":
        return None
    try:
        paid = yf.Ticker(f"{symbol}.NS").dividends
        if paid.index.tz is not None:
            paid.index = paid.index.tz_localize(None)
        paid.index = paid.index.normalize()
        return paid
    except Exception as e:
        print(f"{symbol}: dividends not available ({type(e).__name__})")
        return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--symbols", nargs="+", default=["NIFTY50", *ASSET_CONFIG["equity"]["symbols"]])
    ap.add_argument("--days", type=int, default=2500)
    args = ap.parse_args()
    quiet()

    adapter = AngelOneAdapter()
    if not adapter.connect():
        sys.exit("Angel One did not connect. Check the ANGEL_ lines in .env.")
    print("Downloading the Angel One instrument list (large file)...")
    master = ah.download_master()
    OUT.mkdir(parents=True, exist_ok=True)

    wrong = ah.wrong_tokens(master, ANGEL_TOKENS)
    if wrong:
        print("WRONG hard-coded tokens (ours, Angel's):", wrong)

    def check(symbol: str) -> dict:
        try:
            found = ah.find_token(master, symbol)
            if not found:
                return {"verdict": "NO TOKEN"}
            candles = ah.fetch_daily(adapter._smart_api, *found, args.days)
            candles.to_csv(OUT / f"{symbol}.csv")
            return ah.compare(candles, daily(symbol, args.days), dividends(symbol))
        except RuntimeError as e:
            return {"verdict": "FAILED", "error": str(e)}

    def show(symbol: str, r: dict) -> None:
        print(f"{symbol:12} {r['verdict']:8} days={r.get('common_days', '-')} "
              f"differ={r.get('days_differing', '-')} dividend_days={r.get('dividend_days', '-')} missing={r.get('missing_in_angel', '-')} "
              f"split_like={r.get('split_like', '-')}")

    report = {}
    for symbol in [s.upper() for s in args.symbols]:
        report[symbol] = check(symbol)
        show(symbol, report[symbol])
    for round_no in (1, 2):                     # Angel One refuses requests when it is busy
        refused = [s for s, r in report.items() if r["verdict"] == "FAILED"]
        if not refused:
            break
        print(f"{len(refused)} refused. Waiting {RETRY_WAIT} seconds, then trying them again ({round_no} of 2).")
        time.sleep(RETRY_WAIT)
        for symbol in refused:
            report[symbol] = check(symbol)
            show(symbol, report[symbol])

    (OUT / "comparison.json").write_text(json.dumps({"wrong_tokens": wrong, "symbols": report}, indent=2))
    counts = {}
    for r in report.values():
        counts[r["verdict"]] = counts.get(r["verdict"], 0) + 1
    print("Summary:", counts, "| report: data/angel/comparison.json")


if __name__ == "__main__":
    main()
