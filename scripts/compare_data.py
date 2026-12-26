"""
Compare Angel One and Yahoo daily prices. Reads only; places no orders.

    python scripts/compare_data.py                     # NIFTY 50 and the 25 large caps
    python scripts/compare_data.py --symbols ITC LT --days 2500
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from run_pipeline_v3 import ASSET_CONFIG  # noqa: E402
from scripts._data import daily, quiet  # noqa: E402
from src.data import angel_history as ah  # noqa: E402
from src.data.adapters.angel_one_adapter import ANGEL_TOKENS, AngelOneAdapter  # noqa: E402

OUT = ROOT / "data" / "angel"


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

    report = {}
    for symbol in [s.upper() for s in args.symbols]:
        try:
            found = ah.find_token(master, symbol)
            if not found:
                report[symbol] = {"verdict": "NO TOKEN"}
            else:
                candles = ah.fetch_daily(adapter._smart_api, *found, args.days)
                candles.to_csv(OUT / f"{symbol}.csv")
                report[symbol] = ah.compare(candles, daily(symbol, args.days))
        except RuntimeError as e:
            report[symbol] = {"verdict": "FAILED", "error": str(e)}
        r = report[symbol]
        print(f"{symbol:12} {r['verdict']:8} days={r.get('common_days', '-')} "
              f"differ={r.get('days_differing', '-')} missing={r.get('missing_in_angel', '-')} "
              f"split_like={r.get('split_like', '-')}")

    (OUT / "comparison.json").write_text(json.dumps({"wrong_tokens": wrong, "symbols": report}, indent=2))
    counts = {}
    for r in report.values():
        counts[r["verdict"]] = counts.get(r["verdict"], 0) + 1
    print("Summary:", counts, "| report: data/angel/comparison.json")


if __name__ == "__main__":
    main()
