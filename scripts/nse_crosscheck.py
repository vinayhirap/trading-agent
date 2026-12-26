"""
Check the NSE store against Angel One for heavily traded stocks. Reads only; places no orders.

    python scripts/nse_crosscheck.py                 # 200 most traded
    python scripts/nse_crosscheck.py --top 500
    python scripts/nse_crosscheck.py --refresh       # download the Angel candles again
"""
import argparse
import sys
from datetime import date
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts._data import quiet
from src.data import angel_history as ah
from src.data import nse_crosscheck as xc
from src.data import nse_store
from src.data.adapters.angel_one_adapter import AngelOneAdapter


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--top", type=int, default=200)
    ap.add_argument("--refresh", action="store_true")
    args = ap.parse_args()
    quiet()

    out = nse_store.DATA_DIR
    if not (out / "prices.parquet").exists():
        sys.exit("No NSE store yet. Run win\\nse_sync.ps1 first.")
    prices = nse_store.load_prices()
    log = pd.read_csv(out / "actions.csv", parse_dates=["ex_date"])
    demergers = set(zip(log[log.status == "estimated"].symbol, log[log.status == "estimated"].ex_date))
    days = (date.today() - prices["date"].min().date()).days

    adapter = AngelOneAdapter()
    if not adapter.connect():
        sys.exit("Angel One did not connect. Check the ANGEL_ lines in .env.")
    print("Downloading the Angel One instrument list (large file)...")
    master = ah.download_master()
    cache = out / "angel"
    cache.mkdir(exist_ok=True)

    found, skipped = [], []
    securities = xc.liquid_securities(prices, args.top)
    for n, (sid, symbol) in enumerate(securities, 1):
        path = cache / f"{symbol}.csv"
        try:
            if path.exists() and not args.refresh:
                candles = pd.read_csv(path, index_col="date", parse_dates=True)
            else:
                token = ah.find_token(master, symbol)
                if not token:
                    skipped.append(f"{symbol}: not on Angel One as an EQ share")
                    continue
                candles = ah.fetch_daily(adapter._smart_api, *token, days)
                candles.to_csv(path)
        except RuntimeError as e:
            skipped.append(f"{symbol}: {e}")
            continue
        store = prices[prices["sid"] == sid].drop_duplicates("date").set_index("date")["close"]
        for row in xc.differences(store, candles["close"]).itertuples():
            kind, factor = xc.classify(symbol, row, demergers)
            found.append({"symbol": symbol, "date": row.date.date(), "store_move": round(row.store_move, 3),
                          "angel_move": round(row.angel_move, 3), "kind": kind, "factor": factor})
        if n % 20 == 0:
            print(f"  {n}/{len(securities)} checked, {len(found)} differences")

    report = pd.DataFrame(found, columns=["symbol", "date", "store_move", "angel_move", "kind", "factor"])
    report.to_csv(out / "crosscheck.csv", index=False)
    missed = report[report.kind == "missed_in_store"]
    pd.DataFrame([xc.as_action(r.symbol, pd.Timestamp(r.date), r.factor) for r in missed.itertuples()],
                 columns=["SYMBOL", "EX-DATE", "PURPOSE"]).to_csv(out / "suggested.csv", index=False)

    print(f"\nChecked {len(securities) - len(skipped)} stocks, skipped {len(skipped)}.")
    for line in skipped[:5]:
        print("  ", line)
    print("Differences:", report.kind.value_counts().to_dict())
    if len(missed):
        print("\nLikely missed splits or bonuses:")
        print(missed[["symbol", "date", "store_move", "angel_move", "factor"]].head(40).to_string(index=False))
        print(f"\nAfter reviewing {out / 'suggested.csv'}, copy it to {out / 'manual'} and rebuild.")


if __name__ == "__main__":
    main()
