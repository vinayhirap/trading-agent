"""
Build the month-by-month stock universe from the NSE store. Run again after every store rebuild.

    python scripts/nse_universe.py              # top 200
    python scripts/nse_universe.py --top 500
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import nse_store, nse_universe


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=200)
    args = ap.parse_args()
    out = nse_store.DATA_DIR
    if not (out / "prices.parquet").exists():
        sys.exit("No NSE store yet. Run win\\nse_sync.ps1 first.")
    prices = nse_store.load_prices(adjusted=False, data_dir=out)
    universe = nse_universe.build(prices, top=args.top)
    if universe.empty:
        sys.exit("Not enough history: six months of sessions are needed.")
    universe.to_csv(out / "universe.csv", index=False)
    print(f"{universe['as_of'].nunique()} months, {universe['sid'].nunique()} different stocks, "
          f"{universe['as_of'].min():%b %Y} to {universe['as_of'].max():%b %Y}")
    print(nse_universe.survivors(universe, prices).to_string())
    latest = universe[universe["as_of"] == universe["as_of"].max()]
    print("\nLatest top 10:", ", ".join(latest.head(10)["symbol"]))
    print(f"Saved to {out / 'universe.csv'}")


if __name__ == "__main__":
    main()
