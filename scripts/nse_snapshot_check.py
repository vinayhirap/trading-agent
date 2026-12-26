"""
Is the history that the ML models learn from correct? Compares it with your own NSE store.

    python scripts/nse_snapshot_check.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import nse_snapshot_check as sc
from src.data import nse_store, nse_universe


def main():
    out = nse_store.DATA_DIR
    if not (out / "prices.parquet").exists():
        sys.exit("No NSE store yet. Run win\\nse_sync.ps1 first.")
    if not (sc.SNAPSHOT / "symbol_master.parquet").exists():
        sys.exit("No history snapshot yet. Run: win\\ml.ps1 --fetch")
    universe = nse_universe.load(out) if (out / "universe.csv").exists() else None
    print("Comparing. This reads a few thousand files.")
    summary, found = sc.compare(dict(sc.snapshot_frames()),
                                sc.store_frames(nse_store.load_prices(adjusted=False, data_dir=out)), universe)
    found.to_csv(out / "snapshot_check.csv", index=False)
    for key, value in summary.items():
        print(f"{key:<36} {value}")
    moves = found[(found.issue == "adjusted_move") & found.in_universe]
    if len(moves):
        print("\nLargest disagreements in universe stocks (daily move, snapshot vs store):")
        size = (moves.snapshot - moves.store).abs().sort_values(ascending=False)
        print(moves.loc[size.index[:20], ["symbol", "date", "snapshot", "store"]].round(3).to_string(index=False))
    print(f"\nFull list: {out / 'snapshot_check.csv'}")


if __name__ == "__main__":
    main()
