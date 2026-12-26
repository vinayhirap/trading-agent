"""
Test the ranking models on unseen years and write predictions for the dashboard.

    python scripts/ml.py --fetch                 # first run: download 2005+ history
    python scripts/ml.py --trade-value 8000      # after that
"""
import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ml import data, delivery, engine


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fetch", action="store_true", help="download the history snapshot again")
    ap.add_argument("--trade-value", type=float, default=8000.0)
    ap.add_argument("--resume", action="store_true", help="reuse finished steps of a stopped run")
    args = ap.parse_args()
    if args.fetch or not (data.SNAPSHOT / "symbol_master.parquet").exists():
        data.fetch()
    got = delivery.update(delivery.days_needed(data.SNAPSHOT))
    print(f"Delivery files: {got['downloaded']} new, {got['failed']} failed")
    cache = ROOT / "data" / "ml" / "cache"
    if not args.resume:
        shutil.rmtree(cache, ignore_errors=True)
    rep = engine.run(trade_value=args.trade_value, cache=cache)
    print(f"\nPrices to {rep['asof']}")
    if rep["missing_inputs"]:
        print("Missing on the newest day:", ", ".join(rep["missing_inputs"]))
    for res in rep["horizons"].values():
        t = res["top"]["3"]
        print(f"\n{res['label']}: {'PASSED' if res['passed'] else 'FAILED'}  IC {res['ic']} (t {res['ic_t']})  "
              f"top3 {t['model_cagr_pct']}%/yr, worst daily fall {t['daily_max_dd_pct']}%  vs NIFTY {t['nifty_cagr_pct']}%/yr")
        for name, ok in res["checks"].items():
            print(f"   {'ok ' if ok else 'NO '} {name}")
    print("\nOpen http://127.0.0.1:8010/static/ml/index.html")


if __name__ == "__main__":
    main()
