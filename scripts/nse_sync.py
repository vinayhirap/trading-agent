"""
Download NSE daily files and build the local price store.

    python scripts/nse_sync.py                      # from the last downloaded day
    python scripts/nse_sync.py --from 2016-01-01    # first run, or to go further back
    python scripts/nse_sync.py --build-only
"""
import argparse
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import nse_store


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", type=date.fromisoformat)
    ap.add_argument("--to", dest="end", type=date.fromisoformat, default=date.today())
    ap.add_argument("--build-only", action="store_true")
    args = ap.parse_args()

    if not args.build_only:
        have = sorted((nse_store.DATA_DIR / "raw").glob("bhav_*.zip"))
        if args.start:
            start = args.start
        elif have:
            start = datetime.strptime(have[-1].stem[-8:], "%Y%m%d").date() - timedelta(days=7)
        else:
            start = date(2016, 1, 1)
        print(f"Downloading {start} to {args.end}. You can stop and run again.")
        try:
            stats = nse_store.download(start, args.end)
        except nse_store.Blocked as e:
            sys.exit(str(e))
        print(f"Downloaded {stats['downloaded']} files, {len(stats['failed'])} failed.")
        for line in stats["failed"][:10]:
            print("  ", line)

    try:
        result = nse_store.build()
    except FileNotFoundError as e:
        sys.exit(str(e))
    for key, value in result.items():
        print(f"{key:<12} {value}")
    if result["issues"].get("missing_days"):
        print("INCOMPLETE: there are gaps in the history (see missing_days in quality.csv). Run the download again.")
    print(f"Check {nse_store.DATA_DIR / 'quality.csv'} before using the data.")


if __name__ == "__main__":
    main()
