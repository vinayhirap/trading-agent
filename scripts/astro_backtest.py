"""python scripts/astro_backtest.py                      daily NIFTY 50 from Yahoo
python scripts/astro_backtest.py --minute-dir <folder>  1-minute CSVs, also tests hora and Rahu Kaal"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.astro import backtest, ml  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--minute-dir")
args = ap.parse_args()

minutes = None
if args.minute_dir:
    files = sorted(Path(args.minute_dir).rglob("*.csv"))
    minutes = pd.concat(pd.read_csv(f, parse_dates=["Timestamp"]) for f in files)
    minutes = minutes.set_index("Timestamp").sort_index()
    minutes.columns = minutes.columns.str.lower()
    bars = minutes.resample("D").agg({"open": "first", "close": "last"}).dropna()
    source = "1-minute CSV files"
else:
    import yfinance as yf
    bars = yf.download("^NSEI", start="2007-09-17", auto_adjust=False, progress=False)
    if bars.empty:
        sys.exit("Yahoo returned no data.")
    if isinstance(bars.columns, pd.MultiIndex):
        bars.columns = bars.columns.get_level_values(0)
    bars.columns = bars.columns.str.lower()
    bars = bars[["open", "close"]].dropna()
    source = "Yahoo ^NSEI"
bars = bars[bars.index.day_of_week < 5]  # weekend special sessions left out

report = backtest.run(bars)
report["source"] = source
report["ml"] = ml.run(bars)
if minutes is not None:
    report["windows"] = backtest.intraday_windows(minutes)
(ROOT / "data" / "astro_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
print(json.dumps(report, indent=1))
