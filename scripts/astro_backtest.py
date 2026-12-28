"""python scripts/astro_backtest.py                      daily NIFTY 50 from Yahoo
python scripts/astro_backtest.py --minute-dir <folder>  1-minute CSVs, also tests hora and Rahu Kaal"""
import argparse
import json
import os
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if sys.stdout is None:  # started by the scheduled task (pythonw has no console)
    (ROOT / "logs").mkdir(exist_ok=True)
    sys.stdout = sys.stderr = open(ROOT / "logs" / "astro.log", "w", encoding="utf-8", buffering=1)
sys.path.insert(0, str(ROOT))
from src.astro import backtest, drivers, ml, outlook, slots  # noqa: E402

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

# A bar for a session still trading is not a close: drop it.
now = pd.Timestamp.now(tz="Asia/Kolkata")
if (now.hour, now.minute) < (15, 45):
    bars = bars[bars.index.date < now.date()]
report = backtest.run(bars)
vix = None
try:  # only sizes the 1-week range; without it the range comes from recent price swings
    import yfinance

    got = yfinance.download("^INDIAVIX", start="2007-09-17", auto_adjust=False, progress=False)
    if not got.empty:
        vix = got["Close"].squeeze("columns") if isinstance(got["Close"], pd.DataFrame) else got["Close"]
except Exception as e:
    print(f"India VIX not available: {type(e).__name__}")
path = ROOT / "data" / "astro_report.json"
try:  # the live record carries over from earlier runs; a damaged file stops the run so it is not lost
    saved = json.loads(path.read_text(encoding="utf-8"))
except FileNotFoundError:
    saved = {}
log = saved.get("outlook", {}).get("log", [])
report["outlook"] = outlook.run(bars, log, now.tz_localize(None), vix)
report["updated"] = now.strftime("%d %b %Y %H:%M")
report["source"] = source
report["session"] = outlook.review(bars, report["outlook"]["log"])
report["ml"] = ml.run(bars)
if minutes is not None:
    report["windows"] = backtest.intraday_windows(minutes)
import yfinance  # noqa: E402

us = yfinance.download(drivers.US, start="2007-01-01", auto_adjust=False, progress=False)
if not us.empty:
    us = us["Close"]
    us = us[us.index + pd.Timedelta(hours=27) <= now.tz_localize(None)]  # finished US sessions only
    report["drivers"] = drivers.run(bars, us, saved.get("drivers", {}).get("log", []), now.tz_localize(None))
    for r in report["drivers"]["rows"]:
        print(f"{r['what']:45} hit {r['hit']}% (always UP {r['always_up']}%)  net a year {r['net_a_year']}")
elif "drivers" in saved:
    report["drivers"] = saved["drivers"]  # keep the record if the download fails
model = slots.load()
if model:
    hourly = yfinance.download("^NSEI", period="55d", interval="5m", auto_adjust=False, progress=False)
    if not hourly.empty:
        if isinstance(hourly.columns, pd.MultiIndex):
            hourly.columns = hourly.columns.get_level_values(0)
        hourly.columns = hourly.columns.str.lower()
        hourly.index = hourly.index.tz_convert("Asia/Kolkata").tz_localize(None)
        hourly = hourly[hourly.index + pd.Timedelta(minutes=5) <= now.tz_localize(None)]  # finished hours only
        report["hourly_forward"] = slots.forward(model, hourly, saved.get("hourly_forward", {}).get("seen"))
        report["session"]["windows"] = slots.review(model, hourly, bars.index[-1].date())
    elif "hourly_forward" in saved:
        report["hourly_forward"] = saved["hourly_forward"]
tmp = path.with_suffix(f".{os.getpid()}.tmp")  # a manual run and the scheduled one must not share it
tmp.write_text(json.dumps(report, indent=1), encoding="utf-8")
tmp.replace(path)  # an interrupted run cannot leave half a record
for r in report["outlook"]["ranges"]:
    print(f"range {r['horizon']:8} to {r['to']}: {r['low']} to {r['high']}  held {r['held_all']}% "
          f"(since 2023 {r['held_recent']}%)")
for r in report["outlook"]["rows"]:
    print(f"{r['horizon']:8} {r['method']:14} {r['signal']:8} {r['from']} to {r['to']}  "
          f"hit {r['recent']['hit']}% (always UP {r['recent']['always_up']}%)  edge={r['edge']}")
