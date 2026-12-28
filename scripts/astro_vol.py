"""python scripts/astro_vol.py                     NIFTY and India VIX from Yahoo
python scripts/astro_vol.py --data-dir <folder>   nifty.csv and vix.csv with date, open, high, low, close"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.astro import vol  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data-dir")
args = ap.parse_args()
if args.data_dir:
    bars, vix = (pd.read_csv(Path(args.data_dir) / f, index_col=0, parse_dates=True) for f in ("nifty.csv", "vix.csv"))
else:
    import yfinance as yf

    def get(ticker):
        df = yf.download(ticker, start="2007-09-17", auto_adjust=False, progress=False)
        if df.empty:
            sys.exit(f"Yahoo returned no data for {ticker}.")
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df.columns = df.columns.str.lower()
        today = pd.Timestamp.now(tz="Asia/Kolkata").date()
        return df[["open", "high", "low", "close"]].dropna().loc[lambda d: d.index.date < today]

    bars, vix = get("^NSEI"), get("^INDIAVIX")
bars = bars[bars.index.dayofweek < 5]
print(f"NIFTY {len(bars)} days, {bars.index[0].date()} to {bars.index[-1].date()}")

best = {}
for n, label in ((1, "1 day"), (5, "1 week")):
    r = vol.compare_ranges(bars, vix["close"], n)
    best[n] = r["best_old"]
    print(f"\n{label}: score (lower is better) / closes held / half width")
    for m, t in r["table"].items():
        print(f"  {m:8}", "   ".join(f"{p} {v['score']:.3f} / {v['held']:.1f}% / {v['width']:.2f}% ({v['days']}d)"
                                    for p, v in t.items()))
    print("  passed:", r["passed"] or "none", " use:", r["use"])
r = vol.sky_and_size(bars, vix["close"], best[1])
print(f"\nSky and the size of the next move (on the '{best[1]}' estimate)")
for name in ("weekday_only", "with_sky"):
    print(f"  {name:13}", "   ".join(f"{p} {v['score']:.4f} / {v['held']:.1f}%" for p, v in r[name].items()))
print(f"  real sky beat {r['beat_made_up_skies']} of {r['controls']} made-up skies.  passed: {r['passed']}")
