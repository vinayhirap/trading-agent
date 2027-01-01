"""
Score the logged option chain and breadth readings.    python scripts/score_readings.py
Rules fixed beforehand in docs/notes/oi.md and today.md. No verdict before 60 logged days.
"""
from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd

NEEDED = 60


def morning(rows: pd.DataFrame) -> pd.DataFrame:
    t = pd.to_datetime(rows["time"])
    keep = (t.dt.strftime("%H:%M") >= "09:30") & (t.dt.strftime("%H:%M") <= "09:45")
    out = rows[keep].assign(day=t[keep].dt.date)
    return out.assign(expires=pd.to_datetime(out["expiry"], format="%d-%b-%Y").dt.date)


def score_oi(rows: pd.DataFrame, closes: dict) -> dict:
    """{rule: (days, hits, days the market rose)} for the direction rules."""
    results: dict = {}

    def add(name, day, hit, up):
        n, h, u = results.get(name, (0, 0, 0))
        results[name] = (n + 1, h + bool(hit), u + bool(up))

    for day, g in morning(rows).groupby("day"):
        if day not in closes:
            continue
        expiries = sorted(g["expires"].unique())
        near = g[g["expires"] == expiries[0]].drop_duplicates("strike", keep="first").sort_values("strike")
        spot, atm, close = near["spot"].iloc[0], near["atm"].iloc[0], closes[day]
        up = close > spot
        strikes = near["strike"].tolist()
        i = strikes.index(atm)
        if expiries[0] != day:
            for name, chosen in (("R31", near.iloc[max(0, i - 5):i + 6].query("strike != @atm")),
                                 ("R45", near.iloc[max(0, i - 5):i + 6])):
                down = chosen["call_oi"].sum() > chosen["put_oi"].sum()
                add(name, day, down != up, up)
        if len(expiries) > 1:
            far = g[(g["expires"] == expiries[1]) & (g["strike"] > g["spot"])].drop_duplicates("strike")
            add("R58", day, (far["call_oi"].sum() > far["put_oi"].sum()) != up, up)
        add("R47 closed above the top call OI strike", day, close > near.loc[near["call_oi"].idxmax(), "strike"], up)
        add("R47 closed below the top put OI strike", day, close < near.loc[near["put_oi"].idxmax(), "strike"], up)
        at = near[near["strike"] == atm].iloc[0]
        add("Straddle: close within range", day, abs(close - spot) <= at["call_ltp"] + at["put_ltp"], up)
    return results


def score_breadth(rows: pd.DataFrame, closes: dict) -> tuple:
    """(days with more advances, of which up; all days, of which up), from the 09:31 level."""
    days = [(r.advances_500 > r.declines_500, closes[d] > r.nifty)
            for r in rows.itertuples() if (d := datetime.strptime(r.date, "%Y-%m-%d").date()) in closes]
    wide = [up for more, up in days if more]
    return len(wide), sum(wide), len(days), sum(up for _, up in days)


def nifty_closes(since) -> dict:
    import yfinance as yf
    close = yf.Ticker("^NSEI").history(start=str(since), auto_adjust=False)["Close"].dropna()
    today = datetime.now().date()
    return {t.date(): float(v) for t, v in close.items() if t.date() < today}      # finished days only


def main() -> None:
    files = sorted((ROOT / "data" / "options").glob("NIFTY_*.csv"))
    breadth = ROOT / "data" / "context" / "breadth.csv"
    oi = pd.concat([pd.read_csv(f) for f in files]) if files else None
    wide = pd.read_csv(breadth) if breadth.exists() else None
    starts = ([str(pd.to_datetime(oi["time"]).min().date())] if oi is not None else []) + \
             ([wide["date"].min()] if wide is not None else [])
    if not starts:
        sys.exit("Nothing logged yet.")
    closes = nifty_closes(min(starts))
    if oi is not None:
        for name, (n, hits, up) in score_oi(oi, closes).items():
            note = "" if n >= NEEDED else f"  (too few: {n} of {NEEDED}, no verdict)"
            base = "" if name.startswith(("R47", "Straddle")) else f", 'always up' {100 * up / n:.0f}%"
            print(f"{name}: {100 * hits / n:.0f}% of {n} days{base}{note}")
    if wide is not None:
        n, ups, total, all_up = score_breadth(wide, closes)
        note = "" if total >= NEEDED else f"  (too few: {total} of {NEEDED}, no verdict)"
        print(f"Breadth: up {100 * ups / n if n else 0:.0f}% of {n} wide days, "
              f"{100 * all_up / total if total else 0:.0f}% of all {total}{note}")


if __name__ == "__main__":
    main()
