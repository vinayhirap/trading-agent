"""
Daily prices for a holding. Yahoo sometimes has no close for the last sessions of a share, so
missing days are read from NSE's own end-of-day file (bhavcopy), with Yahoo's BSE series as backup.
"""
from pathlib import Path

import pandas as pd
import requests

from scripts._data import daily
from src.data.nse_store import bhav_url, parse_bhav

CACHE = Path(__file__).resolve().parents[2] / "data" / "cache" / "bhav"
AGENT = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}


def holding_daily(symbol: str, days: int) -> pd.DataFrame:
    df = daily(symbol, days)
    if df.empty and symbol != "NIFTY50":
        df = daily(symbol, days, suffix=".BO")
    return df


def nse_day(day: pd.Timestamp, problems: set) -> pd.DataFrame:
    """One day's official NSE prices, kept on disk once downloaded. Empty if NSE did not give it."""
    path = CACHE / f"bhav_{day:%Y%m%d}.zip"
    try:
        if not path.exists():
            reply = requests.get(bhav_url(day.date()), headers=AGENT, timeout=30)
            if reply.status_code != 200 or not reply.content.startswith(b"PK"):
                problems.add(f"NSE price file for {day.date()}: HTTP {reply.status_code}")
                return pd.DataFrame()
            CACHE.mkdir(parents=True, exist_ok=True)
            part = path.with_suffix(".part")
            part.write_bytes(reply.content)
            part.replace(path)
        return parse_bhav(path, day)
    except Exception as e:           # no network or a damaged file must not stop the analysis
        path.unlink(missing_ok=True)
        problems.add(f"NSE price file for {day.date()}: {type(e).__name__}")
        return pd.DataFrame()


def fill_missing(symbol: str, df: pd.DataFrame, sessions: pd.DatetimeIndex, problems: set) -> pd.DataFrame:
    """Add the sessions after the series' last date: NSE's file first, then BSE."""
    missing = sessions[sessions > df.index[-1]][-10:]      # a longer gap is a suspension, not a late feed
    found = {}
    for day in missing:
        table = nse_day(day, problems)
        row = table[table["symbol"] == symbol] if len(table) else table
        if len(row):
            found[day] = row.iloc[0][["open", "high", "low", "close", "volume"]].astype(float)
    if len(found) < len(missing):
        other = daily(symbol, 20, suffix=".BO")
        for day in missing:
            if day not in found and day in other.index:
                # BSE volume is a fraction of NSE volume, so it is left out rather than mixed in
                found[day] = other.loc[day].copy()
                found[day]["volume"] = float("nan")
    if not found:
        return df
    return pd.concat([df, pd.DataFrame(found).T.sort_index()])
