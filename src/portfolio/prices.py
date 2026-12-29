"""Daily prices for a holding: NSE first, BSE for shares listed only there or when NSE lags."""
import pandas as pd

from scripts._data import daily


def holding_daily(symbol: str, days: int) -> pd.DataFrame:
    df = daily(symbol, days)
    if df.empty and symbol != "NIFTY50":
        df = daily(symbol, days, suffix=".BO")
    return df


def from_bse(symbol: str, df: pd.DataFrame, upto: pd.Timestamp) -> pd.DataFrame:
    """Add the sessions Yahoo's NSE series is missing, using BSE closes."""
    other = daily(symbol, 15, suffix=".BO")
    if other.empty:
        return df
    newer = other[(other.index > df.index[-1]) & (other.index <= upto)]
    if newer.empty:
        return df
    # BSE volume is a fraction of NSE volume, so it is left out rather than mixed in
    return pd.concat([df, newer.assign(volume=float("nan"))])
