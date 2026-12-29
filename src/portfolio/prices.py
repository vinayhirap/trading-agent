"""Daily prices for a holding: NSE first, then BSE for shares listed only there."""
import pandas as pd

from scripts._data import daily


def holding_daily(symbol: str, days: int) -> pd.DataFrame:
    df = daily(symbol, days)
    if df.empty and symbol != "NIFTY50":
        df = daily(symbol, days, suffix=".BO")
    return df
