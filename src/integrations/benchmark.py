"""NIFTY 50 with dividends, cached so the forward test can be compared with simply holding it."""
from pathlib import Path

import pandas as pd

from src.integrations.alerts import DATA_DIR, ensure_dir
from src.risk.costs import round_trip


def refresh(data_dir: Path = DATA_DIR, fetch=None) -> str:
    """Save NIFTY 50 daily closes. Returns the last date saved."""
    if fetch is None:
        from scripts._data import daily, quiet
        quiet()
        fetch = lambda: daily("NIFTY50", 800)
    df = fetch()
    if df is None or len(df) == 0:
        raise ValueError("no NIFTY 50 history received")
    close = df["close"].copy()
    index = pd.DatetimeIndex(close.index)
    close.index = (index.tz_localize(None) if index.tz is not None else index).normalize()
    close = close[~close.index.duplicated(keep="last")].sort_index()
    close.rename_axis("date").to_csv(ensure_dir(data_dir) / "nifty.csv")
    return f"{close.index[-1]:%Y-%m-%d}"


def load(data_dir: Path = DATA_DIR) -> pd.Series | None:
    """Total-return series, or None if nothing is cached."""
    path = data_dir / "nifty.csv"
    if not path.exists():
        return None
    from src.research.data import benchmark
    try:
        close = pd.read_csv(path, index_col="date", parse_dates=["date"])["close"]
        return benchmark(close)[0] if len(close) else None
    except (OSError, ValueError, KeyError, TypeError):
        return None                       # a damaged cache means "not compared"


def hold_return(series: pd.Series | None, start, end, capital: float) -> float | None:
    """Buy at the last close before `start`, hold to `end`, pay delivery charges. None if not covered."""
    if series is None or len(series) == 0:
        return None
    start, end = pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize()
    before, upto = series[series.index < start], series[series.index <= end]
    if before.empty or (end - upto.index[-1]).days > 5 or (start - before.index[-1]).days > 10:
        return None
    first, last = float(before.iloc[-1]), float(upto.iloc[-1])
    units = capital / first
    return last / first - 1 - round_trip(first, last, units) / capital
