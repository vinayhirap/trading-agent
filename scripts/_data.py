"""Daily candles for the signal scripts: closed days only."""
from datetime import datetime
from zoneinfo import ZoneInfo

from src.data.manager import DataManager
from src.data.models import Interval

IST = ZoneInfo("Asia/Kolkata")


def daily(manager: DataManager, symbol: str, days: int):
    name = symbol if symbol == "NIFTY50" else f"{symbol}.NS"
    df = manager.get_ohlcv(name, Interval.D1, days_back=days, force_refresh=True)
    if df.empty:
        return df
    local = df.index.tz_convert(IST) if df.index.tz else df.index
    df = df[local.date < datetime.now(IST).date()].copy()      # today's candle may still be forming
    df.index = local[local.date < datetime.now(IST).date()].tz_localize(None).normalize()
    return df[~df.index.duplicated(keep="last")]
