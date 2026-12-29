"""
Daily candles for the signal scripts: closed days only, exact NSE tickers.

Deliberately not DataManager: its symbol lookup matches text inside company names
(LT.NS returns TCS, ITC.NS returns Bitcoin).
"""
import sys
import time
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd
import yfinance as yf
from loguru import logger

IST = ZoneInfo("Asia/Kolkata")


def quiet() -> None:
    logger.remove()
    logger.add(sys.stderr, level="WARNING")


def daily(symbol: str, days: int, suffix: str = ".NS") -> pd.DataFrame:
    """Empty frame when there is no data."""
    ticker = "^NSEI" if symbol == "NIFTY50" else f"{symbol}{suffix}"
    today = datetime.now(IST).date()
    df = pd.DataFrame()
    for attempt in range(3):            # Yahoo fails now and then and works on the next try
        try:
            df = yf.Ticker(ticker).history(start=str(today - timedelta(days=days)),
                                           interval="1d", auto_adjust=True)
        except Exception as e:
            logger.warning(f"{ticker}: {type(e).__name__}: {e}")
        if not df.empty:
            break
        if attempt < 2:
            time.sleep(2 * (attempt + 1))
    if df.empty:
        return df
    df.columns = [c.lower() for c in df.columns]
    index = df.index.tz_convert(IST).tz_localize(None) if df.index.tz else df.index
    df.index = index.normalize()
    df = df[["open", "high", "low", "close", "volume"]].dropna(subset=["close"])
    df = df[df.index.date < today]              # today's candle may still be forming
    return df[~df.index.duplicated(keep="last")]
