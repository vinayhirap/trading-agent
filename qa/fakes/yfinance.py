"""Offline stand-in for Yahoo. Copied into the QA sandbox only; never used by the real app.

Prices are a fixed function of ticker and time, so every process sees the same numbers.
"""
import zlib

import numpy as np
import pandas as pd

__version__ = "0.0-qa-fake"

BASE = {"^NSEI": 24000.0, "^NSEBANK": 52000.0, "^BSESN": 79000.0, "INR=X": 90.0, "USDINR=X": 90.0,
        "BTC-USD": 60000.0, "GC=F": 2400.0, "CL=F": 75.0, "SBIN.NS": 800.0, "WIPRO.NS": 300.0,
        "TATASTEEL.NS": 160.0, "ITC.NS": 420.0}
STEP = {"1m": "1min", "5m": "5min", "15m": "15min", "30m": "30min", "60m": "60min", "1h": "60min",
        "1d": "1D", "1wk": "7D"}
DAYS = {"1d": 1, "5d": 5, "1mo": 30, "3mo": 91, "6mo": 182, "1y": 365, "2y": 730, "5y": 1825, "max": 1825}


def base(ticker: str) -> float:
    return BASE.get(ticker, 100.0 + zlib.crc32(ticker.encode()) % 900)


def _close(ticker: str, index: pd.DatetimeIndex) -> np.ndarray:
    days = (index - pd.Timestamp("2020-01-01", tz="UTC")).total_seconds().to_numpy() / 86400
    seed = zlib.crc32(ticker.encode()) % 1000
    noise = np.modf(np.sin(days * 12.9898 + seed) * 43758.5453)[0]
    wave = 0.09 * np.sin((days + seed) / 23) + 0.035 * np.sin((days + seed) / 4.3)
    return base(ticker) * (1 + wave + 0.006 * noise)


def _frame(ticker, period=None, interval="1d", start=None, end=None) -> pd.DataFrame:
    step = STEP.get(interval, "1D")
    now = pd.Timestamp.now(tz="UTC")
    last = min(pd.to_datetime(end, utc=True), now) if end is not None else now
    last = last.floor(step if step != "7D" else "1D")
    first = (pd.to_datetime(start, utc=True) if start is not None
             else last - pd.Timedelta(days=DAYS.get(period or "1mo", 30)))
    if step == "1D":
        index = pd.bdate_range(first.normalize(), last.normalize(), tz="UTC")
    else:
        index = pd.date_range(max(first, last - pd.Timedelta(step) * 2000).floor(step), last, freq=step)
    if not len(index):
        return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])
    close = _close(ticker, index)
    opn = np.concatenate([[close[0]], close[:-1]])
    return pd.DataFrame({"Open": opn, "High": np.maximum(opn, close) * 1.006,
                         "Low": np.minimum(opn, close) * 0.994, "Close": close,
                         "Volume": 100000 + 5000 * np.abs(np.sin(np.arange(len(index))))}, index=index)


class _Fast(dict):
    def __getattr__(self, name):
        return self[name]


class Ticker:
    def __init__(self, ticker):
        self.ticker = ticker

    def history(self, period=None, interval="1d", start=None, end=None, **_):
        return _frame(self.ticker, period, interval, start, end)

    @property
    def fast_info(self):
        price = float(_frame(self.ticker, "5d")["Close"].iloc[-1])
        return _Fast(last_price=price, lastPrice=price, previous_close=price)

    @property
    def info(self):
        return {"longName": self.ticker, "sector": "Technology", "industry": "Software",
                "marketCap": 5e11, "trailingPE": 22.0, "priceToBook": 4.0, "returnOnEquity": 0.18,
                "debtToEquity": 30.0, "profitMargins": 0.14, "revenueGrowth": 0.11,
                "earningsGrowth": 0.12, "dividendYield": 1.1, "currentPrice": self.fast_info.last_price}

    @property
    def calendar(self):
        return {}

    news: list = []


def download(tickers, period=None, interval="1d", start=None, end=None, **_):
    names = tickers.split() if isinstance(tickers, str) else list(tickers)
    frames = {t: _frame(t, period, interval, start, end) for t in names}
    out = pd.concat(frames, axis=1)
    return out.swaplevel(axis=1).sort_index(axis=1)
