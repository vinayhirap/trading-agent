"""Candles for the Charts page: Angel One through the live feed's session, else Yahoo, always labelled."""
import threading
import time
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pandas as pd
from loguru import logger

from src.data.models import Interval

IST = ZoneInfo("Asia/Kolkata")
IST_SECONDS = 19800
# name: (interval fetched, days of history)
SPANS = {"5m": (Interval.M5, 5), "15m": (Interval.M15, 20), "1h": (Interval.H1, 90),
         "1d": (Interval.D1, 750), "1wk": (Interval.D1, 1800)}
MCX = {"GOLD", "SILVER", "CRUDEOIL", "NATURALGAS", "COPPER", "ZINC", "ALUMINIUM"}
CRYPTO = {"BTC", "ETH"}

_cache: dict = {}
_lock = threading.Lock()          # one request to the broker at a time, to stay under its rate limit


def _angel(symbol: str, interval: Interval, days: int) -> pd.DataFrame:
    from src.data.adapters.angel_one_adapter import ANGEL_INTERVAL_MAP, ANGEL_TOKENS
    from src.streaming.angel_one_ticker import angel_one_ticker

    api = getattr(angel_one_ticker, "_smart_api", None)
    if api is None or not getattr(angel_one_ticker, "_auth_token", None):
        raise RuntimeError("Angel One is not logged in")
    exchange, token = ANGEL_TOKENS[symbol]
    now = datetime.now(IST)
    try:
        reply = api.getCandleData({"exchange": exchange, "symboltoken": token,
                                   "interval": ANGEL_INTERVAL_MAP[interval],
                                   "fromdate": f"{now - timedelta(days=days):%Y-%m-%d} 09:00",
                                   "todate": f"{now:%Y-%m-%d %H:%M}"})
    except Exception as e:          # the text can quote request headers: keep the type only
        raise RuntimeError(f"Angel One request failed ({type(e).__name__})") from None
    if not reply or not reply.get("status") or not reply.get("data"):
        raise RuntimeError("Angel One sent no candles")
    df = pd.DataFrame(reply["data"], columns=["time", "open", "high", "low", "close", "volume"])
    df.index = pd.to_datetime(df.pop("time"), utc=True)
    return df.astype(float)


def _yahoo(symbol: str, interval: Interval, days: int) -> pd.DataFrame:
    from src.data.adapters.yfinance_adapter import YFinanceAdapter

    end = datetime.now(timezone.utc) + timedelta(days=1)
    return YFinanceAdapter().fetch_ohlcv(symbol, interval, end - timedelta(days=days + 1), end)


def _rows(df: pd.DataFrame, name: str) -> list[dict]:
    df = df.dropna(subset=["open", "high", "low", "close"]).sort_index()
    df = df[~df.index.duplicated(keep="last")]
    df.index = df.index.tz_convert(IST)
    if name == "1wk":
        df = df.resample("W-MON", label="left", closed="left").agg(
            {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna()
    daily = name in ("1d", "1wk")
    return [{"time": f"{t:%Y-%m-%d}" if daily else int(t.timestamp()) + IST_SECONDS,
             "open": round(r.open, 4), "high": round(r.high, 4), "low": round(r.low, 4),
             "close": round(r.close, 4), "volume": float(r.volume) if pd.notna(r.volume) else 0.0}
            for t, r in zip(df.index, df.itertuples())]


def _fetch(symbol: str, name: str) -> dict:
    interval, days = SPANS[name]
    note = ""
    if symbol not in CRYPTO:
        try:
            return {"ok": True, "source": "Angel One", "unit": "rupees", "note": "",
                    "candles": _rows(_angel(symbol, interval, days), name)}
        except Exception as e:
            note = str(e) if isinstance(e, RuntimeError) else type(e).__name__
            logger.warning(f"candles {symbol} {name}: {note}")
        if symbol in MCX:           # Yahoo only has US dollar futures, a different price
            return {"ok": False, "error": f"MCX candles need Angel One. {note}."}
    rows = _rows(_yahoo(symbol, interval, days), name)
    if not rows:
        return {"ok": False, "error": f"No candles came back. {note}".strip()}
    return {"ok": True, "source": "Yahoo, may be delayed", "note": note, "candles": rows,
            "unit": "US dollars" if symbol in CRYPTO else "rupees"}


def load(symbol: str, name: str) -> dict:
    from src.data.adapters.angel_one_adapter import ANGEL_TOKENS

    if name not in SPANS or symbol not in set(ANGEL_TOKENS) | CRYPTO:
        return {"ok": False, "error": "Unknown symbol or interval"}
    keep = 300 if name in ("1d", "1wk") else 30
    with _lock:
        hit = _cache.get((symbol, name))
        if hit and time.monotonic() - hit[0] < keep:
            return hit[1]
        try:
            result = _fetch(symbol, name)
        except Exception as e:
            logger.warning(f"candles {symbol} {name}: {type(e).__name__}")
            return {"ok": False, "error": f"Candles could not be loaded ({type(e).__name__})."}
        if result["ok"]:
            _cache[(symbol, name)] = (time.monotonic(), result)
        return result
