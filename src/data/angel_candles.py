"""Candles from Angel One through the login the live price feed already holds (no second login)."""
import threading
import time
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd

from src.data.models import Interval

IST = ZoneInfo("Asia/Kolkata")
MIN_GAP = 0.4          # seconds between candle requests: Angel One rejects bursts

_gate = threading.Lock()
_last_call = 0.0


def _wait_turn() -> None:
    """One queue for every caller (charts and MCX signals)."""
    global _last_call
    with _gate:
        time.sleep(max(0.0, _last_call + MIN_GAP - time.monotonic()))
        _last_call = time.monotonic()


def fetch(symbol: str, interval: Interval, days: int) -> pd.DataFrame:
    """UTC-indexed open, high, low, close, volume. Raises RuntimeError if Angel One cannot supply them."""
    from src.data.adapters.angel_one_adapter import ANGEL_INTERVAL_MAP, ANGEL_TOKENS
    from src.streaming.angel_one_ticker import NSE_TOKENS, angel_one_ticker

    api = getattr(angel_one_ticker, "_smart_api", None)
    if api is None or not getattr(angel_one_ticker, "_auth_token", None):
        raise RuntimeError("Angel One is not logged in")
    exchange, token = ANGEL_TOKENS.get(symbol) or NSE_TOKENS[symbol]
    _wait_turn()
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
    df.index.name = "timestamp"
    return df.astype(float)
