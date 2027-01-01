"""Candles from Angel One through the login the live price feed already holds (no second login)."""
import threading
import time
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd
from loguru import logger

from src.data.models import Interval

IST = ZoneInfo("Asia/Kolkata")
MIN_GAP = 0.4          # seconds between candle requests: Angel One rejects bursts

# how Angel One says the login token is no longer accepted
EXPIRED = {"AG8001", "AG8002", "AB1010"}
RELOGIN_GAP = 600      # seconds; repeated logins get the account rate-limited
RETRY_WAITS = (1.5, 4.0)   # seconds before each repeat of a request that got no data back
COOL_OFF = 60              # seconds of silence after the limit is still refused: asking on only prolongs it

_gate = threading.Lock()
_last_call = 0.0
_login_lock = threading.Lock()
_quiet_until = 0.0
_last_login: float | None = None


def _wait_turn() -> None:
    """One queue for every caller (charts and MCX signals)."""
    global _last_call
    with _gate:
        time.sleep(max(0.0, _last_call + MIN_GAP - time.monotonic()))
        _last_call = time.monotonic()


def _log_in_again(ticker, rejected) -> bool:
    """Replace a rejected login. True if there is now a different one worth trying."""
    global _last_login
    with _login_lock:
        if ticker._smart_api is not rejected:      # another caller has already done it
            return True
        if _last_login is not None and time.monotonic() - _last_login < RELOGIN_GAP:
            return False
        _last_login = time.monotonic()
        logger.info("Angel One rejected the login token: logging in again")
        return ticker._authenticate()


def fetch(symbol: str, interval: Interval, days: int) -> pd.DataFrame:
    """UTC-indexed open, high, low, close, volume. Raises RuntimeError if Angel One cannot supply them."""
    from src.data.adapters.angel_one_adapter import ANGEL_INTERVAL_MAP, ANGEL_TOKENS
    from src.streaming.angel_one_ticker import NSE_TOKENS, angel_one_ticker

    api = getattr(angel_one_ticker, "_smart_api", None)
    if api is None or not getattr(angel_one_ticker, "_auth_token", None):
        raise RuntimeError("Angel One is not logged in")
    exchange, token = ANGEL_TOKENS.get(symbol) or NSE_TOKENS[symbol]
    now = datetime.now(IST)
    request = {"exchange": exchange, "symboltoken": token, "interval": ANGEL_INTERVAL_MAP[interval],
               "fromdate": f"{now - timedelta(days=days):%Y-%m-%d} 09:00", "todate": f"{now:%Y-%m-%d %H:%M}"}
    global _quiet_until
    if time.monotonic() < _quiet_until:
        raise RuntimeError("Angel One's request limit was reached")
    logged_in_again, waits = False, list(RETRY_WAITS)
    limited = False
    while True:
        _wait_turn()
        failed = None
        try:
            reply = api.getCandleData(request)
            code = str((reply or {}).get("errorCode") or (reply or {}).get("errorcode") or "")
        except Exception as e:      # the text can quote request headers: keep the type only
            reply, failed, code = None, type(e).__name__, ""
            limited = any(words in str(e).lower() for words in ("too many requests", "exceeding access rate"))
        if not logged_in_again and (code in EXPIRED or failed == "TokenException") and _log_in_again(angel_one_ticker, api):
            api, logged_in_again = angel_one_ticker._smart_api, True
            continue
        # a reply that is not data is how a refused burst arrives: wait and ask once more
        if waits and failed == "DataException":
            time.sleep(waits.pop(0))
            continue
        break
    if failed:
        if limited:
            _quiet_until = time.monotonic() + COOL_OFF
            raise RuntimeError("Angel One's request limit was reached")
        raise RuntimeError(f"Angel One request failed ({failed})")
    if code in EXPIRED:
        raise RuntimeError("Angel One login has expired: restart the app")
    if not reply or not reply.get("status") or not reply.get("data"):
        raise RuntimeError("Angel One sent no candles")
    df = pd.DataFrame(reply["data"], columns=["time", "open", "high", "low", "close", "volume"])
    df.index = pd.to_datetime(df.pop("time"), utc=True)
    df.index.name = "timestamp"
    return df.astype(float)
