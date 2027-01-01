"""Candles for the Charts page: Angel One through the live feed's session, else Yahoo, always labelled."""
import threading
import time
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pandas as pd
from loguru import logger

from src.data.angel_candles import fetch as _angel
from src.data.models import Interval

IST = ZoneInfo("Asia/Kolkata")
IST_SECONDS = 19800
# name: (interval fetched, days of history)
SPANS = {"1m": (Interval.M1, 6), "5m": (Interval.M5, 30), "15m": (Interval.M15, 55), "1h": (Interval.H1, 90),
         "1d": (Interval.D1, 750), "1wk": (Interval.D1, 1800)}
MCX = {"GOLD", "SILVER", "CRUDEOIL", "NATURALGAS", "COPPER", "ZINC", "ALUMINIUM"}
CURRENCY = {"USDINR", "EURINR", "GBPINR", "JPYINR"}
INDICES = {"NIFTY50", "BANKNIFTY", "NIFTYIT", "FINNIFTY", "SENSEX"}
CRYPTO = {"BTC", "ETH"}
FALLBACK_KEEP = 30      # a stand-in answer is kept briefly, so Angel One is tried again soon
STALE_LIMIT = 900       # how long old Angel One candles are preferred over switching source

_cache: dict = {}       # (symbol, interval) -> (stored at, keep for, result)
_locks: dict = {}       # one fetch per chart at a time; a slow one does not hold up the others
_stored: dict = {}      # (symbol, interval) -> wall clock of the cached answer
_guard = threading.Lock()


def symbols() -> set[str]:
    from src.data.adapters.angel_one_adapter import ANGEL_TOKENS
    from src.streaming.angel_one_ticker import NSE_TOKENS

    return set(ANGEL_TOKENS) | set(NSE_TOKENS) | CRYPTO


def _yahoo(symbol: str, interval: Interval, days: int) -> pd.DataFrame:
    from src.data.adapters.yfinance_adapter import YFinanceAdapter

    end = datetime.now(timezone.utc) + timedelta(days=1)
    return YFinanceAdapter().fetch_ohlcv(symbol, interval, end - timedelta(days=days + 1), end)


def _rows(df: pd.DataFrame, name: str) -> list[dict]:
    if df.empty:
        return []
    df = df.dropna(subset=["open", "high", "low", "close"]).sort_index()
    # a bar that cannot have happened would stretch the price scale and bend every average
    df = df[(df["low"] > 0) & (df["high"] >= df[["open", "close", "low"]].max(axis=1))
            & (df["low"] <= df[["open", "close"]].min(axis=1))]
    df = df[~df.index.duplicated(keep="last")]
    if df.empty:
        return []
    df.index = df.index.tz_convert(IST)
    if name == "1wk":
        first_day = df.index[0]
        df = df.resample("W-MON", label="left", closed="left").agg(
            {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna()
        if len(df) > 1 and first_day.weekday() > 0:      # history starts mid-week: not a whole candle
            df = df.iloc[1:]
    daily = name in ("1d", "1wk")
    return [{"time": f"{t:%Y-%m-%d}" if daily else int(t.timestamp()) + IST_SECONDS,
             "open": round(r.open, 4), "high": round(r.high, 4), "low": round(r.low, 4),
             "close": round(r.close, 4), "volume": float(r.volume) if pd.notna(r.volume) else 0.0}
            for t, r in zip(df.index, df.itertuples())]


def _contract(symbol: str) -> str:
    """Futures charts show one contract only, so say which."""
    if symbol not in MCX | CURRENCY:
        return ""
    from src.streaming.mcx_token_manager import get_tokens

    name = str(get_tokens().get(symbol, {}).get("symbol", ""))
    if not name or name.endswith("_FALLBACK"):
        return "Futures contract not confirmed from Angel One's list: check the price."
    return f"Futures contract {name}."


def _unit(symbol: str) -> str:
    return "US dollars" if symbol in CRYPTO else "points" if symbol in INDICES else "rupees"


# NSE and BSE closing auction, seconds after midnight IST (rule from 7 Dec 2026). Its index prints
# jump by hundreds of points and bend every intraday average.
AUCTION = (15 * 3600 + 30 * 60, 15 * 3600 + 45 * 60)


def _without_auction(symbol: str, rows: list[dict]) -> tuple[list[dict], str]:
    """Intraday NSE and BSE charts show normal trading only, and say when something was left out."""
    if symbol in MCX | CURRENCY | CRYPTO or not rows or not isinstance(rows[0]["time"], int):
        return rows, ""
    kept = [r for r in rows if not AUCTION[0] <= r["time"] % 86400 < AUCTION[1]]
    return kept, "" if len(kept) == len(rows) else "Closing auction candles (15:30 onwards) are not shown."


def _answer(symbol: str, source: str, note: str, rows: list[dict]) -> dict:
    rows, left_out = _without_auction(symbol, rows)
    note = " ".join(s for s in (note, left_out) if s)
    return {"ok": True, "symbol": symbol, "source": source, "unit": _unit(symbol), "note": note,
            "fetched": f"{datetime.now(IST):%H:%M:%S}", "stale": False, "candles": rows}


def missing(symbol: str, name: str, rows: list[dict]) -> int:
    """Candles absent between the first and last one of each day (NSE and BSE intraday only)."""
    step = STEPS.get(name)
    if not step or symbol in MCX | CURRENCY | CRYPTO:
        return 0
    days: dict = {}
    for r in rows:
        days.setdefault(r["time"] // 86400, []).append(r["time"])
    return sum((max(t) - min(t)) // step + 1 - len(t) for t in days.values())


def _previous_close(symbol: str, result: dict) -> float | None:
    """The close of the day before the newest candle, from the daily candles of the same source.
    The last intraday candle is not that figure, and differs from one candle length to another."""
    daily = load(symbol, "1d")
    if not daily.get("ok") or daily["source"] != result["source"]:
        return None
    day = f"{datetime.fromtimestamp(result['candles'][-1]['time'], timezone.utc):%Y-%m-%d}"
    return next((r["close"] for r in reversed(daily["candles"]) if r["time"] < day), None)


def _fetch(symbol: str, name: str, last_good: tuple | None) -> dict:
    interval, days = SPANS[name]
    note = ""
    if symbol not in CRYPTO:
        try:
            rows = _rows(_angel(symbol, interval, days), name)
            if rows:
                return _answer(symbol, "Angel One", _contract(symbol), rows)
            note = "Angel One sent no usable candles"
        except Exception as e:
            note = str(e) if isinstance(e, RuntimeError) else type(e).__name__
        logger.warning(f"candles {symbol} {name}: {note}")
        # one failed request must not swap the chart to another source with other prices
        if last_good and time.monotonic() - last_good[0] < STALE_LIMIT:
            old = last_good[2]
            return {**old, "stale": True,
                    "note": f"{note}. Showing the candles fetched at {old['fetched']} IST."}
        if symbol in MCX:           # Yahoo only has US dollar futures, a different price
            return {"ok": False, "error": f"MCX candles need Angel One. {note}."}
    rows = _rows(_yahoo(symbol, interval, days), name)
    if not rows:
        return {"ok": False, "error": f"No candles came back. {note}".strip()}
    said = [note + "." if note else ""]
    if symbol in CURRENCY:
        said.append("This is the spot rate, not the futures contract.")
    elif symbol not in CRYPTO | INDICES:
        said.append("Adjusted for splits and dividends, so older prices can differ from those traded.")
    return _answer(symbol, "Yahoo, may be delayed", " ".join(s for s in said if s), rows)


STEPS = {"1m": 60, "5m": 300, "15m": 900, "1h": 3600}


def load(symbol: str, name: str, fresh: bool = False) -> dict:
    if not fresh:                                  # the app's first chart request starts the alerts
        from web import pine_watch

        pine_watch.start()
    if name not in SPANS or symbol not in symbols():
        return {"ok": False, "error": "Unknown symbol or interval"}
    key = (symbol, name)
    with _guard:
        lock = _locks.setdefault(key, threading.Lock())
    with lock:
        hit = _cache.get(key)
        # an answer from before the latest candle closed is missing that candle's final values
        step = STEPS.get(name)
        closed_since = step and hit and hit[2].get("ok") and time.time() // step != _stored.get(key, 0) // step
        if hit and not fresh and not closed_since and time.monotonic() - hit[0] < hit[1]:
            return hit[2]
        last_good = _cache.get((*key, "angel"))
        try:
            result = _fetch(symbol, name, last_good)
        except Exception as e:
            logger.warning(f"candles {symbol} {name}: {type(e).__name__}")
            return {"ok": False, "error": f"Candles could not be loaded ({type(e).__name__})."}
        if result["ok"]:
            if name in STEPS and not result["stale"] and result["candles"]:
                gaps = missing(symbol, name, result["candles"])
                note = result["note"]
                if gaps:
                    note = f"{note} {gaps} candles are missing from this history.".strip()
                result = {**result, "note": note, "prev_close": _previous_close(symbol, result)}
            fresh_angel = result["source"] == "Angel One" and not result["stale"]
            keep = (300 if name in ("1d", "1wk") else 25) if fresh_angel or symbol in CRYPTO else FALLBACK_KEEP
            _cache[key] = (time.monotonic(), keep, result)
            _stored[key] = time.time()
            if fresh_angel:
                _cache[(*key, "angel")] = (time.monotonic(), keep, result)
        return result
