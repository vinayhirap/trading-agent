"""
Daily candles from Angel One, strictly: exact tokens and no fallback to another source.

Used to compare Angel One with Yahoo before the app relies on it.
"""
import json
import time
import urllib.request
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd

from src.streaming.mcx_token_manager import SCRIP_MASTER_URL

IST = ZoneInfo("Asia/Kolkata")
INDEX_TOKENS = {"NIFTY50": ("NSE", "99926000"), "BANKNIFTY": ("NSE", "99926009")}
CHUNK_DAYS = 1900          # the API limits daily candles to about 2000 days per request


def download_master() -> list[dict]:
    request = urllib.request.Request(SCRIP_MASTER_URL, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=120) as response:
        return json.load(response)


def find_token(master: list[dict], symbol: str) -> tuple[str, str] | None:
    if symbol in INDEX_TOKENS:
        return INDEX_TOKENS[symbol]
    wanted = f"{symbol.upper()}-EQ"
    for row in master:
        if row.get("exch_seg") == "NSE" and row.get("symbol") == wanted:
            return "NSE", str(row["token"])
    return None


def wrong_tokens(master: list[dict], fixed: dict) -> dict[str, tuple[str, str]]:
    """Hard-coded NSE share tokens that disagree with today's master: {symbol: (ours, theirs)}."""
    out = {}
    for symbol, (exchange, token) in fixed.items():
        found = find_token(master, symbol)
        if exchange == "NSE" and symbol not in INDEX_TOKENS and found and found[1] != token:
            out[symbol] = (token, found[1])
    return out


def _request(api, params: dict) -> list:
    message = ""
    for attempt in range(4):
        time.sleep(0.5 + 2 * attempt)          # stay under the rate limit
        try:
            reply = api.getCandleData(params)
            if reply and reply.get("status"):
                return reply.get("data") or []
            message = str((reply or {}).get("message"))
        except Exception as e:                 # the text may quote headers, keep the type only
            message = type(e).__name__
    raise RuntimeError(f"Angel One gave no candles: {message}")


def fetch_daily(api, exchange: str, token: str, days: int, today: date | None = None) -> pd.DataFrame:
    """Closed days only, indexed by date."""
    today = today or datetime.now(IST).date()
    first, end, rows = today - timedelta(days=days), today, []
    while end >= first:
        start = max(first, end - timedelta(days=CHUNK_DAYS))
        rows += _request(api, dict(exchange=exchange, symboltoken=token, interval="ONE_DAY",
                                   fromdate=f"{start} 09:00", todate=f"{end} 16:00"))
        end = start - timedelta(days=1)
    df = pd.DataFrame(rows, columns=["date", "open", "high", "low", "close", "volume"])
    df["date"] = pd.to_datetime(df["date"].astype(str).str[:10])
    df = df.set_index("date").astype(float).sort_index()
    return df[~df.index.duplicated(keep="last") & (df.index < pd.Timestamp(today))]


def compare(angel: pd.DataFrame, yahoo: pd.DataFrame, dividends: pd.Series | None = None) -> dict:
    """
    Compare daily returns, not price levels. Yahoo adds dividends back and Angel One does not, so an
    ex-date differs by about dividend / last close. Such a day is excused only when the gap is that size.
    """
    days = angel.index.intersection(yahoo.index)
    if len(days) < 2:
        return {"verdict": "NO DATA", "common_days": len(days)}
    a, y = angel.loc[days, "close"].pct_change(), yahoo.loc[days, "close"].pct_change()
    gap = (a - y).abs().iloc[1:]
    explained = pd.Series(False, index=gap.index)
    if dividends is not None and len(dividends):
        paid = dividends.groupby(level=0).sum().reindex(gap.index).fillna(0.0)
        expected = paid / angel.loc[days, "close"].shift().iloc[1:]
        explained = (paid > 0) & (((y - a).iloc[1:] - expected).abs() <= 0.01)
    differing, split_like = gap[(gap > 0.01) & ~explained], gap[gap > 0.20]
    missing = len(yahoo.index[(yahoo.index >= days.min()) & (yahoo.index <= days.max())].difference(angel.index))
    good = split_like.empty and len(differing) <= 0.01 * len(days) and missing <= 0.01 * len(days)
    return {"verdict": "MATCH" if good else "CHECK", "common_days": len(days),
            "from": str(days.min().date()), "to": str(days.max().date()),
            "days_differing": int(len(differing)), "dividend_days": int(((gap > 0.01) & explained).sum()), "missing_in_angel": int(missing),
            "split_like": [str(d.date()) for d in split_like.index]}
