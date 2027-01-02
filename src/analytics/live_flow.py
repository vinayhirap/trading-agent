"""Estimated money flow by company and sector from Angel One quotes.

Every trade has a buyer and a seller, so this is not who bought. Between two polls, the value
traded counts as inward if the price rose and outward if it fell (the tick rule).
"""
import io
import threading
import time
from datetime import datetime, time as clock
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import requests

INDUSTRY_URL = "https://nsearchives.nseindia.com/content/indices/ind_nifty500list.csv"
INDUSTRY_FILE = Path("data/cache/nse_industry.csv")
GAP = 90          # seconds without a poll after which the missed volume is not given a direction
_lock = threading.Lock()
_memory = {"day": None, "state": {}, "out": None, "at": 0.0, "api": None, "tokens": None, "since": None}


def add_quotes(state: dict, quotes: list[dict], now: float) -> None:
    for q in quotes:
        symbol = str(q.get("tradingSymbol", "")).removesuffix("-EQ")
        price, volume = float(q.get("ltp") or 0), float(q.get("tradeVolume") or 0)
        if not symbol or price <= 0:
            continue
        old = state.get(symbol)
        flow, side = (old["flow"], old["side"]) if old else (0.0, 0)
        if old and now - old["at"] <= GAP and volume > old["volume"]:
            side = 1 if price > old["price"] else -1 if price < old["price"] else side
            flow += side * (volume - old["volume"]) * price
        state[symbol] = {"price": price, "volume": volume, "flow": flow, "side": side, "at": now,
                         "change": float(q.get("percentChange") or 0),
                         "traded": volume * float(q.get("avgPrice") or price)}


def summary(state: dict, sectors: dict) -> dict:
    rows = [{"symbol": s, "sector": sectors.get(s, "Unclassified"), "price": v["price"], "change": v["change"],
             "traded": round(v["traded"] / 1e7, 2), "flow": round(v["flow"] / 1e7, 2)} for s, v in state.items()]
    groups = {}
    for r in rows:
        g = groups.setdefault(r["sector"], {"sector": r["sector"], "flow": 0.0, "traded": 0.0, "up": 0, "down": 0})
        g["flow"] = round(g["flow"] + r["flow"], 2)
        g["traded"] = round(g["traded"] + r["traded"], 2)
        g["up"] += r["change"] > 0
        g["down"] += r["change"] < 0
    return {"companies": sorted(rows, key=lambda r: -r["traded"]),
            "sectors": sorted(groups.values(), key=lambda g: -g["flow"])}


def industries() -> dict:
    """NSE's own industry names. Missing file and no download: everything is Unclassified."""
    try:
        if not INDUSTRY_FILE.exists():
            reply = requests.get(INDUSTRY_URL, headers={"User-Agent": "Mozilla/5.0"}, timeout=15)
            reply.raise_for_status()
            INDUSTRY_FILE.parent.mkdir(parents=True, exist_ok=True)
            pd.read_csv(io.StringIO(reply.text))[["Symbol", "Industry"]].to_csv(INDUSTRY_FILE, index=False)
        table = pd.read_csv(INDUSTRY_FILE)
        return dict(zip(table["Symbol"], table["Industry"]))
    except Exception:
        return {}


def is_open(now: datetime) -> bool:
    return now.weekday() < 5 and clock(9, 15) <= now.time() <= clock(15, 30)


def snapshot(symbols: list[str]) -> dict:
    from src.integrations.angel_account import connect
    from src.streaming.mcx_token_manager import _download_scrip_master

    with _lock:
        now = datetime.now(ZoneInfo("Asia/Kolkata"))
        if _memory["day"] != now.date():
            _memory.update(day=now.date(), state={}, out=None, tokens=None, since=None)
        live = is_open(now)
        if _memory["out"] and time.time() - _memory["at"] < (10 if live else 300):
            return _memory["out"]
        if _memory["tokens"] is None:
            _memory["tokens"] = {i["symbol"].removesuffix("-EQ"): i["token"] for i in _download_scrip_master()
                                 if i.get("exch_seg") == "NSE" and i.get("symbol", "").endswith("-EQ")}
        _memory["api"] = _memory["api"] or connect()
        tokens = [_memory["tokens"][s] for s in symbols if s in _memory["tokens"]]
        quotes = []
        for start in range(0, len(tokens), 50):
            if start:
                time.sleep(1.05)                 # one market-data request a second
            reply = _memory["api"].getMarketData("FULL", {"NSE": tokens[start:start + 50]})
            if not reply or not reply.get("status"):
                _memory["api"] = None            # log in again next time
                raise RuntimeError("Angel One refused the quote request.")
            quotes += reply["data"]["fetched"]
        add_quotes(_memory["state"], quotes, time.time())
        if live:
            _memory["since"] = _memory["since"] or now.strftime("%H:%M")
        _memory["out"] = {**summary(_memory["state"], industries()), "open": live, "since": _memory["since"],
                          "at": now.strftime("%d %b %H:%M:%S"), "asked": len(symbols), "got": len(quotes)}
        _memory["at"] = time.time()
        return _memory["out"]
