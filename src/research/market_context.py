"""India VIX, breadth, sector moves and FII/DII for the Today page. Context only: none of it is a signal."""
from __future__ import annotations

import math
import threading
import time
from datetime import datetime

import requests
from loguru import logger

from src.analysis.fii_dii_tracker import HEADERS, IST, FIIDIITracker

HOME = "https://www.nseindia.com"
URL = f"{HOME}/api/allIndices"
CACHE_SECONDS = 60
TRADING_DAYS = 252

_lock = threading.Lock()
_cache = {"at": 0.0, "data": None}


def _num(value) -> float | None:
    try:
        n = float(str(value).replace(",", ""))
    except (TypeError, ValueError):
        return None
    return n if math.isfinite(n) else None


def expected_move(close: float, vix: float) -> float:
    """One-day move implied by India VIX (the "rule of 16"), in index points."""
    return close * vix / 100 / math.sqrt(TRADING_DAYS)


def _breadth(row: dict) -> dict | None:
    counts = {k: _num(row.get(k)) for k in ("advances", "declines", "unchanged")}
    if counts["advances"] is None or counts["declines"] is None:
        return None
    return {k: int(v or 0) for k, v in counts.items()}


def parse(payload: dict) -> dict:
    rows = {r.get("index"): r for r in payload.get("data") or [] if isinstance(r, dict)}
    nifty, vix, broad = rows.get("NIFTY 50") or {}, rows.get("INDIA VIX") or {}, rows.get("NIFTY 500") or {}
    if _num(nifty.get("last")) is None:
        raise ValueError("NSE reply has no NIFTY 50 level")
    close, level = _num(nifty.get("previousClose")), _num(vix.get("last"))
    move = expected_move(close, level) if close and level else None
    sectors = [{"name": name, "change_pct": _num(r.get("percentChange"))}
               for name, r in rows.items() if r.get("key") == "SECTORAL INDICES"]
    return {
        "time": str(payload.get("timestamp") or ""),
        "nifty": {"last": _num(nifty.get("last")), "change_pct": _num(nifty.get("percentChange")),
                  "previous_close": close},
        "vix": {"last": level, "change_pct": _num(vix.get("percentChange"))},
        "move": None if move is None else
                {"points": round(move), "low": round(close - move), "high": round(close + move)},
        "breadth": {name: b for name, row in (("NIFTY 50", nifty), ("NIFTY 500", broad)) if (b := _breadth(row))},
        "sectors": sorted((s for s in sectors if s["change_pct"] is not None),
                          key=lambda s: s["change_pct"], reverse=True),
    }


def fetch(session=None) -> dict:
    session = session or requests.Session()
    session.headers.update({**HEADERS, "Referer": f"{HOME}/market-data/live-market-indices"})
    session.get(HOME, timeout=10)
    reply = session.get(URL, timeout=15)
    if reply.status_code != 200:
        raise ValueError(f"NSE returned {reply.status_code}")
    return parse(reply.json())


def latest_flows() -> dict | None:
    """The newest saved FII/DII day. No download here: the FII/DII page does that."""
    rows = FIIDIITracker().rows()
    if not rows:
        return None
    row = max(rows, key=lambda r: str(r.date)).to_dict()
    return {k: row.get(k) for k in ("date", "fii_net", "dii_net")}


def context() -> dict:
    """NSE figures (cached for a minute) and the last FII/DII day. A failed fetch shows no old figures."""
    with _lock:
        if time.time() - _cache["at"] > CACHE_SECONDS:
            try:
                data = {**fetch(), "read_at": datetime.now(IST).strftime("%H:%M"), "error": ""}
            except Exception as e:
                logger.warning(f"Market context: {type(e).__name__}: {e}")
                data = {"error": "NSE market figures could not be read."}
            _cache.update(at=time.time(), data=data)
        out = dict(_cache["data"])
    try:
        out["flows"] = latest_flows()
    except Exception as e:
        logger.warning(f"Market context FII/DII: {type(e).__name__}: {e}")
        out["flows"] = None
    return out
