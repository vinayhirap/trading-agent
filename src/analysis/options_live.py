"""
Live layer for the Options OI page.

NSE's option chain is a periodic snapshot. Premium, OI and volume for strikes near ATM are
overlaid with Angel One SnapQuote ticks from the app's existing WebSocket. IV stays NSE's.
"""
from __future__ import annotations

import asyncio
import threading
import time
from dataclasses import replace
from datetime import datetime
from statistics import median

from loguru import logger

from src.analysis.options_oi import OptionsChain, OptionsOIAnalyzer, page_payload
from src.fotrading.fo_models import LOT_SIZES

STRIKES_EACH_SIDE = 30     # strikes that tick; farther ones stay on the NSE snapshot
MAX_TOKENS = 800           # Angel allows 1000 per session and the price feed uses some
FRESH_SECONDS = 10
SPOT_SYMBOL = {"NIFTY": "NIFTY50", "BANKNIFTY": "BANKNIFTY"}

_master: dict = {"day": None, "map": {}, "loading": False}


def index_contracts(rows: list[dict]) -> dict:
    """Angel scrip master rows -> {(name, expiry date): {(strike, 'call'|'put'): token}}."""
    out: dict = {}
    for r in rows:
        if r.get("exch_seg") != "NFO" or r.get("instrumenttype") != "OPTIDX":
            continue
        try:
            expiry = datetime.strptime(r["expiry"], "%d%b%Y").date()
            strike = float(r["strike"]) / 100
            side = {"CE": "call", "PE": "put"}[r["symbol"][-2:]]
        except (KeyError, ValueError):
            continue
        out.setdefault((r["name"], expiry), {})[(strike, side)] = str(r["token"])
    return out


def _load_master():
    from src.streaming.mcx_token_manager import _download_scrip_master
    try:
        found = index_contracts(_download_scrip_master())
        if found:
            _master.update(day=datetime.now().date(), map=found)
    except Exception as e:
        logger.warning(f"Options live: contract list failed: {e}")
    finally:
        _master["loading"] = False


def contracts(symbol: str, expiry: str) -> dict:
    """{token: (strike, side)} for the strikes to stream; empty until the contract list has loaded."""
    if _master["day"] != datetime.now().date() and not _master["loading"]:
        _master["loading"] = True
        threading.Thread(target=_load_master, daemon=True).start()
    found = _master["map"].get((symbol, datetime.strptime(expiry, "%d-%b-%Y").date()), {})
    return {token: key for key, token in found.items()}


def near_atm(tokens: dict, atm: float) -> dict:
    keep = set(sorted({k for k, _ in tokens.values()}, key=lambda k: abs(k - atm))[:2 * STRIKES_EACH_SIDE + 1])
    return {t: v for t, v in tokens.items() if v[0] in keep}


def _scale(pairs: list[tuple[float, float]], lot: int) -> int | None:
    """Angel may report contracts or units. Measure it against NSE's contracts; never assume."""
    ratios = [a / n for a, n in pairs if a > 0 and n > 0]
    if not ratios:
        return None
    m = median(ratios)
    return next((u for u in (1, lot) if u and 0.6 * u <= m <= 1.6 * u), None)


def overlay(chain: OptionsChain, tokens: dict, ticks: dict, spot: float | None,
            now: datetime) -> tuple[OptionsChain, dict]:
    """A copy of the chain with live values laid over the NSE snapshot, and what was laid over."""
    rows = {s.strike: replace(s) for s in chain._full}
    # A tick older than the NSE snapshot must never replace it (a stalled feed, a reconnect)
    try:
        age = (now - datetime.strptime(chain.nse_time, "%d-%b-%Y %H:%M:%S")).total_seconds()
        since = time.time() - age
    except ValueError:
        since = time.time() - FRESH_SECONDS
    got = [(rows[k], side, ticks[t]) for t, (k, side) in tokens.items()
           if k in rows and t in ticks and ticks[t]["at"] >= since]
    lot = LOT_SIZES.get(chain.symbol, 0)
    oi_unit = _scale([(q["oi"], getattr(s, f"{side}_oi")) for s, side, q in got], lot)
    vol_unit = _scale([(q["volume"], getattr(s, f"{side}_volume")) for s, side, q in got], lot)
    newest = max((q["at"] for _, _, q in got), default=0.0)
    for s, side, q in got:
        if q["ltp"] > 0:
            setattr(s, f"{side}_ltp", q["ltp"])
            if q["close"] > 0:
                setattr(s, f"{side}_chg", round(q["ltp"] - q["close"], 2))
        if oi_unit and q["oi"] > 0:
            previous = getattr(s, f"{side}_oi") - getattr(s, f"{side}_oi_chg")
            oi = round(q["oi"] / oi_unit)
            setattr(s, f"{side}_oi", oi)
            setattr(s, f"{side}_oi_chg", oi - previous)
        if vol_unit and q["volume"] > 0:
            setattr(s, f"{side}_volume", round(q["volume"] / vol_unit))

    fresh = bool(got) and time.time() - newest <= FRESH_SECONDS
    full = [rows[k] for k in sorted(rows)]
    price = spot if fresh and spot else chain.spot_price
    atm = min(rows, key=lambda k: abs(k - price))
    i = full.index(rows[atm])
    window = full[max(0, i - 10):i + 11]
    for s in full:
        s.is_atm = s.strike == atm
    live = replace(chain, spot_price=price, atm_strike=atm, strikes=window, all_strikes=full,
                   nse_time=now.strftime("%d-%b-%Y %H:%M:%S") if fresh else chain.nse_time)
    return live, {"on": fresh, "contracts": len(got), "oi": bool(oi_unit),
                  "nse_time": chain.nse_time}


async def stream(websocket, symbol: str, expiry_index: int, capital: float) -> None:
    """Push the page data whenever a tick changes it; refresh the NSE snapshot every minute."""
    from src.streaming.angel_one_ticker import angel_one_ticker as ticker
    from src.streaming.price_store import price_store
    from src.utils.market_hours import MarketHours

    await websocket.accept()
    symbol = "BANKNIFTY" if symbol == "BANKNIFTY" else "NIFTY"
    capital = min(max(capital, 1000), 1e8)
    loop, hours = asyncio.get_event_loop(), MarketHours()
    chain, fetched, sent_at, version = None, 0.0, 0.0, None
    try:
        while True:
            if time.time() - fetched >= 60:
                chain = await loop.run_in_executor(
                    None, lambda: OptionsOIAnalyzer().get_chain(symbol, expiry_index=expiry_index))
                fetched, version = time.time(), None
            if chain is None:
                await websocket.send_json({"ok": False})
                await asyncio.sleep(15)
                fetched = 0.0
                continue
            tokens = near_atm(contracts(symbol, chain.expiry), chain.atm_strike)
            ticker.watch_options(list(tokens)[:MAX_TOKENS])
            if ticker.option_version != version or time.time() - sent_at >= 2:
                version, sent_at = ticker.option_version, time.time()
                now = hours.now_ist().replace(tzinfo=None)
                is_open = hours.is_nse_tradeable()      # closed: show NSE's closing figures only
                live, info = overlay(chain, tokens, ticker.option_ticks if is_open else {},
                                     price_store.get(SPOT_SYMBOL[symbol], fallback=False), now)
                data = page_payload(live, capital, now, is_open)
                data.update(nse_time=chain.nse_time, live={**info, "open": is_open})
                await websocket.send_json({"ok": True, "chain": data})
            await asyncio.sleep(0.2)
    except Exception as e:      # the page closed or changed index
        logger.debug(f"Options live stream ended: {e}")
