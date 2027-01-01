"""
NSE option chain: put-call ratio, max pain and open interest by strike.
Context only. None of these has a tested direction.

NSE retired /api/option-chain-indices. The expiry list now comes from
option-chain-contract-info and the chain from option-chain-v3.
"""
from __future__ import annotations
import json
import time
from dataclasses import asdict, dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Optional
import requests
from loguru import logger

from src.fotrading.fo_models import LOT_SIZES

ROOT      = Path(__file__).resolve().parents[2]
CACHE_DIR = ROOT / "data" / "cache" / "options_oi"
CACHE_TTL_MIN = 1   # options data is time-sensitive
BASE = "https://www.nseindia.com"


# ── Data models ───────────────────────────────────────────────────────────────

@dataclass
class StrikeData:
    strike:         float
    call_oi:        int
    call_oi_chg:    int      # change in OI from previous
    call_volume:    int
    call_iv:        float    # implied volatility %
    call_ltp:       float    # last traded price
    put_oi:         int
    put_oi_chg:     int
    put_volume:     int
    put_iv:         float
    put_ltp:        float
    is_atm:         bool = False
    call_chg:       float = 0.0    # premium change today
    put_chg:        float = 0.0


@dataclass
class OptionsChain:
    symbol:         str
    expiry:         str
    spot_price:     float
    atm_strike:     float
    strikes:        list[StrikeData] = field(default_factory=list)
    fetched_at:     str = ""
    nse_time:       str = ""       # NSE's own timestamp for the data
    expiries:       list[str] = field(default_factory=list)
    all_strikes:    list[StrikeData] = field(default_factory=list)   # whole chain; `strikes` is the window

    @property
    def _full(self) -> list[StrikeData]:
        return self.all_strikes or self.strikes

    @property
    def total_call_oi(self) -> int:
        return sum(s.call_oi for s in self._full)

    @property
    def total_put_oi(self) -> int:
        return sum(s.put_oi for s in self._full)

    @property
    def pcr(self) -> float:
        """Put OI / call OI. It does not say who opened the positions, so it has no direction."""
        if self.total_call_oi == 0:
            return 1.0
        return round(self.total_put_oi / self.total_call_oi, 3)

    @property
    def max_pain(self) -> float:
        """Expiry price at which option holders are paid the least. Writers lose least there."""
        rows = self._full
        if not rows:
            return self.spot_price
        pain = {t.strike: sum(s.call_oi * max(0, t.strike - s.strike) + s.put_oi * max(0, s.strike - t.strike)
                              for s in rows)
                for t in rows}
        return min(pain, key=pain.get)

    @property
    def max_pain_simple(self) -> float:
        return self.max_pain


# ── Options Analyzer ──────────────────────────────────────────────────────────

class OptionsOIAnalyzer:
    """
    Fetches and analyzes NSE options chain data.
    """

    NSE_HEADERS = {
        "User-Agent":      "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                           "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        "Accept":          "application/json, text/plain, */*",
        "Accept-Language": "en-US,en;q=0.9",
        "Accept-Encoding": "gzip, deflate",
        "Referer":         "https://www.nseindia.com/option-chain",
        "Connection":      "keep-alive",
    }

    SYMBOL_MAP = {
        "NIFTY":     "NIFTY",
        "NIFTY50":   "NIFTY",
        "BANKNIFTY": "BANKNIFTY",
        "FINNIFTY":  "FINNIFTY",
        "MIDCPNIFTY":"MIDCPNIFTY",
    }

    def __init__(self):
        self._session = requests.Session()
        self._session.headers.update(self.NSE_HEADERS)
        self._cookie_refreshed = False

    def get_chain(
        self,
        symbol:       str,
        n_strikes:    int = 10,
        expiry_index: int = 0,
        force_refresh:bool = False,
    ) -> Optional[OptionsChain]:
        """
        n_strikes: number of strikes each side of ATM. expiry_index: 0 = nearest, 1 = next.
        Returns None when NSE cannot be read: an old chain is never passed off as current.
        """
        nse_sym = self.SYMBOL_MAP.get(symbol.upper(), symbol.upper())
        cache = CACHE_DIR / f"v3_{nse_sym}_{expiry_index}.json"

        if not force_refresh and cache.exists() and time.time() - cache.stat().st_mtime < CACHE_TTL_MIN * 60:
            try:
                return self._parse_chain(json.loads(cache.read_text()), nse_sym, n_strikes)
            except Exception:
                pass

        raw = self._fetch_nse(nse_sym, expiry_index)
        if not raw:
            return None
        try:
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            tmp = cache.with_suffix(".tmp")     # never leave a half-written cache
            tmp.write_text(json.dumps(raw))
            tmp.replace(cache)
        except OSError:
            pass
        return self._parse_chain(raw, nse_sym, n_strikes)

    # ── NSE fetch ─────────────────────────────────────────────────────────────

    def _get_json(self, url: str) -> Optional[dict]:
        """One API call, renewing NSE's cookies once if it is refused."""
        for _ in range(2):
            if not self._cookie_refreshed:
                self._session.get(BASE, timeout=10)
                self._session.get(f"{BASE}/option-chain", timeout=10)
                self._cookie_refreshed = True
            resp = self._session.get(url, timeout=15)
            if resp.status_code == 200:
                return resp.json()
            if resp.status_code not in (401, 403):
                break
            self._cookie_refreshed = False
        logger.warning(f"NSE option chain returned {resp.status_code}")
        return None

    def _fetch_nse(self, nse_sym: str, expiry_index: int = 0) -> Optional[dict]:
        try:
            info = self._get_json(f"{BASE}/api/option-chain-contract-info?symbol={nse_sym}") or {}
            today = date.today()
            expiries = sorted(
                (e for e in info.get("expiryDates", []) if datetime.strptime(e, "%d-%b-%Y").date() >= today),
                key=lambda e: datetime.strptime(e, "%d-%b-%Y"))
            if expiry_index >= len(expiries):
                return None
            expiry = expiries[expiry_index]
            body = self._get_json(f"{BASE}/api/option-chain-v3?type=Indices&symbol={nse_sym}&expiry={expiry}") or {}
            records = body.get("records") or {}
            if not records.get("data"):
                return None
            return {"records": records, "expiry": expiry, "expiries": expiries[:6], "fetched_at": datetime.now().isoformat(timespec="seconds")}
        except Exception as e:
            logger.warning(f"Option chain fetch failed for {nse_sym}: {e}")
            return None

    # ── Parsing ───────────────────────────────────────────────────────────────

    def _parse_chain(self, raw: dict, symbol: str, n_strikes: int) -> Optional[OptionsChain]:
        try:
            records = raw["records"]
            expiry = raw["expiry"]

            def _strike(item):
                leg = item.get("CE") or item.get("PE") or {}
                return float(item.get("strikePrice") or leg.get("strikePrice") or 0)

            # v3 names a row's expiry "expiryDates"; rows of another expiry are never mixed in
            expiry_data = [i for i in records["data"]
                           if (i.get("expiryDates") or i.get("expiryDate") or expiry) == expiry and _strike(i)]
            if not expiry_data:
                return None

            spot = float(records.get("underlyingValue") or 0)
            if spot <= 0:
                spot = next((float(leg["underlyingValue"]) for i in expiry_data
                             for leg in (i.get("CE"), i.get("PE")) if leg and leg.get("underlyingValue")), 0.0)
            if spot <= 0:
                return None

            strikes_in_data = sorted({_strike(i) for i in expiry_data})
            atm = min(strikes_in_data, key=lambda s: abs(s - spot))
            atm_idx = strikes_in_data.index(atm)
            selected_strikes = set(strikes_in_data[max(0, atm_idx - n_strikes):atm_idx + n_strikes + 1])

            # Build strike data
            strike_map = {}
            for item in expiry_data:
                sp = _strike(item)
                def _i(d, k):
                    v = d.get(k, 0)
                    try: return int(float(v))
                    except (TypeError, ValueError): return 0

                def _f(d, k):
                    v = d.get(k, 0)
                    try: return float(v)
                    except (TypeError, ValueError): return 0.0

                ce = item.get("CE", {})
                pe = item.get("PE", {})

                strike_map[sp] = StrikeData(
                    strike       = sp,
                    call_oi      = _i(ce, "openInterest"),
                    call_oi_chg  = _i(ce, "changeinOpenInterest"),
                    call_volume  = _i(ce, "totalTradedVolume"),
                    call_iv      = _f(ce, "impliedVolatility"),
                    call_ltp     = _f(ce, "lastPrice"),
                    put_oi       = _i(pe, "openInterest"),
                    put_oi_chg   = _i(pe, "changeinOpenInterest"),
                    put_volume   = _i(pe, "totalTradedVolume"),
                    put_iv       = _f(pe, "impliedVolatility"),
                    put_ltp      = _f(pe, "lastPrice"),
                    is_atm       = (sp == atm),
                    call_chg     = _f(ce, "change"),
                    put_chg      = _f(pe, "change"),
                )

            chain = OptionsChain(
                symbol      = symbol,
                expiry      = expiry,
                spot_price  = spot,
                atm_strike  = atm,
                strikes     = [strike_map[k] for k in sorted(selected_strikes)],
                all_strikes = [strike_map[k] for k in sorted(strike_map)],
                nse_time    = str(records.get("timestamp") or ""),
                expiries    = raw.get("expiries") or [expiry],
                fetched_at  = raw.get("fetched_at", ""),
            )
            return chain

        except Exception as e:
            logger.error(f"Chain parse failed: {e}")
            return None


# ── Page data and paper-trade action ──────────────────────────────────────────

RISK_PCT = 0.02          # CLAUDE.md: at most 2% of capital per trade
MIN_STOP_FRACTION = 0.2  # rule of thumb, not tested: a tighter stop on a premium is mostly noise
STALE_MINUTES = 6


def days_to_expiry(expiry: str, now: datetime) -> int:
    """Calendar days; 0 on expiry day."""
    return (datetime.strptime(expiry, "%d-%b-%Y").date() - now.date()).days


def build_action(chain: OptionsChain, capital: float, now: datetime, market_open: bool) -> dict:
    """
    What to do with this chain. Paper only. The direction is rule R31 from docs/notes/oi.md
    (call OI vs put OI, five strikes each side of ATM, ATM excluded), which has NOT been scored.
    """
    rows = chain._full
    i = next(k for k, s in enumerate(rows) if s.strike == chain.atm_strike)
    near = rows[max(0, i - 5):i] + rows[i + 1:i + 6]
    calls, puts = sum(s.call_oi for s in near), sum(s.put_oi for s in near)
    side = "PE" if calls > puts else "CE"
    atm = rows[i]
    premium = atm.put_ltp if side == "PE" else atm.call_ltp
    lot = LOT_SIZES.get(chain.symbol, 0)
    budget = capital * RISK_PCT
    stop_points = budget / lot if lot else 0.0

    blockers = []
    if not market_open:
        blockers.append("The market is closed.")
    if chain.symbol != "NIFTY":
        blockers.append("The rule is defined for NIFTY only.")
    try:
        age = (now - datetime.strptime(chain.nse_time, "%d-%b-%Y %H:%M:%S")).total_seconds() / 60
    except ValueError:
        age = None
    if market_open and (age is None or age > STALE_MINUTES):
        blockers.append("NSE data is old or has no timestamp.")
    if market_open and not (9, 30) <= (now.hour, now.minute) < (9, 45):
        blockers.append("Outside the 09:30 to 09:45 entry window: the rule is read once, at 09:30.")
    if days_to_expiry(chain.expiry, now) == 0:
        blockers.append("Expiry day: the rule skips it.")
    if premium <= 0 or not lot:
        blockers.append("No premium or lot size for the ATM option.")
    else:
        if premium * lot > capital:
            blockers.append(f"One lot costs ₹{premium * lot:,.0f}, more than the capital.")
        if stop_points < premium * MIN_STOP_FRACTION:
            blockers.append(f"A 2% risk (₹{budget:,.0f}) allows only a {stop_points:.1f} point stop "
                            f"on a ₹{premium:,.2f} premium.")
    return {
        "verdict": "NO TRADE" if blockers else "PAPER TRADE ONLY",
        "blockers": blockers,
        "side": side, "strike": chain.atm_strike, "premium": premium, "lot": lot,
        "cost": round(premium * lot, 2), "risk_budget": round(budget, 2),
        "stop": round(premium - stop_points, 2) if not blockers else None,
        "near_call_oi": calls, "near_put_oi": puts,
    }


def page_payload(chain: OptionsChain, capital: float, now: datetime, market_open: bool) -> dict:
    rows = chain._full
    atm = next(s for s in rows if s.strike == chain.atm_strike)
    ivs = [v for v in (atm.call_iv, atm.put_iv) if v > 0]
    straddle = atm.call_ltp + atm.put_ltp if atm.call_ltp > 0 and atm.put_ltp > 0 else None
    call_added = sum(s.call_oi_chg for s in rows)
    put_added = sum(s.put_oi_chg for s in rows)

    def top(attr):
        best = sorted((s for s in rows if getattr(s, attr) > 0), key=lambda s: -getattr(s, attr))[:3]
        return [{"strike": s.strike, "oi": getattr(s, attr)} for s in best]

    return {
        "symbol": chain.symbol, "expiry": chain.expiry, "expiries": chain.expiries,
        "spot": chain.spot_price, "atm_strike": chain.atm_strike,
        "pcr": chain.pcr if chain.total_call_oi else None, "max_pain": chain.max_pain,
        "dte": days_to_expiry(chain.expiry, now),
        "total_call_oi": chain.total_call_oi, "total_put_oi": chain.total_put_oi,
        "call_oi_added": call_added, "put_oi_added": put_added,
        "atm_iv": round(sum(ivs) / len(ivs), 2) if ivs else None,
        "straddle": round(straddle, 2) if straddle else None,
        "call_walls": top("call_oi"), "put_walls": top("put_oi"),
        "nse_time": chain.nse_time, "fetched_at": chain.fetched_at,
        "action": build_action(chain, capital, now, market_open),
        "strikes": [asdict(s) for s in chain.strikes],
    }
