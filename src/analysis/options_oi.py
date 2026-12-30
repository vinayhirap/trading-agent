"""
NSE option chain: put-call ratio, max pain and open interest by strike.
Context only. None of these has a tested direction.

NSE retired /api/option-chain-indices. The expiry list now comes from
option-chain-contract-info and the chain from option-chain-v3.
"""
from __future__ import annotations
import json
import time
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Optional
import requests
from loguru import logger

ROOT      = Path(__file__).resolve().parents[2]
CACHE_DIR = ROOT / "data" / "cache" / "options_oi"
CACHE_TTL_MIN = 5   # options data is time-sensitive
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


@dataclass
class OptionsChain:
    symbol:         str
    expiry:         str
    spot_price:     float
    atm_strike:     float
    strikes:        list[StrikeData] = field(default_factory=list)
    fetched_at:     str = ""

    @property
    def total_call_oi(self) -> int:
        return sum(s.call_oi for s in self.strikes)

    @property
    def total_put_oi(self) -> int:
        return sum(s.put_oi for s in self.strikes)

    @property
    def pcr(self) -> float:
        """Put OI / call OI. It does not say who opened the positions, so it has no direction."""
        if self.total_call_oi == 0:
            return 1.0
        return round(self.total_put_oi / self.total_call_oi, 3)

    @property
    def max_pain(self) -> float:
        """Expiry price at which option holders are paid the least. Writers lose least there."""
        if not self.strikes:
            return self.spot_price
        pain = {t.strike: sum(s.call_oi * max(0, t.strike - s.strike) + s.put_oi * max(0, s.strike - t.strike)
                              for s in self.strikes)
                for t in self.strikes}
        return min(pain, key=pain.get)

    @property
    def max_pain_simple(self) -> float:
        return self.max_pain

    @property
    def resistance_strikes(self) -> list[float]:
        """Strikes with highest call OI (resistance walls)."""
        sorted_by_call = sorted(
            [s for s in self.strikes if s.strike > self.spot_price],
            key=lambda s: s.call_oi, reverse=True,
        )
        return [s.strike for s in sorted_by_call[:3]]

    @property
    def support_strikes(self) -> list[float]:
        """Strikes with highest put OI (support floors)."""
        sorted_by_put = sorted(
            [s for s in self.strikes if s.strike < self.spot_price],
            key=lambda s: s.put_oi, reverse=True,
        )
        return [s.strike for s in sorted_by_put[:3]]

    @property
    def oi_buildup_signal(self) -> str:
        """
        Analyze where OI is being added.
        Call OI adding above spot = resistance building.
        Put OI adding above spot = bearish (shorts adding puts as hedge).
        """
        call_oi_above = sum(s.call_oi_chg for s in self.strikes
                            if s.strike > self.spot_price and s.call_oi_chg > 0)
        put_oi_above  = sum(s.put_oi_chg  for s in self.strikes
                            if s.strike > self.spot_price and s.put_oi_chg > 0)
        call_oi_below = sum(s.call_oi_chg for s in self.strikes
                            if s.strike < self.spot_price and s.call_oi_chg > 0)
        put_oi_below  = sum(s.put_oi_chg  for s in self.strikes
                            if s.strike < self.spot_price and s.put_oi_chg > 0)

        if put_oi_below > call_oi_above * 1.5:
            return "BULLISH"     # put writers defending below = bull
        if call_oi_above > put_oi_below * 1.5:
            return "BEARISH"     # call writers capping above = bear
        return "NEUTRAL"

    @property
    def expected_move(self) -> float:
        """Expected move based on ATM straddle price."""
        atm = next((s for s in self.strikes if s.is_atm), None)
        if atm:
            return atm.call_ltp + atm.put_ltp
        return 0.0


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
            cache.write_text(json.dumps(raw))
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
            return {"records": records, "expiry": expiry, "fetched_at": datetime.now().isoformat(timespec="seconds")}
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
                if sp not in selected_strikes:
                    continue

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
                )

            chain = OptionsChain(
                symbol      = symbol,
                expiry      = expiry,
                spot_price  = spot,
                atm_strike  = atm,
                strikes     = sorted(strike_map.values(), key=lambda s: s.strike),
                fetched_at  = raw.get("fetched_at", ""),
            )
            return chain

        except Exception as e:
            logger.error(f"Chain parse failed: {e}")
            return None
