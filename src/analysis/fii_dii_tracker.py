# trading-agent/src/analysis/fii_dii_tracker.py
"""
FII/DII Institutional Money Flow Tracker

Why this matters:
  FII (Foreign Institutional Investors) buying = Nifty goes up 80% of the time
  FII selling > ₹2000 Cr = high probability Nifty falls next session
  DII buying when FII sells = support floor, limits downside
  Both buying together = strongest bull signal available

Data sources (all free):
  1. NSE India website — official daily FII/DII data
  2. Moneycontrol RSS — parsed from market summary
  3. Manual entry fallback — user can input from NSE website

NSE FII/DII URL:
  https://www.nseindia.com/api/fiidiiTradeReact
  (requires browser headers — we simulate them)

Signal interpretation:
  FII net > +2000 Cr  → STRONG BULL (buy indices)
  FII net > +500 Cr   → BULL
  FII net -500 to 500 → NEUTRAL
  FII net < -500 Cr   → BEAR
  FII net < -2000 Cr  → STRONG BEAR (avoid longs)

  DII net > +1000 Cr when FII negative → SUPPORT (limited downside)

Usage:
    from src.analysis.fii_dii_tracker import FIIDIITracker
    tracker = FIIDIITracker()
    data = tracker.get_latest()
    signal = tracker.get_signal()

Wire into app.py:
    elif page == "📡 FII/DII Tracker":
        from src.analysis.fii_dii_tracker import render_fii_dii_page
        render_fii_dii_page()
"""
from __future__ import annotations
import json
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional
import requests
from loguru import logger

ROOT      = Path(__file__).resolve().parents[2]
CACHE_DIR = ROOT / "data" / "cache" / "fii_dii"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
CACHE_FILE    = CACHE_DIR / "fii_dii_latest.json"
HISTORY_FILE  = CACHE_DIR / "fii_dii_history.json"
CACHE_TTL_MIN = 30   # refresh every 30 minutes


# ── Data model ────────────────────────────────────────────────────────────────

@dataclass
class FIIDIIData:
    date:           str
    fii_buy_cr:     float   # ₹ Crores
    fii_sell_cr:    float
    fii_net_cr:     float   # positive = net buying
    dii_buy_cr:     float
    dii_sell_cr:    float
    dii_net_cr:     float
    source:         str     # "nse_api", "manual", "cached"
    fetched_at:     str     = ""

    @property
    def fii_signal(self) -> str:
        if self.fii_net_cr > 2000:   return "STRONG BULL"
        if self.fii_net_cr > 500:    return "BULL"
        if self.fii_net_cr > -500:   return "NEUTRAL"
        if self.fii_net_cr > -2000:  return "BEAR"
        return                               "STRONG BEAR"

    @property
    def dii_signal(self) -> str:
        if self.dii_net_cr > 1000:   return "STRONG SUPPORT"
        if self.dii_net_cr > 200:    return "SUPPORT"
        if self.dii_net_cr > -200:   return "NEUTRAL"
        return                               "SELLING"

    @property
    def combined_signal(self) -> str:
        """Overall market signal from combined FII + DII flow."""
        net = self.fii_net_cr + self.dii_net_cr
        if self.fii_net_cr > 500 and self.dii_net_cr > 200:
            return "STRONG BULL"   # both buying = strongest signal
        if self.fii_net_cr > 2000:
            return "STRONG BULL"
        if self.fii_net_cr > 500:
            return "BULL"
        if self.fii_net_cr < -2000:
            return "STRONG BEAR"
        if self.fii_net_cr < -500 and self.dii_net_cr < 200:
            return "BEAR"          # FII selling, DII not supporting
        if self.fii_net_cr < -500 and self.dii_net_cr > 500:
            return "CAUTIOUS"      # FII selling but DII buying = limited downside
        return "NEUTRAL"

    @property
    def signal_color(self) -> str:
        colors = {
            "STRONG BULL": "#00ff88",
            "BULL":        "#00cc66",
            "CAUTIOUS":    "#ffaa00",
            "NEUTRAL":     "#888888",
            "BEAR":        "#ff6666",
            "STRONG BEAR": "#ff4444",
        }
        return colors.get(self.combined_signal, "#888")

    @property
    def nifty_bias(self) -> str:
        """Plain English prediction for Nifty based on flow."""
        sig = self.combined_signal
        if sig == "STRONG BULL":
            return f"FII buying ₹{self.fii_net_cr:,.0f} Cr — Nifty likely up. Buy dips."
        if sig == "BULL":
            return f"FII net positive ₹{self.fii_net_cr:,.0f} Cr — mild bullish bias."
        if sig == "CAUTIOUS":
            return f"FII selling ₹{abs(self.fii_net_cr):,.0f} Cr but DII buying ₹{self.dii_net_cr:,.0f} Cr — limited downside."
        if sig == "BEAR":
            return f"FII selling ₹{abs(self.fii_net_cr):,.0f} Cr — avoid fresh longs."
        if sig == "STRONG BEAR":
            return f"Heavy FII selling ₹{abs(self.fii_net_cr):,.0f} Cr — high probability Nifty falls. Stay in cash."
        return "Mixed flows — wait for direction."

    def to_dict(self) -> dict:
        return {
            "date": self.date,
            "fii_buy_cr": self.fii_buy_cr, "fii_buy": self.fii_buy_cr,
            "fii_sell_cr": self.fii_sell_cr, "fii_sell": self.fii_sell_cr,
            "fii_net_cr": self.fii_net_cr,  "fii_net": self.fii_net_cr,
            "dii_buy_cr": self.dii_buy_cr,  "dii_buy": self.dii_buy_cr,
            "dii_sell_cr": self.dii_sell_cr, "dii_sell": self.dii_sell_cr,
            "dii_net_cr": self.dii_net_cr,  "dii_net": self.dii_net_cr,
            "source": self.source,
            "fetched_at": self.fetched_at,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "FIIDIIData":
        return cls(
            date=d.get("date",""), fii_buy_cr=float(d.get("fii_buy_cr",0)),
            fii_sell_cr=float(d.get("fii_sell_cr",0)), fii_net_cr=float(d.get("fii_net_cr",0)),
            dii_buy_cr=float(d.get("dii_buy_cr",0)), dii_sell_cr=float(d.get("dii_sell_cr",0)),
            dii_net_cr=float(d.get("dii_net_cr",0)), source=d.get("source",""),
            fetched_at=d.get("fetched_at",""),
        )


# ── FII/DII Tracker ───────────────────────────────────────────────────────────

class FIIDIITracker:
    """
    Fetches FII/DII data from NSE and caches it.
    Falls back to cached data if fetch fails.
    """

    NSE_HEADERS = {
        "User-Agent":      "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        "Accept":          "application/json, text/plain, */*",
        "Accept-Language": "en-US,en;q=0.9",
        "Accept-Encoding": "gzip, deflate, br",
        "Referer":         "https://www.nseindia.com/",
        "Origin":          "https://www.nseindia.com",
        "Connection":      "keep-alive",
    }

    NSE_URLS = [
        "https://www.nseindia.com/api/fiidiiTradeReact",
        "https://www.nseindia.com/api/market-data-pre-open?key=FO",
    ]

    # Alternative: Moneycontrol RSS parse
    MC_FII_URL = "https://www.moneycontrol.com/rss/marketoutlook.xml"

    def __init__(self):
        self._session = requests.Session()
        self._session.headers.update(self.NSE_HEADERS)

    def get_latest(self, force_refresh: bool = False) -> Optional[FIIDIIData]:
        """
        Get latest FII/DII data. Uses cache if fresh enough.
        Returns None if all sources fail.
        """
        # Check cache
        if not force_refresh:
            cached = self._load_cache()
            if cached:
                return cached

        # Try NSE API
        data = self._fetch_nse()
        if data:
            self._save_cache(data)
            self._append_history(data)
            return data

        # Try BSE/alternative source
        data = self._fetch_alternative()
        if data:
            self._save_cache(data)
            self._append_history(data)
            return data

        # Return stale cache if all fetches failed
        stale = self._load_cache(ignore_ttl=True)
        if stale:
            logger.warning("FII/DII: using stale cache data")
            stale.source = "cached_stale"
            return stale

        return None

    def get_signal(self) -> dict:
        """
        Returns a simple signal dict for use in multi_agent_engine.
        """
        data = self.get_latest()
        if not data:
            return {"available": False, "signal": "NEUTRAL", "fii_net_crores": 0, "dii_net_crores": 0}

        return {
            "available":      True,
            "signal":         data.combined_signal,
            "fii_signal":     data.fii_signal,
            "dii_signal":     data.dii_signal,
            "fii_net_crores": data.fii_net_cr,
            "dii_net_crores": data.dii_net_cr,
            "nifty_bias":     data.nifty_bias,
            "date":           data.date,
        }

    def get_history(self, days: int = 30) -> list[FIIDIIData]:
        """Load historical FII/DII data."""
        try:
            if HISTORY_FILE.exists():
                raw = json.loads(HISTORY_FILE.read_text())
                all_data = [FIIDIIData.from_dict(d) for d in raw]
                cutoff   = (datetime.now() - timedelta(days=days)).strftime("%Y-%m-%d")
                return [d for d in all_data if d.date >= cutoff]
        except Exception as e:
            logger.warning(f"FII/DII history load failed: {e}")
        return []

    def add_manual_entry(
        self,
        fii_buy: float, fii_sell: float,
        dii_buy: float, dii_sell: float,
        date_str: Optional[str] = None,
    ) -> FIIDIIData:
        """
        Manually enter FII/DII data from NSE website.
        Use when API fails — NSE publishes data at:
        https://www.nseindia.com/market-data/fii-dii-trade-summary
        """
        if date_str is None:
            date_str = datetime.now().strftime("%Y-%m-%d")

        data = FIIDIIData(
            date        = date_str,
            fii_buy_cr  = fii_buy,
            fii_sell_cr = fii_sell,
            fii_net_cr  = fii_buy - fii_sell,
            dii_buy_cr  = dii_buy,
            dii_sell_cr = dii_sell,
            dii_net_cr  = dii_buy - dii_sell,
            source      = "manual",
            fetched_at  = datetime.now().isoformat(),
        )
        self._save_cache(data)
        self._append_history(data)
        logger.info(f"FII/DII manual entry: FII {data.fii_net_cr:+,.0f} Cr | DII {data.dii_net_cr:+,.0f} Cr")
        return data

    # ── NSE Fetch ─────────────────────────────────────────────────────────────

    def _fetch_nse(self) -> Optional[FIIDIIData]:
        """Fetch from NSE API with cookie refresh."""
        try:
            # Step 1: Get cookies by visiting NSE homepage first
            self._session.get("https://www.nseindia.com", timeout=10)
            time.sleep(1)

            # Step 2: Fetch FII/DII data
            resp = self._session.get(
                "https://www.nseindia.com/api/fiidiiTradeReact",
                timeout=15,
            )

            if resp.status_code != 200:
                logger.warning(f"NSE FII/DII returned {resp.status_code}")
                return None

            raw = resp.json()

            # NSE fiidiiTradeReact returns a list where FII and DII are SEPARATE rows
            # Each row has a "category" field: "FII/FPI", "DII" etc.
            if isinstance(raw, list):
                def _safe_row(row, key):
                    """Parse a numeric value from a row dict, handling commas and dashes."""
                    if row is None:
                        return 0.0
                    v = row.get(key, 0)
                    try:
                        cleaned = str(v).replace(",", "").strip()
                        return float(cleaned) if cleaned and cleaned not in ("-", "") else 0.0
                    except (ValueError, TypeError):
                        return 0.0

                # Find FII row (foreign institutional / FPI)
                fii_row = None
                dii_row = None
                for item in raw:
                    cat = str(item.get("category", "") or item.get("name", "")).lower()
                    if any(k in cat for k in ("fii", "fpi", "foreign")):
                        fii_row = item
                    elif any(k in cat for k in ("dii", "domestic")):
                        dii_row = item

                # Fallback: if no separate rows found, try reading from single equity row
                if fii_row is None and dii_row is None:
                    equity_row = next(
                        (r for r in raw if "equity" in str(r.get("category","")).lower()),
                        raw[0] if raw else None
                    )
                    fii_row = equity_row
                    dii_row = equity_row

                # Read FII values
                fii_buy  = (_safe_row(fii_row,"fiiBuy")  or _safe_row(fii_row,"fii_buy")  or _safe_row(fii_row,"buyValue")  or 0)
                fii_sell = (_safe_row(fii_row,"fiiSell") or _safe_row(fii_row,"fii_sell") or _safe_row(fii_row,"sellValue") or 0)
                fii_net  = (_safe_row(fii_row,"fiiNet")  or _safe_row(fii_row,"fii_net")  or (fii_buy - fii_sell))

                # Read DII values — from DII row if available, else from shared row
                if dii_row is not fii_row:
                    dii_buy  = (_safe_row(dii_row,"diiBuy")  or _safe_row(dii_row,"dii_buy")  or _safe_row(dii_row,"buyValue")  or 0)
                    dii_sell = (_safe_row(dii_row,"diiSell") or _safe_row(dii_row,"dii_sell") or _safe_row(dii_row,"sellValue") or 0)
                    dii_net  = (_safe_row(dii_row,"diiNet")  or _safe_row(dii_row,"dii_net")  or (dii_buy - dii_sell))
                else:
                    dii_buy  = (_safe_row(fii_row,"diiBuy")  or _safe_row(fii_row,"dii_buy")  or 0)
                    dii_sell = (_safe_row(fii_row,"diiSell") or _safe_row(fii_row,"dii_sell") or 0)
                    dii_net  = (_safe_row(fii_row,"diiNet")  or _safe_row(fii_row,"dii_net")  or (dii_buy - dii_sell))

                date_row = fii_row or dii_row or (raw[0] if raw else {})

                date_str = date_row.get("date", datetime.now().strftime("%d-%b-%Y"))
                # Normalize date format
                try:
                    parsed_date = datetime.strptime(date_str, "%d-%b-%Y")
                    date_str = parsed_date.strftime("%Y-%m-%d")
                except ValueError:
                    date_str = datetime.now().strftime("%Y-%m-%d")

                if fii_buy > 0 or fii_sell > 0 or dii_buy > 0 or dii_sell > 0:
                    data = FIIDIIData(
                        date        = date_str,
                        fii_buy_cr  = fii_buy,
                        fii_sell_cr = fii_sell,
                        fii_net_cr  = fii_net,
                        dii_buy_cr  = dii_buy,
                        dii_sell_cr = dii_sell,
                        dii_net_cr  = dii_net,
                        source      = "nse_api",
                        fetched_at  = datetime.now().isoformat(),
                    )
                    logger.info(
                        f"FII/DII fetched: FII {fii_net:+,.0f} Cr | DII {dii_net:+,.0f} Cr | {date_str}"
                    )
                    # P3-B: Send extreme flow alert if threshold crossed
                    if abs(fii_net) > 2000 or abs(dii_net) > 2000:
                        try:
                            from src.alerts.market_alerts import send_fii_dii_extreme_alert
                            send_fii_dii_extreme_alert(fii_net, dii_net, date_str)
                        except Exception as _fa_err:
                            logger.debug("FII extreme alert err: " + str(_fa_err))
                    return data
                else:
                    logger.warning("NSE FII/DII: all values zero — possible parse failure")

        except requests.exceptions.Timeout:
            logger.warning("NSE FII/DII: request timed out")
        except requests.exceptions.ConnectionError:
            logger.warning("NSE FII/DII: connection error")
        except Exception as e:
            logger.warning(f"NSE FII/DII fetch failed: {e}")

        return None

    # ── Alternative source (Groww / BSE) ────────────────────────────────────

    def _fetch_alternative(self) -> Optional["FIIDIIData"]:
        """
        Fetch FII/DII from Groww API — works outside NSE hours, no cookies needed.
        Falls back to BSE India endpoint if Groww fails.
        """
        urls = [
            # Groww market data (public, no auth)
            "https://groww.in/v1/api/stocks_data/v1/fii_dii",
            # BSE India FII/DII
            "https://api.bseindia.com/BseIndiaAPI/api/FIIDIITradeReact/w",
        ]
        for url in urls:
            try:
                resp = requests.get(url, timeout=10, headers={
                    "User-Agent": "Mozilla/5.0",
                    "Accept": "application/json",
                })
                if resp.status_code != 200:
                    continue
                raw = resp.json()

                # Groww format: {fiiNetValue, diiNetValue, fiiBuyValue, ...}
                def _g(d, *keys):
                    for k in keys:
                        v = d.get(k)
                        if v is not None:
                            try: return float(str(v).replace(",","").strip() or 0)
                            except: pass
                    return 0.0

                # Try Groww-style flat dict
                if "fiiNetValue" in raw or "fii_net" in raw:
                    fii_buy  = _g(raw, "fiiBuyValue",  "fii_buy",  "fii_gross_buy")
                    fii_sell = _g(raw, "fiiSellValue", "fii_sell", "fii_gross_sell")
                    fii_net  = _g(raw, "fiiNetValue",  "fii_net")  or (fii_buy - fii_sell)
                    dii_buy  = _g(raw, "diiBuyValue",  "dii_buy",  "dii_gross_buy")
                    dii_sell = _g(raw, "diiSellValue", "dii_sell", "dii_gross_sell")
                    dii_net  = _g(raw, "diiNetValue",  "dii_net")  or (dii_buy - dii_sell)

                    date_str = raw.get("date", datetime.now().strftime("%Y-%m-%d"))
                    try:
                        for fmt in ("%d-%b-%Y", "%Y-%m-%d", "%d/%m/%Y"):
                            try:
                                date_str = datetime.strptime(str(date_str), fmt).strftime("%Y-%m-%d")
                                break
                            except ValueError:
                                continue
                    except Exception:
                        date_str = datetime.now().strftime("%Y-%m-%d")

                    if fii_buy > 0 or fii_sell > 0 or fii_net != 0:
                        data = FIIDIIData(
                            date=date_str, fii_buy_cr=fii_buy, fii_sell_cr=fii_sell,
                            fii_net_cr=fii_net, dii_buy_cr=dii_buy, dii_sell_cr=dii_sell,
                            dii_net_cr=dii_net, source="groww_api",
                            fetched_at=datetime.now().isoformat(),
                        )
                        logger.info(f"FII/DII from alternative ({url.split('/')[2]}): FII {fii_net:+,.0f} Cr")
                        return data

            except Exception as e:
                logger.debug(f"FII/DII alternative {url}: {e}")
                continue

        return None

    # ── Cache ─────────────────────────────────────────────────────────────────

    def _load_cache(self, ignore_ttl: bool = False) -> Optional[FIIDIIData]:
        try:
            if not CACHE_FILE.exists():
                return None
            age_min = (time.time() - CACHE_FILE.stat().st_mtime) / 60
            if not ignore_ttl and age_min > CACHE_TTL_MIN:
                return None
            d = json.loads(CACHE_FILE.read_text())
            return FIIDIIData.from_dict(d)
        except Exception:
            return None

    def _save_cache(self, data: FIIDIIData):
        try:
            CACHE_FILE.write_text(json.dumps(data.to_dict(), indent=2))
        except Exception as e:
            logger.debug(f"FII/DII cache save failed: {e}")

    def _append_history(self, data: FIIDIIData):
        """Append to rolling history (keep 90 days)."""
        try:
            history = []
            if HISTORY_FILE.exists():
                history = json.loads(HISTORY_FILE.read_text())

            # Remove duplicate for same date
            history = [h for h in history if h.get("date") != data.date]
            history.append(data.to_dict())

            # Keep last 90 days
            cutoff = (datetime.now() - timedelta(days=90)).strftime("%Y-%m-%d")
            history = [h for h in history if h.get("date","") >= cutoff]
            history.sort(key=lambda h: h.get("date",""))

            HISTORY_FILE.write_text(json.dumps(history, indent=2))
        except Exception as e:
            logger.debug(f"FII/DII history append failed: {e}")
