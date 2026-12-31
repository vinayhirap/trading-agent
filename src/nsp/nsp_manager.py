# trading-agent/src/nsp/nsp_manager.py
"""
NSP Watch-list Manager
======================
Persists user-configured NSP alert targets to data/nsp_watchlist.json.

Each entry stores:
  symbol      — e.g. "BANKNIFTY"
  enabled     — bool  (on/off toggle)
  min_conf    — per-symbol confidence override (None → use global 70)
  added_at    — ISO timestamp
  last_signal — dict with last fired signal details (or None)

Public API (used by FastAPI routes + the engine):
  manager.list_symbols()           → list of WatchEntry
  manager.add(symbol, min_conf)    → WatchEntry
  manager.remove(symbol)           → bool
  manager.toggle(symbol)           → WatchEntry
  manager.set_enabled(symbol, v)   → WatchEntry
  manager.update_last_signal(sym, kind, ctx) → None
  manager.is_active(symbol)        → bool  (enabled AND not paused globally)

Global kill-switch:
  manager.global_enabled           → bool
  manager.set_global(v)            → None
"""

from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from loguru import logger
from pydantic import BaseModel

from src.nsp import nsp_status

# ── Default symbols the engine always monitors (cannot be removed, only toggled)
DEFAULT_SYMBOLS = {"NIFTY50"}

# ── Symbols that the NSP engine actually supports (Angel One tokens exist)
SUPPORTED_SYMBOLS = [
    # Indices
    "NIFTY50", "BANKNIFTY", "NIFTYIT", "SENSEX",
    # Equities
    "RELIANCE", "TCS", "HDFCBANK", "INFY", "ICICIBANK",
    "SBIN", "WIPRO", "AXISBANK", "KOTAKBANK", "LT",
    "BAJFINANCE", "MARUTI", "SUNPHARMA", "BHARTIARTL", "TATASTEEL",
    "TATAMOTORS", "JSWSTEEL", "HINDALCO", "ONGC", "NTPC",
    # Commodities (MCX — engine will use 5-min bars via Angel One)
    "GOLD", "SILVER", "CRUDEOIL", "COPPER", "NATURALGAS",
]

WATCHLIST_PATH = Path(__file__).resolve().parents[2] / "data" / "nsp_watchlist.json"


class WatchEntry(BaseModel):
    symbol:      str
    enabled:     bool        = True
    min_conf:    Optional[int] = None   # None → use global MIN_CONF_PCT (70)
    added_at:    str         = ""
    last_signal: Optional[dict] = None
    history:     list[dict] = []     # newest first
    # filled in when listed, never saved
    status:         Optional[dict] = None
    engine_running: bool = False
    market_open:    bool = False


HISTORY_LIMIT = 50


class NSPWatchlistManager:
    """Thread-safe persistent watch-list for NSP symbols."""

    def __init__(self):
        self._lock    = threading.Lock()
        self._entries: dict[str, WatchEntry] = {}
        self._global_enabled: bool = True
        self._mtime = 0
        self._load()

    @property
    def global_enabled(self) -> bool:
        with self._lock:
            self._refresh()
            return self._global_enabled

    def _refresh(self) -> None:
        """The dashboard and the engine are separate processes: reread if the file changed."""
        try:
            mtime = WATCHLIST_PATH.stat().st_mtime_ns
            if mtime == self._mtime:
                return
            raw = json.loads(WATCHLIST_PATH.read_text())
            self._entries = {i["symbol"]: WatchEntry(**i) for i in raw.get("entries", [])}
            self._global_enabled = raw.get("global_enabled", True)
            self._mtime = mtime
        except (OSError, ValueError) as ex:
            logger.warning(f"NSP watchlist reread failed: {ex}")

    # ── Persistence ───────────────────────────────────────────────────────

    def _load(self) -> None:
        try:
            if WATCHLIST_PATH.exists():
                raw = json.loads(WATCHLIST_PATH.read_text())
                self._global_enabled = raw.get("global_enabled", True)
                for item in raw.get("entries", []):
                    e = WatchEntry(**item)
                    self._entries[e.symbol] = e
                logger.info(f"NSP watchlist loaded: {len(self._entries)} symbols")
            else:
                # Seed with NIFTY50
                self._seed_defaults()
        except Exception as ex:
            logger.warning(f"NSP watchlist load error: {ex} — seeding defaults")
            try:       # keep the damaged file: seeding would overwrite the owner's list
                WATCHLIST_PATH.replace(WATCHLIST_PATH.with_suffix(".damaged.json"))
            except OSError:
                pass
            self._entries = {}
            self._seed_defaults()

    def _seed_defaults(self) -> None:
        for sym in DEFAULT_SYMBOLS:
            self._entries[sym] = WatchEntry(
                symbol=sym,
                enabled=True,
                added_at=datetime.now(timezone.utc).isoformat(),
            )
        self._save()

    def _save(self) -> None:
        try:
            WATCHLIST_PATH.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "global_enabled": self._global_enabled,
                "entries": [e.model_dump(exclude={"status", "engine_running", "market_open"})
                            for e in self._entries.values()],
            }
            tmp = WATCHLIST_PATH.with_suffix(".tmp")
            tmp.write_text(json.dumps(payload, indent=2))
            tmp.replace(WATCHLIST_PATH)   # readers never see a half-written file
            self._mtime = WATCHLIST_PATH.stat().st_mtime_ns
        except Exception as ex:
            logger.error(f"NSP watchlist save error: {ex}")

    # ── Public read API ───────────────────────────────────────────────────

    def list_symbols(self) -> list[WatchEntry]:
        with self._lock:
            self._refresh()
            entries = list(self._entries.values())
        from src.nsp.nsp_signal_engine import _is_session_active     # it imports this module
        engine, market = nsp_status.read(), _is_session_active()
        return [e.model_copy(update={"status": engine["symbols"].get(e.symbol),
                                     "engine_running": engine["running"], "market_open": market})
                for e in entries]

    def get(self, symbol: str) -> Optional[WatchEntry]:
        with self._lock:
            self._refresh()
            return self._entries.get(symbol.upper())

    def is_active(self, symbol: str) -> bool:
        """True only if global kill-switch is on AND symbol is enabled."""
        if not self.global_enabled:
            return False
        entry = self.get(symbol)
        return entry is not None and entry.enabled

    def active_symbols(self) -> list[str]:
        with self._lock:
            self._refresh()
            if not self._global_enabled:
                return []
            return [s for s, e in self._entries.items() if e.enabled]

    # ── Public write API ──────────────────────────────────────────────────

    def add(self, symbol: str, min_conf: Optional[int] = None) -> WatchEntry:
        symbol = symbol.upper().strip()
        if symbol not in SUPPORTED_SYMBOLS:
            raise ValueError(f"{symbol} not supported. Choose from: {SUPPORTED_SYMBOLS}")
        with self._lock:
            self._refresh()
            if symbol in self._entries:
                # Re-enable if it was disabled
                self._entries[symbol].enabled = True
                if min_conf is not None:
                    self._entries[symbol].min_conf = min_conf
                self._save()
                return self._entries[symbol]
            entry = WatchEntry(
                symbol=symbol,
                enabled=True,
                min_conf=min_conf,
                added_at=datetime.now(timezone.utc).isoformat(),
            )
            self._entries[symbol] = entry
            self._save()
            logger.info(f"NSP watchlist: added {symbol}")
            return entry

    def remove(self, symbol: str) -> bool:
        symbol = symbol.upper().strip()
        if symbol in DEFAULT_SYMBOLS:
            raise ValueError(f"{symbol} is a default and cannot be removed — use toggle to disable.")
        with self._lock:
            self._refresh()
            if symbol not in self._entries:
                return False
            del self._entries[symbol]
            self._save()
            logger.info(f"NSP watchlist: removed {symbol}")
            return True

    def toggle(self, symbol: str) -> WatchEntry:
        symbol = symbol.upper().strip()
        with self._lock:
            self._refresh()
            if symbol not in self._entries:
                raise KeyError(f"{symbol} not in watchlist")
            self._entries[symbol].enabled = not self._entries[symbol].enabled
            self._save()
            state = "ON" if self._entries[symbol].enabled else "OFF"
            logger.info(f"NSP watchlist: {symbol} → {state}")
            return self._entries[symbol]

    def set_enabled(self, symbol: str, value: bool) -> WatchEntry:
        symbol = symbol.upper().strip()
        with self._lock:
            self._refresh()
            if symbol not in self._entries:
                raise KeyError(f"{symbol} not in watchlist")
            self._entries[symbol].enabled = value
            self._save()
            return self._entries[symbol]

    def set_min_conf(self, symbol: str, min_conf: Optional[int]) -> WatchEntry:
        symbol = symbol.upper().strip()
        with self._lock:
            self._refresh()
            if symbol not in self._entries:
                raise KeyError(f"{symbol} not in watchlist")
            self._entries[symbol].min_conf = min_conf
            self._save()
            return self._entries[symbol]

    def set_global(self, value: bool) -> None:
        with self._lock:
            self._refresh()
            self._global_enabled = value
            self._save()
            logger.info(f"NSP global kill-switch → {'ON' if value else 'OFF'}")
        if value:      # "ON" on the page means an engine is really running
            from src.nsp import nsp_runner     # it imports this module
            nsp_runner.start()

    def update_last_signal(self, symbol: str, kind: str, ctx: dict) -> None:
        """Called by the engine after a signal fires."""
        symbol = symbol.upper().strip()
        with self._lock:
            self._refresh()
            if symbol not in self._entries:
                return
            entry = self._entries[symbol]
            signal = {"kind": kind, "time": datetime.now(timezone.utc).isoformat(), **ctx}
            previous = entry.last_signal or {}
            if signal.get("bar") and (previous.get("bar"), previous.get("kind")) == (signal["bar"], kind):
                return                       # same candle after a restart
            entry.last_signal = signal
            entry.history = [signal, *entry.history][:HISTORY_LIMIT]
            self._save()


    def set_outcomes(self, symbol: str, by_bar: dict) -> None:
        with self._lock:
            self._refresh()
            entry = self._entries.get(symbol.upper())
            if not entry:
                return
            entry.history = [{**h, "outcome": by_bar[h.get("bar")]} if h.get("bar") in by_bar else h
                             for h in entry.history]
            self._save()


# ── Singleton ─────────────────────────────────────────────────────────────────
nsp_manager = NSPWatchlistManager()