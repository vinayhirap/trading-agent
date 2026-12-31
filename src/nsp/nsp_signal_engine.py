# trading-agent/src/nsp/nsp_signal_engine.py
"""
NSP v40 — Nifty Signal Pro | Python Port (multi-symbol edition)
================================================================
Full faithful port of the Pine Script NSP v40 indicator.
Now supports multiple symbols via NSPWatchlistManager.

Logic implemented (bar-by-bar on a rolling DataFrame):
  - EMA 9 / 21 / 50
  - Supertrend (factor=2.0, period=10)
  - VWAP (session-anchored)
  - RSI 14
  - ADX / DMI 14
  - Bollinger Bands (20, 2.0) — width, expansion, squeeze
  - Volume filter (> 0.75 × 20-bar SMA)
  - Candle quality (bull_bar, bear_bar, bull_strong, bear_strong)
  - Compression gate (5-bar range < 0.8 × ATR14)
  - Open-block gate (first 4 bars of new day)
  - Buy/Sell confidence score (buy_sc / sell_sc, 0-100)
  - Dynamic min_conf threshold (regime + late-session adj)
  - Trend-lock / crash / rally / post-crash / post-rally blocks
  - Same-zone duplicate filter (0.5 ATR)
  - Transition gate (bars_since_buy / bars_since_sell)
  - HTF 15-min confluence (htf_bull / htf_bear)
  - Adaptive cooldown
  - Adaptive conflict gap (cgap)
  - SL / T1 / T2 calculation
  - Session filter 09:15 - 15:00 IST weekdays

Data source: AngelOneAdapter -> yfinance fallback
Alerts:     Telegram via TelegramSender
Scheduler:  APScheduler (every 5 min, session hours only)
"""

from __future__ import annotations

import os

import math
import time
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from loguru import logger

# -- Project imports ─────────────────────────────────────────────────────────
from src.data.adapters.angel_one_adapter import AngelOneAdapter
from src.data.models import Interval
from src.alerts.daily_summary import NotificationPrefs
from src.alerts.telegram_sender import TelegramSender
from src.nsp.nsp_manager import nsp_manager
from src.nsp import nsp_status
from src.nsp.nsp_outcome import outcome
from src.utils.market_hours import market_hours

IST = ZoneInfo("Asia/Kolkata")

# ═══════════════════════════════════════════════════════════════════════════
#  CONSTANTS  (mirror Pine Script inputs / hard-coded values)
# ═══════════════════════════════════════════════════════════════════════════
MIN_CONF_PCT   = 70        # i_conf — global default; per-symbol override via manager
COOL_BARS      = 3         # i_cool
TREND_LOCK     = True      # i_tlock
SL_ATR_MULT    = 1.0       # i_sl_m
T1_R           = 1.2       # i_t1r
T2_R           = 1.5       # i_t2r

SESSION_START   = (9, 15)  # HH, MM IST
SESSION_END     = (15, 0)
LATE_SESS_START = (13, 30)

# Angel One only: the Yahoo tickers for these are US futures priced in dollars
MCX_SYMBOLS = {"GOLD", "SILVER", "CRUDEOIL", "COPPER", "NATURALGAS"}
BASE_INTERVAL = Interval.M5

LOOKBACK_BARS_5M  = 200


# ═══════════════════════════════════════════════════════════════════════════
#  INDICATOR HELPERS
# ═══════════════════════════════════════════════════════════════════════════

def _ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False).mean()


def _rma(series: pd.Series, period: int) -> pd.Series:
    """Wilder's RMA — same as Pine's ta.rma()."""
    return series.ewm(alpha=1 / period, adjust=False).mean()


def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain  = delta.clip(lower=0)
    loss  = (-delta).clip(lower=0)
    avg_g = _rma(gain, period)
    avg_l = _rma(loss, period)
    rs    = avg_g / avg_l.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def _atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int) -> pd.Series:
    tr = pd.concat([
        high - low,
        (high - close.shift(1)).abs(),
        (low  - close.shift(1)).abs(),
    ], axis=1).max(axis=1)
    return _rma(tr, period)


def _supertrend(high, low, close, factor=2.0, period=10):
    """Returns (st_line, st_dir) where st_dir < 0 → bullish, > 0 → bearish."""
    atr = _atr(high, low, close, period)
    hl2 = (high + low) / 2

    upper_basic = hl2 + factor * atr
    lower_basic = hl2 - factor * atr

    n = len(close)
    st_up   = [0.0] * n
    st_dn   = [0.0] * n
    st_line = [0.0] * n
    st_dir  = [1]   * n

    for i in range(1, n):
        if upper_basic.iloc[i] < st_up[i-1] or close.iloc[i-1] > st_up[i-1]:
            st_up[i] = upper_basic.iloc[i]
        else:
            st_up[i] = st_up[i-1]

        if lower_basic.iloc[i] > st_dn[i-1] or close.iloc[i-1] < st_dn[i-1]:
            st_dn[i] = lower_basic.iloc[i]
        else:
            st_dn[i] = st_dn[i-1]

        if st_line[i-1] == st_up[i-1]:
            st_line[i] = st_up[i] if close.iloc[i] <= st_up[i] else st_dn[i]
        else:
            st_line[i] = st_dn[i] if close.iloc[i] >= st_dn[i] else st_up[i]

        st_dir[i] = -1 if st_line[i] == st_dn[i] else 1

    return pd.Series(st_line, index=close.index), pd.Series(st_dir, index=close.index)


def _dmi(high, low, close, period=14):
    """Returns (DI+, DI-, ADX)."""
    tr      = pd.concat([
        high - low,
        (high - close.shift(1)).abs(),
        (low  - close.shift(1)).abs(),
    ], axis=1).max(axis=1)

    up_move   = high.diff()
    down_move = -low.diff()

    pdm = up_move.where((up_move > down_move) & (up_move > 0), 0.0)
    ndm = down_move.where((down_move > up_move) & (down_move > 0), 0.0)

    atr14 = _rma(tr,  period)
    pdi   = 100 * _rma(pdm, period) / atr14
    ndi   = 100 * _rma(ndm, period) / atr14

    dx    = (100 * (pdi - ndi).abs() / (pdi + ndi).replace(0, np.nan))
    adx   = _rma(dx, period)

    return pdi, ndi, adx


def _bollinger(close, period=20, std=2.0):
    mid = close.rolling(period).mean()
    sd  = close.rolling(period).std(ddof=0)
    return mid - std * sd, mid, mid + std * sd


def _vwap_session(df: pd.DataFrame) -> pd.Series:
    """Session-anchored VWAP, resets each calendar day."""
    prices = (df["high"] + df["low"] + df["close"]) / 3
    vol    = df["volume"]
    if not (vol > 0).any():          # no volume: session average of typical price
        vol = pd.Series(1.0, index=df.index)
    dates  = df.index.normalize()
    cum_pv = (prices * vol).groupby(dates).cumsum()
    cum_v  = vol.groupby(dates).cumsum()
    return cum_pv / cum_v.replace(0, np.nan)


def _percentile_nearest_rank(series: pd.Series, pct: float, length: int) -> pd.Series:
    def _pnr(arr):
        arr = arr[~np.isnan(arr)]
        if len(arr) == 0:
            return np.nan
        idx = math.ceil(pct / 100 * len(arr)) - 1
        return np.sort(arr)[max(0, idx)]
    return series.rolling(length).apply(_pnr, raw=True)


# ═══════════════════════════════════════════════════════════════════════════
#  SESSION HELPERS
# ═══════════════════════════════════════════════════════════════════════════

def _in_session(ts: pd.Timestamp) -> bool:
    t = ts.tz_convert(IST) if ts.tzinfo else ts
    mins = t.hour * 60 + t.minute
    return (SESSION_START[0] * 60 + SESSION_START[1]) <= mins < (SESSION_END[0] * 60 + SESSION_END[1])


def _in_late_session(ts: pd.Timestamp) -> bool:
    t = ts.tz_convert(IST) if ts.tzinfo else ts
    mins = t.hour * 60 + t.minute
    return (LATE_SESS_START[0] * 60 + LATE_SESS_START[1]) <= mins < (SESSION_END[0] * 60 + SESSION_END[1])


def _is_session_active() -> bool:
    now = datetime.now(IST)
    if now.weekday() >= 5 or market_hours.is_nse_holiday(now):
        return False
    mins = now.hour * 60 + now.minute
    # inclusive: the 15:00 tick evaluates the 14:55 candle
    return (SESSION_START[0] * 60 + SESSION_START[1]) <= mins <= (SESSION_END[0] * 60 + SESSION_END[1])


# ═══════════════════════════════════════════════════════════════════════════
#  PER-SYMBOL STATE
# ═══════════════════════════════════════════════════════════════════════════

def _bar_length(interval: Interval) -> pd.Timedelta:
    minutes = {Interval.M5: 5, Interval.M15: 15}
    return pd.Timedelta(minutes=minutes[interval])


class _SymbolState:
    """Stateful Pine `var` equivalents per symbol."""
    def __init__(self):
        self.last_b_price:   float = float("nan")
        self.last_s_price:   float = float("nan")
        self.bars_since_buy:  int  = 999
        self.bars_since_sell: int  = 999
        self.last_bar_time          = None


# ═══════════════════════════════════════════════════════════════════════════
#  MAIN ENGINE CLASS
# ═══════════════════════════════════════════════════════════════════════════

class NSPSignalEngine:
    """
    Multi-symbol stateful engine.
    Iterates over nsp_manager.active_symbols() each tick.
    """

    allow_stale = False   # True only for the --once test run

    def __init__(self):
        self.adapter    = AngelOneAdapter()
        self.telegram   = TelegramSender()
        self._connected = False
        self._login_day = None
        self._states: dict[str, _SymbolState] = {}
        self._yahoo: set[str] = set()      # symbols last served by the delayed fallback
        self._guard_fallback()

    def _state(self, symbol: str) -> _SymbolState:
        if symbol not in self._states:
            self._states[symbol] = _SymbolState()
        return self._states[symbol]

    def _guard_fallback(self) -> None:
        original = getattr(self.adapter, "_yf_fallback_ohlcv", None)
        if original is None:
            return

        def fallback(symbol, interval, start, end):
            if symbol in MCX_SYMBOLS:
                return pd.DataFrame()
            self._yahoo.add(symbol)
            ticker = "TMPV" if symbol == "TATAMOTORS" else symbol        # renamed 24 Oct 2025
            return original(ticker, interval, start, end + timedelta(days=1))   # Yahoo's end date is exclusive

        self.adapter._yf_fallback_ohlcv = fallback

    # -- Connection ────────────────────────────────────────────────────────

    def connect(self) -> bool:
        today = datetime.now(IST).date()
        if self._connected and self._login_day == today:
            return True
        ok = self.adapter.connect()      # Angel One logins expire overnight: once a day
        self._connected = True           # the yfinance fallback is always available
        self._login_day = today if ok else None
        if ok:
            logger.info("NSP: Angel One connected")
        else:
            logger.warning("NSP: Angel One not connected — yfinance fallback (delayed)")
        return True

    def _mcx_ready(self, symbol: str) -> bool:
        """True only with an Angel One login and a current (not hard-coded) contract."""
        if self._login_day is None:
            return False
        from src.streaming.mcx_token_manager import mcx_token_manager
        mcx_token_manager.start()
        info = mcx_token_manager.get_tokens().get(symbol)
        return bool(info) and not info["symbol"].endswith("_FALLBACK")

    # -- Data fetch ────────────────────────────────────────────────────────

    def _fetch_ohlcv(self, symbol: str, interval: Interval, bars: int) -> pd.DataFrame:
        end   = datetime.now(IST)
        start = end - timedelta(days=10)
        df    = self.adapter.fetch_ohlcv(symbol, interval, start, end)
        if df is None or df.empty:
            return pd.DataFrame()
        df = df.sort_index()
        if df.index.tzinfo is None:
            df.index = df.index.tz_localize("UTC")
        df.index = df.index.tz_convert(IST)
        # Candles are stamped with their START time: keep only finished ones
        df = df[df.index + _bar_length(interval) <= pd.Timestamp.now(tz=IST)]
        return df.iloc[-bars:].copy() if len(df) >= bars else df.copy()

    # -- Core indicators ───────────────────────────────────────────────────

    def _compute_indicators(self, df: pd.DataFrame, htf_bull, htf_bear, htf_rsi) -> dict:
        if len(df) < 55:
            return {}

        high  = df["high"]
        low   = df["low"]
        close = df["close"]
        vol   = df["volume"]
        n     = len(df)

        atr14 = _atr(high, low, close, 14)
        atr5  = _atr(high, low, close, 5)
        ema9  = _ema(close, 9)
        ema21 = _ema(close, 21)
        ema50 = _ema(close, 50)
        vwap  = _vwap_session(df)
        rsi14 = _rsi(close, 14)

        dip, dim, adx = _dmi(high, low, close, 14)
        st_line, st_dir = _supertrend(high, low, close, 2.0, 10)
        st_bull = st_dir < 0
        st_bear = st_dir > 0

        bb_lo, bb_mid, bb_up = _bollinger(close, 20, 2.0)
        bb_w   = (bb_up - bb_lo) / bb_mid.replace(0, np.nan)
        bb_exp = bb_w > bb_w.shift(1)
        bb_sq  = bb_w < _percentile_nearest_rank(bb_w, 50, 30)

        vol_avg = vol.rolling(20).mean()
        vol_ok  = vol > vol_avg * 0.75
        # Index feeds often send zero volume, which silently blocked every signal
        no_volume = not (vol > 0).any()
        if no_volume:
            vol_ok = pd.Series(True, index=close.index)

        e21_up4  = ema21 > ema21.shift(4)
        e21_dn4  = ema21 < ema21.shift(4)
        e21_slp  = (ema21 - ema21.shift(5)).abs() / atr14.replace(0, np.nan)
        e21_stup = (e21_slp > 0.25) & e21_up4
        e21_stdn = (e21_slp > 0.25) & e21_dn4

        body       = (close - df["open"]).abs()
        bull_bar   = (close > df["open"]) & (body > atr5 * 0.3)
        bear_bar   = (close < df["open"]) & (body > atr5 * 0.3)
        surge      = True if no_volume else (vol > vol_avg * 1.2)
        bull_strong= bull_bar & (body > atr5 * 0.6) & surge
        bear_strong= bear_bar & (body > atr5 * 0.6) & surge

        range_5bar    = high.rolling(5).max() - low.rolling(5).min()
        is_compressed = range_5bar < atr14 * 0.8

        buy_persist2  = (close > close.shift(1)) & (close.shift(1) >= close.shift(2))
        sell_persist2 = (close < close.shift(1)) & (close.shift(1) <= close.shift(2))

        drop_10 = (high.rolling(10).max() - close) / atr14.replace(0, np.nan)
        rise_10 = (close - low.rolling(10).min())  / atr14.replace(0, np.nan)

        in_deep_crash = (drop_10 > 4.0) & st_bear & (dim > dip * 1.3)
        in_deep_rally = (rise_10 > 4.0) & st_bull & (dip > dim * 1.3)

        bscl = pd.Series(999.0, index=close.index)
        bsrh = pd.Series(999.0, index=close.index)
        for i in range(1, n):
            bscl.iloc[i] = 0 if in_deep_crash.iloc[i] else bscl.iloc[i-1] + 1
            bsrh.iloc[i] = 0 if in_deep_rally.iloc[i] else bsrh.iloc[i-1] + 1

        crash_buy_block       = in_deep_crash
        rally_sell_block      = in_deep_rally
        post_crash_sell_block = (bscl < 6) & (close > ema21)
        post_rally_buy_block  = (bsrh < 6) & (close < ema21)

        in_sess      = pd.Series([_in_session(t)      for t in df.index], index=df.index)
        is_late_sess = pd.Series([_in_late_session(t) for t in df.index], index=df.index)
        day_bar_num  = df.groupby(df.index.normalize()).cumcount()
        open_blk     = day_bar_num < 4

        swing_hi_10 = high.rolling(10).max()
        swing_lo_10 = low.rolling(10).min()

        htf_bull_s = pd.Series(htf_bull, index=close.index)     # one value, or one per bar
        htf_bear_s = pd.Series(htf_bear, index=close.index)

        strong_up   = st_bull & htf_bull_s & e21_up4 & (adx > 20) & (dip > dim)
        strong_down = st_bear & htf_bear_s & e21_dn4 & (adx > 20) & (dim > dip)
        weak_up     = st_bull & (htf_bull_s | e21_up4) & (adx > 15)
        weak_down   = st_bear & (htf_bear_s | e21_dn4) & (adx > 15)
        is_choppy   = (adx < 18) & ~strong_up & ~strong_down
        is_flat     = (adx < 15) & (e21_slp < 0.2)

        very_strong_up   = strong_up   & (adx > 25) & (dip > dim * 1.4) & (htf_rsi > 58)
        very_strong_down = strong_down & (adx > 25) & (dim > dip * 1.4) & (htf_rsi < 42)

        near_swing_hi    = (close - swing_hi_10).abs() < atr14 * 0.5
        near_swing_lo    = (close - swing_lo_10).abs() < atr14 * 0.5
        in_reversal_zone = (near_swing_hi | near_swing_lo) & is_choppy

        def _sc(cond, pts): return cond.astype(int) * pts

        buy_sc = (
            _sc(st_bull,                     20) +
            _sc(htf_bull_s,                  16) +
            _sc(ema9 > ema21,                11) +
            _sc(close > vwap,                11) +
            _sc(close > ema50,               8)  +
            _sc((rsi14 > 50) & (rsi14 < 70), 9)  +
            _sc(dip > dim,                   8)  +
            _sc(adx > 18,                    8)  +
            _sc(vol_ok,                      5)  +
            _sc(e21_stup,                    4)
        )

        sell_sc = (
            _sc(st_bear,                     20) +
            _sc(htf_bear_s,                  16) +
            _sc(ema9 < ema21,                11) +
            _sc(close < vwap,                11) +
            _sc(close < ema50,               8)  +
            _sc((rsi14 < 50) & (rsi14 > 30), 9)  +
            _sc(dim > dip,                   8)  +
            _sc(adx > 18,                    8)  +
            _sc(vol_ok,                      5)  +
            _sc(e21_stdn,                    4)
        )

        late_chop_adj = (is_late_sess & (is_choppy | is_flat)).astype(int) * 8

        def _adj(i):
            if strong_up.iloc[i] or strong_down.iloc[i]: return -6
            if weak_up.iloc[i]   or weak_down.iloc[i]:   return  0
            if in_reversal_zone.iloc[i]:                  return 16
            if is_flat.iloc[i]:                           return 18
            if is_choppy.iloc[i]:                         return 12
            return 0

        adj = pd.Series([_adj(i) for i in range(n)], index=close.index)
        min_conf_dynamic = MIN_CONF_PCT + adj + late_chop_adj

        ema9_cross_up = (ema9 > ema21) & (ema9.shift(1) <= ema21.shift(1))
        ema9_cross_dn = (ema9 < ema21) & (ema9.shift(1) >= ema21.shift(1))
        near_e21_low  = (low.shift(1)  <= ema21.shift(1) * 1.001) & (close > ema21)
        near_e21_hi   = (high.shift(1) >= ema21.shift(1) * 0.999) & (close < ema21)

        tb1 = ema9_cross_up & (close > vwap) & bull_bar
        tb2 = st_bull & near_e21_low & bull_bar
        tb3 = bb_exp  & (close > bb_mid) & (ema9 > ema21) & (adx > 20) & (close > vwap) & bull_bar
        tb4 = (strong_up | (htf_bull_s & (adx > 22))) & bull_strong & (close > ema21) & (rsi14 > 48) & (rsi14 < 72)
        tb5 = strong_up & buy_persist2 & (close > ema21) & (rsi14 > 52) & (rsi14 < 68) & bull_bar

        ts1 = ema9_cross_dn & (close < vwap) & bear_bar
        ts2 = st_bear & near_e21_hi & bear_bar
        ts3 = bb_exp  & (close < bb_mid) & (ema9 < ema21) & (adx > 20) & (close < vwap) & bear_bar
        ts4 = (strong_down | (htf_bear_s & (adx > 22))) & bear_strong & (close < ema21) & (rsi14 < 52) & (rsi14 > 28)
        ts5 = strong_down & sell_persist2 & (close < ema21) & (rsi14 < 48) & (rsi14 > 30) & bear_bar

        any_buy  = (tb1 | tb2 | tb3 | tb4 | tb5) & vol_ok
        any_sell = (ts1 | ts2 | ts3 | ts4 | ts5) & vol_ok

        if TREND_LOCK:
            allow_b = ~strong_down & ~very_strong_down & ~crash_buy_block  & ~post_rally_buy_block
            allow_s = ~strong_up   & ~very_strong_up   & ~rally_sell_block & ~post_crash_sell_block
        else:
            allow_b = ~crash_buy_block  & ~post_rally_buy_block
            allow_s = ~rally_sell_block & ~post_crash_sell_block

        is_chop_or_flat_or_rev = is_choppy | is_flat | in_reversal_zone
        choppy_gate_b = (is_chop_or_flat_or_rev & (tb1 | tb3) & bull_bar) | (~is_chop_or_flat_or_rev & any_buy)
        choppy_gate_s = (is_chop_or_flat_or_rev & (ts1 | ts3) & bear_bar) | (~is_chop_or_flat_or_rev & any_sell)

        return {
            "close":          close,
            "high":           high,
            "low":            low,
            "atr14":          atr14,
            "atr5":           atr5,
            "ema21":          ema21,
            "buy_sc":         buy_sc,
            "sell_sc":        sell_sc,
            "min_conf":       min_conf_dynamic,
            "allow_b":        allow_b,
            "allow_s":        allow_s,
            "choppy_gate_b":  choppy_gate_b,
            "choppy_gate_s":  choppy_gate_s,
            "not_compressed": ~is_compressed,
            "bb_sq":          bb_sq,
            "open_blk":       open_blk,
            "in_sess":        in_sess,
            "is_choppy":      is_choppy,
            "is_flat":        is_flat,
            "adx":            adx,
            "swing_hi_10":    swing_hi_10,
            "swing_lo_10":    swing_lo_10,
        }

    # -- Signal evaluation ─────────────────────────────────────────────────

    def _eval_last_bar(self, ind: dict, state: _SymbolState,
                       symbol_min_conf: int | None = None) -> tuple[bool, bool, dict]:
        close   = float(ind["close"].iloc[-1])
        high    = float(ind["high"].iloc[-1])
        low     = float(ind["low"].iloc[-1])
        atr14   = float(ind["atr14"].iloc[-1])
        atr5    = float(ind["atr5"].iloc[-1])
        buy_sc  = float(ind["buy_sc"].iloc[-1])
        sell_sc = float(ind["sell_sc"].iloc[-1])
        adx     = float(ind["adx"].iloc[-1])

        # Per-symbol confidence override
        min_conf_base = symbol_min_conf if symbol_min_conf else float(ind["min_conf"].iloc[-1])

        too_close_b = (not math.isnan(state.last_b_price) and
                       abs(close - state.last_b_price) < atr14 * 0.5)
        too_close_s = (not math.isnan(state.last_s_price) and
                       abs(close - state.last_s_price) < atr14 * 0.5)

        in_buy_transition  = state.bars_since_buy  < 8
        in_sell_transition = state.bars_since_sell < 8
        cgap_b = 28 if in_sell_transition else 20
        cgap_s = 28 if in_buy_transition  else 20

        is_choppy = bool(ind["is_choppy"].iloc[-1]) or bool(ind["is_flat"].iloc[-1])
        cool_bars = COOL_BARS + 2 if is_choppy else COOL_BARS

        base_b = (
            bool(ind["choppy_gate_b"].iloc[-1]) and
            buy_sc >= min_conf_base and
            bool(ind["allow_b"].iloc[-1]) and
            not too_close_b and
            (buy_sc - sell_sc) >= cgap_b and
            not bool(ind["bb_sq"].iloc[-1]) and
            not bool(ind["open_blk"].iloc[-1]) and
            bool(ind["not_compressed"].iloc[-1]) and
            bool(ind["in_sess"].iloc[-1])
        )

        base_s = (
            bool(ind["choppy_gate_s"].iloc[-1]) and
            sell_sc >= min_conf_base and
            bool(ind["allow_s"].iloc[-1]) and
            not too_close_s and
            (sell_sc - buy_sc) >= cgap_s and
            not bool(ind["bb_sq"].iloc[-1]) and
            not bool(ind["open_blk"].iloc[-1]) and
            bool(ind["not_compressed"].iloc[-1]) and
            bool(ind["in_sess"].iloc[-1])
        )

        fin_b = base_b and state.bars_since_buy + 1 >= cool_bars
        fin_s = base_s and state.bars_since_sell + 1 >= cool_bars

        state.bars_since_buy  += 1
        state.bars_since_sell += 1

        if fin_b:
            state.last_b_price    = close
            state.bars_since_buy  = 0

        if fin_s:
            state.last_s_price    = close
            state.bars_since_sell = 0

        sw_lo = float(ind["low"].rolling(4).min().iloc[-1])
        sw_hi = float(ind["high"].rolling(4).max().iloc[-1])

        b_sl  = min(sw_lo - atr5 * 0.1, close - atr14 * SL_ATR_MULT)
        b_rsk = max(close - b_sl, atr5 * 0.3)
        b_sl  = close - b_rsk
        b_t1  = close + b_rsk * T1_R
        b_t2  = close + b_rsk * T2_R

        s_sl  = max(sw_hi + atr5 * 0.1, close + atr14 * SL_ATR_MULT)
        s_rsk = max(s_sl - close, atr5 * 0.3)
        s_sl  = close + s_rsk
        s_t1  = close - s_rsk * T1_R
        s_t2  = close - s_rsk * T2_R

        ctx = {
            "close":   close,
            "buy_sc":  round(buy_sc),
            "sell_sc": round(sell_sc),
            "adx":     round(adx, 1),
            "b_sl":    round(b_sl, 2),  "b_t1": round(b_t1, 2),  "b_t2": round(b_t2, 2),
            "s_sl":    round(s_sl, 2),  "s_t1": round(s_t1, 2),  "s_t2": round(s_t2, 2),
        }
        return fin_b, fin_s, ctx

    # -- Telegram message ──────────────────────────────────────────────────

    @staticmethod
    def _build_message(symbol: str, signal: str, ctx: dict, ts: datetime) -> str:
        ts_str = ts.strftime("%d %b %Y %H:%M IST")
        if signal == "BUY":
            return (
                f"🟢 <b>NSP v40 ▲ BUY — {symbol}</b>\n\n"
                f"Conf: <code>{ctx['buy_sc']}%</code>  |  ADX: <code>{ctx['adx']}</code>\n"
                f"SL:   <code>{ctx['b_sl']}</code>\n"
                f"T1:   <code>{ctx['b_t1']}</code>\n"
                f"T2:   <code>{ctx['b_t2']}</code>\n\n"
                f"<i>{symbol} · {ts_str}</i>"
            )
        else:
            return (
                f"🔴 <b>NSP v40 ▼ SELL — {symbol}</b>\n\n"
                f"Conf: <code>{ctx['sell_sc']}%</code>  |  ADX: <code>{ctx['adx']}</code>\n"
                f"SL:   <code>{ctx['s_sl']}</code>\n"
                f"T1:   <code>{ctx['s_t1']}</code>\n"
                f"T2:   <code>{ctx['s_t2']}</code>\n\n"
                f"<i>{symbol} · {ts_str}</i>"
            )

    # -- Per-symbol tick ───────────────────────────────────────────────────

    def _tick_symbol(self, symbol: str) -> None:
        """Run one evaluation cycle for a single symbol."""
        entry = nsp_manager.get(symbol)
        if not entry or not entry.enabled:
            return

        if symbol in MCX_SYMBOLS and not self._mcx_ready(symbol):
            self._note(symbol, "Needs an Angel One login and a current MCX contract: not checked")
            return

        self._yahoo.discard(symbol)
        df5 = self._fetch_ohlcv(symbol, BASE_INTERVAL, LOOKBACK_BARS_5M)
        if df5.empty:
            logger.warning(f"NSP [{symbol}]: no 5-min data")
            self._note(symbol, "No 5-minute data")
            return
        source = "Yahoo (delayed)" if symbol in self._yahoo else "Angel One"
        self._settle(symbol, df5)

        state = self._state(symbol)
        last_bar_time = df5.index[-1]
        if last_bar_time == state.last_bar_time:
            logger.debug(f"NSP [{symbol}]: bar {last_bar_time} already processed")
            return

        # Never alert on old data (holiday, first tick of the day, feed outage)
        age = pd.Timestamp.now(tz=IST) - (last_bar_time + _bar_length(BASE_INTERVAL))
        if age > _bar_length(BASE_INTERVAL) and not self.allow_stale:
            self._note(symbol, f"Data too old, skipped ({source})", bar=last_bar_time.isoformat())
            return

        replayed = self._replay(df5, entry.min_conf)
        if replayed is None:
            self._note(symbol, f"Not enough candles ({len(df5)} of 55)")
            return
        fin_b, fin_s, ctx, need = replayed
        state.last_bar_time = last_bar_time
        ctx["bar"] = last_bar_time.isoformat()
        ctx["source"] = source
        self._note(symbol, "BUY" if fin_b else "SELL" if fin_s else "No signal", bar=ctx["bar"],
                   source=source, buy_sc=ctx["buy_sc"], sell_sc=ctx["sell_sc"], need=need)
        now_ist = datetime.now(IST)

        if fin_b:
            logger.info(f"NSP [{symbol}] ▲ BUY  Conf={ctx['buy_sc']}% ADX={ctx['adx']} SL={ctx['b_sl']} T1={ctx['b_t1']} T2={ctx['b_t2']}")
            nsp_manager.update_last_signal(symbol, "BUY", ctx)
            self._alert(self._build_message(symbol, "BUY", ctx, now_ist), f"nsp:{symbol}:BUY:{last_bar_time}")
        elif fin_s:
            logger.info(f"NSP [{symbol}] ▼ SELL Conf={ctx['sell_sc']}% ADX={ctx['adx']} SL={ctx['s_sl']} T1={ctx['s_t1']} T2={ctx['s_t2']}")
            nsp_manager.update_last_signal(symbol, "SELL", ctx)
            self._alert(self._build_message(symbol, "SELL", ctx, now_ist), f"nsp:{symbol}:SELL:{last_bar_time}")
        else:
            logger.info(f"NSP [{symbol}]: no signal | buy_sc={ctx['buy_sc']} sell_sc={ctx['sell_sc']} min_conf={need} adx={ctx['adx']}")

    def _replay(self, df: pd.DataFrame, min_conf: int | None):
        """Rebuild cooldown and same-zone state from the candles, as the backtest does,
        so a restart or a missed tick cannot change the answer."""
        from src.backtesting.nsp_backtest import htf_bias     # it imports this module
        ind = self._compute_indicators(df, *htf_bias(df))
        if not ind:
            return None
        state = _SymbolState()
        for i in range(54, len(df)):
            window = {k: v.iloc[max(0, i - 3): i + 1] for k, v in ind.items()}
            buy, sell, ctx = self._eval_last_bar(window, state, min_conf)
        return buy, sell, ctx, round(float(min_conf or ind["min_conf"].iloc[-1]))

    @staticmethod
    def _note(symbol: str, text: str, **extra) -> None:
        nsp_status.note(symbol, text, **extra)

    def preview(self, symbol: str) -> bool:
        """Scores on the latest finished candle, for the page only: never a signal or an alert."""
        entry = nsp_manager.get(symbol)
        if not entry:
            return False
        if symbol in MCX_SYMBOLS and not self._mcx_ready(symbol):
            self._note(symbol, "Needs an Angel One login and a current MCX contract: not checked")
            return False
        self._yahoo.discard(symbol)
        df = self._fetch_ohlcv(symbol, BASE_INTERVAL, LOOKBACK_BARS_5M)
        if not df.empty:
            self._settle(symbol, df)
        replayed = None if df.empty else self._replay(df, entry.min_conf)
        if replayed is None:
            self._note(symbol, "No 5-minute data" if df.empty else f"Not enough candles ({len(df)} of 55)")
            return False
        _, _, ctx, need = replayed
        self._note(symbol, f"Preview only, candle {df.index[-1]:%d %b %H:%M}", bar=df.index[-1].isoformat(),
                   source="Yahoo (delayed)" if symbol in self._yahoo else "Angel One",
                   buy_sc=ctx["buy_sc"], sell_sc=ctx["sell_sc"], need=need)
        return True

    @staticmethod
    def _settle(symbol: str, df: pd.DataFrame) -> None:
        entry = nsp_manager.get(symbol)
        found = {h["bar"]: o for h in (entry.history if entry else [])
                 if "outcome" not in h and (o := outcome(h, df))}
        if found:
            nsp_manager.set_outcomes(symbol, found)

    def _alert(self, message: str, key: str) -> None:
        """NSP failed its backtest: no phone alerts unless NSP_ALERTS=1. The page still updates."""
        if os.getenv("NSP_ALERTS") != "1":
            logger.info("NSP alert not sent (failed backtest; set NSP_ALERTS=1 for paper testing)")
            return
        if not NotificationPrefs.load().is_enabled("signal_alert"):
            return
        self.telegram.send_once(key, 86400, "PAPER ONLY: NSP failed its backtest.\n" + message)

    # -- Public tick (called by scheduler) ─────────────────────────────────

    def tick(self) -> None:
        if not _is_session_active():
            logger.debug("NSP: outside session — skipping")
            return
        if not nsp_manager.global_enabled:
            logger.debug("NSP: global kill-switch OFF")
            return
        if not self.connect():
            return

        active = nsp_manager.active_symbols()
        if not active:
            logger.debug("NSP: no active symbols")
            return

        logger.debug(f"NSP tick: {len(active)} symbols → {active}")
        for symbol in active:
            try:
                self._tick_symbol(symbol)
            except Exception as e:
                logger.exception(f"NSP [{symbol}] tick error: {e}")
                self._note(symbol, f"Error: {type(e).__name__} (see the engine window)")
            time.sleep(0.4)      # Angel One rejects bursts of candle requests


# ═══════════════════════════════════════════════════════════════════════════
#  STANDALONE RUNNER
# ═══════════════════════════════════════════════════════════════════════════

def _run_scheduler() -> None:
    try:
        from apscheduler.schedulers.blocking import BlockingScheduler
    except ImportError:
        raise SystemExit("Run: pip install apscheduler")

    if nsp_status.read()["running"]:
        raise SystemExit("An NSP engine is already running (probably inside the dashboard). "
                         "If you just closed it, wait 3 minutes.")
    engine = NSPSignalEngine()

    # restarts must not repeat this, and it is pointless when NSP alerts are off
    if (engine.telegram.is_configured and os.getenv("NSP_ALERTS") == "1"
            and NotificationPrefs.load().is_enabled("signal_alert")):
        active = nsp_manager.active_symbols()
        engine.telegram.send_once(
            f"nsp:started:{datetime.now(IST).date()}", 86400,
            f"🚀 <b>NSP v40 engine started</b>\n"
            f"Watching: <code>{', '.join(active)}</code>\n"
            f"Session: 09:15–15:00 IST"
        )

    sched = BlockingScheduler(timezone=str(IST))
    sched.add_job(
        engine.tick,
        trigger="cron",
        day_of_week="mon-fri",
        hour="9-15",
        minute="*/5",
        second=10,
        id="nsp_tick",
        max_instances=1,
        misfire_grace_time=60,
    )

    nsp_status.beat()
    sched.add_job(nsp_status.beat, trigger="interval", minutes=1, id="nsp_beat")

    logger.info("NSP v40 scheduler started — waiting for session …")
    try:
        sched.start()
    except (KeyboardInterrupt, SystemExit):
        logger.info("NSP v40 scheduler stopped.")


if __name__ == "__main__":
    _run_scheduler()