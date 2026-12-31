"""
What the regime rule said on past days, and what price did next. Each day's label uses only
that day's close and earlier, so this is what the page would have shown at the time.
"""
import time
from datetime import date, datetime
from zoneinfo import ZoneInfo

import pandas as pd

from src.analysis.regime_detector import Regime, RuleBasedRegimeDetector
from src.data.models import Interval

DAYS_BACK = 1825            # calendar days of candles to ask for
WARMUP = 60                 # candles the indicators need first
TIMELINE = 250
HORIZONS = (5, 20)
REFRESH_SECONDS = 15 * 60
_fetched: dict[str, float] = {}      # symbol -> when fresh candles last arrived


def candles(dm, symbol: str) -> tuple[pd.DataFrame, bool]:
    """
    Daily candles, fetched again when older than 15 minutes (the data cache alone allows a day).
    The flag is True when the fetch failed and these are saved prices.
    """
    due = time.monotonic() - _fetched.get(symbol, float("-inf")) >= REFRESH_SECONDS
    if due:
        fresh = dm.get_ohlcv(symbol, Interval.D1, days_back=DAYS_BACK, force_refresh=True)
        if not fresh.empty:
            _fetched[symbol] = time.monotonic()
            return fresh, False
    return dm.get_ohlcv(symbol, Interval.D1, days_back=DAYS_BACK), due


def wilder_adx(df: pd.DataFrame, period: int = 14) -> float | None:
    """ADX with Wilder's smoothing, as charting sites show it. For comparison: labels do not use it."""
    if len(df) < period * 3:
        return None
    high, low, close = df["high"], df["low"], df["close"]
    up, down = high.diff(), -low.diff()
    plus = up.where((up > down) & (up > 0), 0.0)
    minus = down.where((down > up) & (down > 0), 0.0)
    true_range = pd.concat([high - low, (high - close.shift()).abs(), (low - close.shift()).abs()], axis=1).max(axis=1)

    def smooth(series):
        return series.ewm(alpha=1 / period, adjust=False).mean()

    plus_di, minus_di = smooth(plus) / smooth(true_range), smooth(minus) / smooth(true_range)
    total = plus_di + minus_di
    value = smooth(100 * (plus_di - minus_di).abs() / total.where(total > 0)).iloc[-1]
    return round(float(value), 1) if pd.notna(value) else None


def session_dates(index: pd.DatetimeIndex) -> list[date]:
    """The trading day of each candle. Stored times are UTC, so midnight in India is 18:30 the day before."""
    return [(t + pd.Timedelta(hours=12)).date() for t in index]


def labels(features: pd.DataFrame) -> pd.Series:
    rule = RuleBasedRegimeDetector()
    return pd.Series([rule.detect(features.iloc[i]).regime.value for i in range(WARMUP, len(features))],
                     index=features.index[WARMUP:], dtype=object)


def _after(close: pd.Series, horizon: int) -> pd.Series:
    """Move from the NEXT close (the first one you could act on) to `horizon` sessions after it."""
    return (close.shift(-(horizon + 1)) / close.shift(-1) - 1) * 100


def _numbers(moves: pd.Series) -> dict:
    moves = moves.dropna()
    if not len(moves):
        return {"days": 0, "median_pct": None, "rose_pct": None}
    return {"days": int(len(moves)), "median_pct": round(float(moves.median()), 2),
            "rose_pct": round(float((moves > 0).mean() * 100), 1)}


def summarise(features: pd.DataFrame, today: date | None = None) -> dict | None:
    """None when there are too few candles."""
    if len(features) <= WARMUP:
        return None
    today = today or datetime.now(ZoneInfo("Asia/Kolkata")).date()
    said = labels(features)
    dates = session_dates(said.index)
    unfinished = dates[-1] >= today
    closed = said.iloc[:-1] if unfinished else said
    close = features["close"].loc[closed.index]
    moves = {h: _after(close, h) for h in HORIZONS}
    starts = closed != closed.shift()                       # first day of each run

    rows = []
    for name in [r.value for r in Regime]:
        here = closed == name
        rows.append({"regime": name, "days": int(here.sum()), "spells": int((here & starts).sum()),
                     "after": {str(h): _numbers(moves[h][here]) for h in HORIZONS}})

    run = 0
    for label in reversed(said.tolist()):
        if label != said.iloc[-1]:
            break
        run += 1
    return {"as_of": str(dates[-1]), "unfinished": unfinished,
            "since": str(dates[-run]), "sessions_in_row": run,
            "from": str(dates[0]), "to": str(session_dates(closed.index)[-1]),
            "all_days": {str(h): _numbers(moves[h]) for h in HORIZONS},
            "rows": rows,
            "timeline": [[str(d), v] for d, v in zip(dates[-TIMELINE:], said.tolist()[-TIMELINE:])]}
