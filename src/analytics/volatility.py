"""Annualised volatility estimators from daily OHLC, and volatility cones."""
import numpy as np
import pandas as pd

DAYS = 252


def close_to_close(df: pd.DataFrame, window: int = 21) -> pd.Series:
    return np.log(df["close"]).diff().rolling(window).std() * np.sqrt(DAYS)


def parkinson(df: pd.DataFrame, window: int = 21) -> pd.Series:
    x = np.log(df["high"] / df["low"]) ** 2 / (4 * np.log(2))
    return np.sqrt(x.rolling(window).mean() * DAYS)


def garman_klass(df: pd.DataFrame, window: int = 21) -> pd.Series:
    x = 0.5 * np.log(df["high"] / df["low"]) ** 2 - (2 * np.log(2) - 1) * np.log(df["close"] / df["open"]) ** 2
    return np.sqrt(x.rolling(window).mean().clip(lower=0) * DAYS)


def yang_zhang(df: pd.DataFrame, window: int = 21) -> pd.Series:
    """Counts the overnight gap as well as the session range."""
    overnight = np.log(df["open"] / df["close"].shift())
    session = np.log(df["close"] / df["open"])
    up, down = np.log(df["high"] / df["open"]), np.log(df["low"] / df["open"])
    rs = up * (up - session) + down * (down - session)
    k = 0.34 / (1.34 + (window + 1) / (window - 1))
    var = overnight.rolling(window).var() + k * session.rolling(window).var() + (1 - k) * rs.rolling(window).mean()
    return np.sqrt(var * DAYS)


def cones(df: pd.DataFrame, windows=(10, 21, 63, 126), estimator=yang_zhang) -> pd.DataFrame:
    """Where today's volatility sits within this share's own history."""
    rows = []
    for w in windows:
        v = estimator(df, w).dropna()
        if len(v) < w * 2:
            continue
        rows.append({"window": w, "now": v.iloc[-1], "min": v.min(), "p25": v.quantile(0.25),
                     "median": v.median(), "p75": v.quantile(0.75), "max": v.max(),
                     "percentile": float((v <= v.iloc[-1]).mean() * 100)})
    return pd.DataFrame(rows)
