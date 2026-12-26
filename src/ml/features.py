"""Per-stock features. Every value on day t uses data up to day t only."""
import numpy as np
import pandas as pd

STOCK = ["r5", "r21", "r63", "r126", "r252", "mom12_1", "vol21", "vol63", "hi252", "lo252", "sma50", "sma200",
         "rsi14", "atr14", "liq", "vsurge", "deliv5", "deliv_chg", "tsize", "amihud", "max21"]
MARKET = ["mkt_r21", "mkt_r63", "mkt_vol", "breadth"]
FEATURES = STOCK + MARKET


def stock_features(df: pd.DataFrame) -> pd.DataFrame:
    c, h, l, v = df["close"], df["high"], df["low"], df["volume"]
    r = c.pct_change()
    f = pd.DataFrame({"date": df["date"]})
    for n in (5, 21, 63, 126, 252):
        f[f"r{n}"] = c / c.shift(n) - 1
    f["mom12_1"] = c.shift(21) / c.shift(252) - 1
    f["vol21"] = r.rolling(21).std()
    f["vol63"] = r.rolling(63).std()
    f["hi252"] = c / c.rolling(252).max() - 1
    f["lo252"] = c / c.rolling(252).min() - 1
    f["sma50"] = c / c.rolling(50).mean() - 1
    f["sma200"] = c / c.rolling(200).mean() - 1
    up = r.clip(lower=0).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    down = (-r.clip(upper=0)).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    f["rsi14"] = 100 * up / (up + down)
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    f["atr14"] = tr.rolling(14).mean() / c
    med = df["turnover"].rolling(63).median()
    f["liq"] = med
    f["vsurge"] = v.rolling(5).mean() / v.rolling(63).mean()
    d = df["deliv_pct"].astype(float)
    f["deliv5"] = d.rolling(5, min_periods=3).mean()
    f["deliv_chg"] = f["deliv5"] - d.rolling(63, min_periods=20).mean()
    ts = df["turnover"] / df["trades"].replace(0, np.nan)
    f["tsize"] = ts.rolling(5, min_periods=3).mean() / ts.rolling(63, min_periods=20).mean()
    f["amihud"] = (r.abs() / df["turnover"].replace(0, np.nan)).rolling(21, min_periods=10).mean()
    f["max21"] = r.rolling(21).max()
    f["close"] = c
    f["raw_close"] = df["raw_close"] if "raw_close" in df else c
    f["med_turnover"] = med
    f["bars"] = np.arange(1, len(df) + 1)
    f["jump"] = r.abs().rolling(252, min_periods=1).max()      # likely unadjusted corporate action
    return f.replace([np.inf, -np.inf], np.nan)


def forward_returns(df: pd.DataFrame, calendar: pd.DatetimeIndex, horizons) -> pd.DataFrame:
    """Enter at the next open, exit at the close h market days after day t.
    A stock that stops trading exits at its last close. Unfinished windows stay empty."""
    dates = df["date"].to_numpy()
    o, c = df["open"].to_numpy(float), df["close"].to_numpy(float)
    n = len(df)
    pos = calendar.searchsorted(dates)
    out = pd.DataFrame({"date": df["date"]})
    nxt = np.arange(n) + 1
    entry = np.where(nxt < n, o[np.minimum(nxt, n - 1)], np.nan)
    for h in horizons:
        end = pos + h
        done = end < len(calendar)
        end_date = calendar.to_numpy()[np.minimum(end, len(calendar) - 1)]
        j = np.searchsorted(dates, end_date, side="right") - 1
        ret = c[j] / entry - 1
        out[f"fwd{h}"] = np.where(done & (j >= nxt), ret, np.nan)
    return out
