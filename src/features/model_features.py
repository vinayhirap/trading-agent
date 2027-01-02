"""
The ONE feature builder used by both training and live inference.

If training and live code build features differently the model is fed
garbage, so both must call build_model_features().
"""
import numpy as np
import pandas as pd

from src.features.feature_engine import FeatureEngine
from src.features.regime_features import add_regime_features

FEATURE_SCHEMA = 3  # bump whenever feature definitions change; old models get rejected

# Raw price / volume levels. Their size depends on the share price, not on behaviour,
# so a model pooled across symbols must never see them.
_RAW_LEVELS = [
    "open", "high", "low", "close", "volume", "atr_14", "vol_sma20",
    "obv", "obv_ema", "obv_slope", "cvd", "cvd_slope",
    "macd", "macd_signal", "macd_hist", "macd_hist_chg",
    "ema9_21_xo", "ema21_50_xo", "macd_trend_conf",
]


def build_model_features(df: pd.DataFrame, market_df: pd.DataFrame = None) -> pd.DataFrame:
    """Scale-free features. Every value at bar t uses only data up to bar t."""
    f = add_regime_features(FeatureEngine("1d").build(df, drop_na=False, market_df=market_df))
    close = f["close"]
    for col in ("macd", "macd_signal", "macd_hist", "macd_hist_chg",
                "ema9_21_xo", "ema21_50_xo", "macd_trend_conf"):
        f[col + "_pct"] = f[col] / close
    for col in ("obv_slope", "cvd_slope"):
        f[col + "_norm"] = f[col] / f["vol_sma20"].replace(0, np.nan)
    f = f.drop(columns=_RAW_LEVELS, errors="ignore")
    return f.replace([np.inf, -np.inf], np.nan)
