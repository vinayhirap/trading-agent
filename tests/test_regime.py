from datetime import date

import pandas as pd
import pytest

from src.alerts import daily_summary
from src.analysis import regime_history
from src.analysis.regime_detector import HMMRegimeDetector, Regime, RuleBasedRegimeDetector
from src.features.feature_engine import FeatureEngine

rule = RuleBasedRegimeDetector()


def read(adx, way, **more):
    return rule.detect(pd.Series({"adx": adx, "di_diff": 25 * way, "ema9_pct": .02 * way, "ema50_pct": .05 * way,
                                  "macd_hist": way, "macd_hist_chg": way, "atr_ratio": 1, "bb_width": .04, **more}))


@pytest.mark.parametrize("adx", [21, 26, 31, 45])
def test_a_fall_is_read_like_a_rise(adx):
    up, down = read(adx, 1), read(adx, -1)
    assert (up.regime, down.regime) == (Regime.BULL_TREND, Regime.BEAR_TREND)
    assert up.confidence == down.confidence
    assert all("+DI" not in text for text in down.supporting_factors)


def test_strong_move_without_agreement_is_not_called_sideways():
    result = read(31, 0)
    assert result.regime == Regime.RANGING_LOW and "disagree" in result.description
    assert any("strong trend" in text for text in result.conflicting_factors)


def test_the_hmm_does_not_change_the_score():
    det = HMMRegimeDetector()
    det._trained, det._model = True, object()
    features = pd.Series({"adx": 31, "di_diff": 25})
    assert det.detect(features).confidence == rule.detect(features).confidence


def test_daily_summary_reads_indicators_not_prices(monkeypatch):
    days = pd.bdate_range("2026-06-01", periods=120)
    close = pd.Series([25000 - 60 * i for i in range(120)], index=days, dtype=float)
    frame = pd.DataFrame({"open": close, "high": close + 40, "low": close - 40, "close": close, "volume": 0.0})
    from src.data.manager import DataManager
    monkeypatch.setattr(DataManager, "get_ohlcv", lambda *a, **k: frame)
    assert daily_summary._fetch_regime() == "BEAR_TREND"


def candles(n=400):
    import numpy as np
    days = pd.bdate_range("2025-01-01", periods=n, tz="UTC") - pd.Timedelta(hours=5, minutes=30)
    close = pd.Series(20000 * np.exp(np.cumsum(np.random.default_rng(5).normal(0, .012, n))), index=days)
    return pd.DataFrame({"open": close, "high": close * 1.008, "low": close * .992, "close": close, "volume": 0.0})


def test_history_never_uses_later_candles():
    build = FeatureEngine().build
    full = regime_history.labels(build(candles(), drop_na=False))
    cut = regime_history.labels(build(candles().iloc[:250], drop_na=False))
    assert full.iloc[:len(cut)].tolist() == cut.tolist()


def test_history_counts_and_dates():
    features = FeatureEngine().build(candles(), drop_na=False)
    out = regime_history.summarise(features, today=date(2030, 1, 1))
    assert out["as_of"] == str(pd.bdate_range("2025-01-01", periods=400)[-1].date())   # India date, not UTC
    assert sum(r["days"] for r in out["rows"]) == 400 - regime_history.WARMUP
    assert out["all_days"]["5"]["days"] == 400 - regime_history.WARMUP - 6
    assert out["timeline"][-1][0] == out["as_of"] and 1 <= out["sessions_in_row"] <= 340
    assert not out["unfinished"]
    assert regime_history.summarise(features, today=date.fromisoformat(out["as_of"]))["unfinished"]
    assert regime_history.summarise(features.iloc[:50]) is None


def test_the_move_after_a_label_starts_at_the_next_close():
    close = pd.Series([100.0, 200, 210, 220, 230, 240, 300])
    assert regime_history._after(close, 5).iloc[0] == 50


def test_old_cache_is_refreshed_and_a_failed_fetch_says_so():
    class Data:
        calls, works = [], True

        def get_ohlcv(self, symbol, interval, days_back, force_refresh=False):
            self.calls.append(force_refresh)
            return candles(100) if self.works or not force_refresh else pd.DataFrame()

    regime_history._fetched.clear()
    data = Data()
    assert regime_history.candles(data, "X")[1] is False
    assert regime_history.candles(data, "X")[1] is False        # within 15 minutes: no new fetch
    assert data.calls == [True, False]
    data.works, data.calls[:] = False, []
    frame, saved = regime_history.candles(data, "Y")
    assert saved and len(frame) == 100 and data.calls == [True, False]


def test_wilder_adx_matches_the_textbook_recursion():
    df = candles(300)
    high, low, close = (df[c].tolist() for c in ("high", "low", "close"))
    tr = plus = minus = adx = None
    for i in range(1, len(df)):
        up, down = high[i] - high[i - 1], low[i - 1] - low[i]
        now = (max(high[i] - low[i], abs(high[i] - close[i - 1]), abs(low[i] - close[i - 1])),
               up if up > down and up > 0 else 0, down if down > up and down > 0 else 0)
        tr, plus, minus = now if tr is None else [a + (b - a) / 14 for a, b in zip((tr, plus, minus), now)]
        if plus + minus:
            dx = 100 * abs(plus - minus) / (plus + minus)
            adx = dx if adx is None else adx + (dx - adx) / 14
    assert regime_history.wilder_adx(df) == pytest.approx(adx, abs=0.2)
