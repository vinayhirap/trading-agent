import pandas as pd
import pytest

from src.alerts import daily_summary
from src.analysis.regime_detector import HMMRegimeDetector, Regime, RuleBasedRegimeDetector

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
