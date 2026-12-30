import numpy as np
import pytest

import src.analysis.learning_engine_v2 as le
from src.analysis import realtime_advisor as ra
from src.features.model_features import FEATURE_SCHEMA, build_model_features
from src.analysis.learning_engine_v2 import price_to_record
from tests.test_safety import walk


def test_fresh_price_close_to_the_candles_is_recorded():
    assert price_to_record(101.0, 5, 100.0, "index") == 101.0


def test_old_or_untimed_price_is_not_recorded():
    assert price_to_record(101.0, 900, 100.0, "index") is None
    assert price_to_record(101.0, None, 100.0, "index") is None


def test_price_far_from_the_last_close_is_not_recorded():
    assert price_to_record(28284.0, 5, 31776.0, "index") is None


@pytest.mark.parametrize("age, expected", [(1, 1), (900, 0)])
def test_advisor_records_only_a_fresh_price(monkeypatch, age, expected):
    class Always:
        def predict_proba(self, X):
            return np.tile([0.55, 0.45], (len(X), 1))

    saved, advisor, candles = [], ra.realtime_advisor, walk(400, 4)
    live = float(candles["close"].iloc[-2]) * 1.01
    monkeypatch.setattr(le, "LearningEngineV2", lambda: type("L", (), {
        "record": lambda s, **k: saved.append(k), "check_and_resolve_all": lambda s: None})())
    monkeypatch.setattr(ra, "market_open_for", lambda s: True)
    monkeypatch.setattr(ra.price_store, "get", lambda s, fallback=True: live)
    monkeypatch.setattr(ra.price_store, "age_seconds", lambda s: age)
    monkeypatch.setattr(advisor, "_last_recorded_bias", {}, raising=False)
    monkeypatch.setattr(advisor, "_get_live_candles", lambda s: (candles, "test"))
    cols = list(build_model_features(walk(), market_df=walk(seed=2)).columns)
    monkeypatch.setattr(advisor, "_models", {"equity": {"buy_model": Always(), "threshold": 0.4,
                        "feature_cols": cols, "feature_schema": FEATURE_SCHEMA}})
    advisor._compute_advice("RELIANCE")
    assert len(saved) == expected
    assert all(k["entry_price"] == round(live, 2) for k in saved)
