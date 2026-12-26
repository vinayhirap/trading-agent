from datetime import date, datetime

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("ephem")
from src.astro import backtest, engine  # noqa: E402
from src.astro.web import sessions  # noqa: E402


def test_known_sky():
    assert engine.features(date(2024, 4, 8))["tithi"] == 30          # solar eclipse: new moon
    assert engine.features(date(2024, 4, 10))["mercury_retro"]
    assert engine.features(date(2024, 1, 12))["sun_sign"] == "Dhanu"
    assert engine.features(date(2024, 1, 17))["sun_sign"] == "Makara"  # Makar Sankranti passed


def test_rahu_kaal_monday_is_second_eighth():
    h = engine.day_hours(date(2024, 4, 8))
    start, end = h["rahu_kaal"]
    assert start > h["sunrise"] and 80 < (end - start).seconds / 60 < 100
    assert h["horas"][0]["lord"] == "Moon"


def test_sessions_skip_closed_days():
    days = sessions(datetime(2026, 12, 24, 16, 0), 3)
    assert days[0] == date(2026, 12, 28)


def test_reading_never_sees_prices():
    idx = pd.bdate_range("2024-01-01", periods=30)
    a = pd.DataFrame({"open": 100.0, "close": np.arange(30) + 100.0}, index=idx)
    b = a.assign(close=a["close"][::-1].to_numpy())
    assert backtest.build(a)["score"].equals(backtest.build(b)["score"])


def test_costs_reduce_returns():
    flat = np.zeros(252)
    every_other = np.arange(252) % 2 == 0
    assert backtest.long_flat(flat, every_other)["cagr"] < -20
    assert backtest.long_flat(flat, np.ones(252, bool))["cagr"] < 0


def test_walk_forward_trains_only_on_earlier_years():
    from src.astro import ml

    class Spy:
        def fit(self, x, y):
            self.last = x.max()

        def predict(self, x):
            assert x.min() > self.last
            return np.ones(len(x), bool)

    years = np.repeat(np.arange(2000, 2008), 5)
    hit, base, days = ml.walk_forward(Spy(), years.reshape(-1, 1), np.ones(40, bool), years)
    assert (hit, base, days) == (100.0, 100.0, 20)
