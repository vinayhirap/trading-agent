"""MCX signals use rupee candles or none. No network."""
import numpy as np
import pandas as pd
import pytest

import src.data.angel_candles as angel_candles
from src.analysis.realtime_advisor import realtime_advisor as advisor
from src.streaming.price_store import price_store


@pytest.fixture(autouse=True)
def quiet(monkeypatch):
    monkeypatch.setattr(advisor, "_bar_cache", {})
    monkeypatch.setattr(advisor, "_models", {})
    monkeypatch.setattr(advisor._dm, "get_ohlcv", lambda *a, **k: pytest.fail("used Yahoo dollar candles for MCX"))
    monkeypatch.setattr(price_store, "get", lambda *a, **k: 125_000.0)


def falling(bars):
    close = 125_000 * np.linspace(1.3, 1.0, bars)
    index = pd.date_range(end="2026-12-24", periods=bars, freq="D", tz="UTC")
    return pd.DataFrame({"open": close, "high": close * 1.005, "low": close * .995, "close": close, "volume": 1000.0}, index=index)


def test_no_angel_means_no_mcx_signal(monkeypatch):
    def fail(*a):
        raise RuntimeError("Angel One is not logged in")
    monkeypatch.setattr(angel_candles, "fetch", fail)
    assert advisor._compute_advice("GOLD") is None


def test_too_little_contract_history_means_no_signal(monkeypatch):
    monkeypatch.setattr(angel_candles, "fetch", lambda *a: falling(40))
    assert advisor._compute_advice("GOLD") is None


def test_rupee_candles_give_a_signal_in_rupees(monkeypatch):
    monkeypatch.setattr(angel_candles, "fetch", lambda *a: falling(200))
    advice = advisor._compute_advice("GOLD")
    assert advice.price == 125_000 and advice.rsi < 40
    assert not advice.stop_loss or abs(advice.stop_loss / advice.price - 1) < 0.2


def test_a_price_in_another_unit_is_not_pasted_on():
    df = falling(30)
    assert advisor._with_live_price(df, 2600.0)["close"].iloc[-1] == df["close"].iloc[-1]
    assert advisor._with_live_price(df, 126_000.0)["close"].iloc[-1] == 126_000.0
