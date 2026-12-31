"""The 5-minute download must survive Angel One's rate limit. No network."""
import pandas as pd
import pytest

from scripts import nsp_backtest
from src.data.adapters import angel_one_adapter


def _adapter(refusals):
    class Adapter:
        calls = 0

        def connect(self):
            return True

        def fetch_ohlcv(self, symbol, interval, start, end):
            type(self).calls += 1
            if type(self).calls % (refusals + 1):
                return pd.DataFrame()                      # refused
            days = pd.date_range(start, end, freq="D")
            return pd.DataFrame({"close": 1.0}, index=days)

    return Adapter


@pytest.fixture
def waits(monkeypatch):
    seen = []
    monkeypatch.setattr(nsp_backtest.time, "sleep", seen.append)
    return seen


def test_five_refusals_in_a_row_are_waited_out(monkeypatch, waits):
    monkeypatch.setattr(angel_one_adapter, "AngelOneAdapter", _adapter(5))
    candles = nsp_backtest.download("NIFTY50", 120)
    assert (candles.index[-1] - candles.index[0]).days >= 118


def test_requests_are_spaced_out(monkeypatch, waits):
    monkeypatch.setattr(angel_one_adapter, "AngelOneAdapter", _adapter(0))
    nsp_backtest.download("NIFTY50", 180)
    assert waits.count(nsp_backtest.PAUSE) >= 2
