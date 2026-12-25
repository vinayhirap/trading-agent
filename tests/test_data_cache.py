import numpy as np
import pandas as pd

from src.data.manager import DataManager
from src.data.models import Interval


class _Store:
    def __init__(self, days):
        idx = pd.date_range(end=pd.Timestamp.now("UTC"), periods=days, freq="D")
        self.df = pd.DataFrame(np.ones((days, 5)), index=idx,
                               columns=["open", "high", "low", "close", "volume"])

    def load(self, *args):
        return self.df

    def save(self, *args):
        pass


class _Feed:
    calls = 0

    def fetch_ohlcv(self, *args):
        self.calls += 1
        return pd.DataFrame()


def _manager(cached_days):
    dm = DataManager.__new__(DataManager)
    dm.store, dm.yf = _Store(cached_days), _Feed()
    return dm


def test_short_cache_is_refetched():
    dm = _manager(30)
    dm.get_ohlcv("X", Interval.D1, days_back=2000)
    assert dm.yf.calls == 1


def test_long_enough_cache_is_used():
    dm = _manager(400)
    assert len(dm.get_ohlcv("X", Interval.D1, days_back=365)) == 400
    assert dm.yf.calls == 0
