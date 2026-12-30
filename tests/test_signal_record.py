import json

import pandas as pd
import pytest

from src.analysis import learning_engine_v2 as L


class DM:
    """Ten daily closes: 100, 101 ... 109. A live price that must not be used."""
    def get_ohlcv(self, symbol, **kw):
        return pd.DataFrame({"close": range(100, 110)}, index=pd.bdate_range("2026-01-05", periods=10, tz="UTC"))

    def get_latest_price(self, symbol):
        return 500.0


@pytest.fixture
def le(tmp_path, monkeypatch):
    monkeypatch.setattr(L, "STORE_PATH", tmp_path / "v2.json")
    monkeypatch.setattr(L.LearningEngineV2, "resolve_in_background", lambda self: None, raising=False)
    return L.LearningEngineV2()


def add(le, price, n=1):
    for _ in range(n):
        le.record("X", "BUY", 0.6, entry_price=price)
    for p in le._db["predictions"]:
        p["timestamp"] = "2026-01-05T05:00:00+00:00"
    le._save()


def test_scored_at_the_fifth_close_not_todays_price(le):
    add(le, 100)
    le.check_and_resolve_all(DM())
    assert le._db["predictions"][0]["actual_return"] == 0.05


def test_price_in_another_currency_is_not_scored(le):
    add(le, 70000)
    assert le.check_and_resolve_all(DM()) == 0


def test_repeats_on_one_day_count_once(le):
    add(le, 100, n=3)
    le.check_and_resolve_all(DM())
    s = le.get_accuracy_stats()
    assert s["total"] == 1 and s["recorded"] == 1 and s["repeats"] == 2


def test_unreadable_store_is_kept(tmp_path, monkeypatch):
    path = tmp_path / "v2.json"
    path.write_text("{broken")
    monkeypatch.setattr(L, "STORE_PATH", path)
    L.LearningEngineV2().record("X", "BUY", 0.6)
    assert any(f.read_text() == "{broken" for f in tmp_path.iterdir())


def test_two_engines_do_not_overwrite_each_other(le):
    other = L.LearningEngineV2()
    le.record("A", "BUY", 0.6)
    other.record("B", "BUY", 0.6)
    assert len(json.loads(L.STORE_PATH.read_text())["predictions"]) == 2
