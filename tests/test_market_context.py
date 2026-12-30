"""Today page market context. NSE is faked: no network."""
import csv
from datetime import datetime

import pytest

from scripts import context_log
from src.research import market_context as mc

PAYLOAD = {"timestamp": "30-Dec-2026 09:31", "data": [
    {"index": "NIFTY 50", "last": 25079, "previousClose": 25000, "percentChange": 0.32,
     "advances": "30", "declines": "19", "unchanged": "1"},
    {"index": "NIFTY 500", "last": 23000, "advances": "300", "declines": "190", "unchanged": "10"},
    {"index": "INDIA VIX", "last": 15.87, "percentChange": -2.0},
    {"index": "NIFTY IT", "key": "SECTORAL INDICES", "percentChange": -0.5},
    {"index": "NIFTY BANK", "key": "SECTORAL INDICES", "percentChange": 0.8},
]}
NOW = datetime(2026, 12, 30, 9, 31, tzinfo=mc.IST)


def test_parse_and_expected_move():
    d = mc.parse(PAYLOAD)
    assert d["move"] == {"points": 250, "low": 24750, "high": 25250}
    assert d["breadth"]["NIFTY 500"] == {"advances": 300, "declines": 190, "unchanged": 10}
    assert [s["name"] for s in d["sectors"]] == ["NIFTY BANK", "NIFTY IT"]


def test_a_reply_without_nifty_is_an_error():
    with pytest.raises(ValueError):
        mc.parse({"data": []})


def test_missing_vix_gives_no_move():
    d = mc.parse({"data": [PAYLOAD["data"][0]]})
    assert d["move"] is None and d["vix"]["last"] is None and d["sectors"] == []


def test_failed_fetch_shows_no_figures(monkeypatch):
    def fail():
        raise ValueError("NSE returned 403")
    monkeypatch.setattr(mc, "fetch", fail)
    monkeypatch.setattr(mc, "latest_flows", lambda: None)
    mc._cache.update(at=0.0, data=None)
    out = mc.context()
    assert out["error"] and "nifty" not in out
    mc._cache.update(at=0.0, data=None)


def test_logger_saves_once_a_day(tmp_path):
    for _ in range(2):
        assert context_log.run(tmp_path, NOW, fetch=lambda: mc.parse(PAYLOAD)) == 0
    rows = list(csv.DictReader((tmp_path / "breadth.csv").open()))
    assert len(rows) == 1 and rows[0]["advances_500"] == "300" and rows[0]["vix"] == "15.87"


def test_logger_ignores_a_late_run(tmp_path):
    assert context_log.run(tmp_path, NOW.replace(hour=11), fetch=None) == 0
    assert not list(tmp_path.iterdir())
