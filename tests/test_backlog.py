"""Journal notes, rule lab and screen extras. No network."""
import numpy as np
import pandas as pd
import pytest

from scripts import rule_lab, rule_lab_daily, screener
from src.backtesting import intraday_rules as rules
from src.backtesting.nsp_backtest import IST, simulate
from src.research import journal_notes


def _candles(days=8, seed=1):
    index = pd.DatetimeIndex([t for d in pd.bdate_range("2026-11-02", periods=days)
                              for t in pd.date_range(f"{d.date()} 09:15", periods=75, freq="5min", tz=IST)])
    rng = np.random.default_rng(seed)
    close = 24000 * np.exp(np.cumsum(rng.normal(0, 0.0015, len(index))))
    open_ = np.r_[24000, close[:-1]]
    return pd.DataFrame({"open": open_, "close": close, "high": np.maximum(open_, close) * 1.0006,
                         "low": np.minimum(open_, close) * 0.9994, "volume": 1}, index=index)


@pytest.mark.parametrize("name", list(rules.RULES))
def test_no_rule_looks_ahead(name):
    full = _candles(20)
    cut = 75 * 13 + 40
    whole = [s for s in rules.RULES[name](full)[0] if s[0] < cut]
    assert rules.RULES[name](full.iloc[:cut])[0] == whole


def test_rules_run_through_the_simulator():
    out = rule_lab.test(_candles(30))
    assert set(out) == set(rules.RULES) and out["R1"]["trades"] > 0 and "FAIL" in out["R1"]["verdict"]


def test_rule_exit_leaves_at_the_next_open():
    df = _candles(1)
    df[["open", "high", "low", "close"]] = 100.0
    result = simulate(df, [(1, "BUY", 90.0, 200.0)], 25_000, exits={3: "BUY"})
    assert [t["reason"] for t in result["trade_list"]] == ["RULE_EXIT"]
    assert result["trade_list"][0]["exit_time"] == df.index[4]


def test_daily_rule_stops_out_after_costs():
    n = 90
    df = pd.DataFrame({"date": pd.bdate_range("2026-01-01", periods=n), "open": 100.0, "high": 101.0,
                       "low": 99.0, "close": 100.0, "volume": 1e6, "deliv_pct": 60.0})
    df.loc[70, ["high", "close"]] = [104.0, 103.0]
    df.loc[72:, ["open", "high", "low", "close"]] = 95.0
    got = rule_lab_daily.trades(df, "S2")
    assert len(got) == 1 and got[0][1] < 0
    assert rule_lab_daily.trades(df.assign(deliv_pct=30.0), "S2") == []


class _Book:
    positions = {"ITC": {"entry_price": 400.0}}
    closed_trades = [{"symbol": "TCS", "date": "2026-12-30", "quantity": 1, "entry_price": 3000.0,
                      "exit_price": 3100.0, "pnl": 90.0}]


def test_journal_notes_group_results(tmp_path, monkeypatch):
    monkeypatch.setattr(journal_notes, "FILE", tmp_path / "notes.json")
    trade = _Book.closed_trades[0]
    journal_notes.save({"kind": "plan", "key": journal_notes.plan_key("TCS", 3000), "setup": "breakout"})
    journal_notes.save({"kind": "review", "key": journal_notes.review_key(trade), "followed": "no"})
    view = journal_notes.view(_Book())
    assert view["by_setup"][0] == {"name": "breakout", "trades": 1, "net": 90.0, "expectancy": 90.0, "win_rate": 100}
    assert view["by_followed"][0]["name"] == "no" and view["open"][0]["symbol"] == "ITC"
    with pytest.raises(ValueError):
        journal_notes.save({"kind": "other", "key": "x"})


def test_a_damaged_notes_file_is_not_overwritten(tmp_path, monkeypatch):
    monkeypatch.setattr(journal_notes, "FILE", tmp_path / "notes.json")
    journal_notes.FILE.write_text("{broken")
    with pytest.raises(ValueError):
        journal_notes.save({"kind": "plan", "key": "A|1.00"})
    assert journal_notes.FILE.read_text() == "{broken"


def test_screen_extras_skip_lenders_and_missing_data():
    info = {"marketCap": 1000, "operatingCashflow": 100, "interest_cover": 4}
    assert [x["value"] for x in screener.extras("TCS", info)] == ["10x", "4.0x", "", "", ""]
    assert [x["value"] for x in screener.extras("SBIN", info)] == ["", "", "", "", ""]
    assert [x["value"] for x in screener.extras("TCS", {})] == ["", "", "", "", ""]
