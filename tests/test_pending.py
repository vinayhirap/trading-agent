"""R2, scoring of logged readings and growth columns. No network."""
from datetime import date

import pandas as pd

from scripts import rule_lab_stocks, score_readings, screener
from src.backtesting.nsp_backtest import IST


def _day(d, bars):
    index = pd.date_range(f"{d} 09:15", periods=len(bars), freq="5min", tz=IST)
    return pd.DataFrame(bars, columns=["open", "high", "low", "close"], index=index).assign(volume=1)


def test_share_breakout_buys_the_break_and_stops_out():
    before = _day("2026-12-01", [(100, 101, 99, 100)] * 4)
    day = _day("2026-12-02", [(101.5, 103, 101.4, 102.8), (102.8, 103.1, 102.5, 102.9),
                              (102.9, 103.5, 102.8, 103.4), (103.4, 103.4, 101.0, 101.2)])
    got = rule_lab_stocks.trades(pd.concat([before, day]))
    assert len(got) == 1 and -0.012 < got[0][1] < -0.007
    assert rule_lab_stocks.trades(day) == []          # no previous day to compare with


def test_oi_rules_are_scored_against_the_close():
    rows = [{"time": "2026-12-01T09:30:05", "expiry": expiry, "spot": 24010, "atm": 24000, "strike": k,
             "call_oi": 500, "put_oi": 100, "call_ltp": 60, "put_ltp": 50}
            for expiry in ("03-Dec-2026", "10-Dec-2026") for k in (23900, 24000, 24100)]
    got = score_readings.score_oi(pd.DataFrame(rows), {date(2026, 12, 1): 23950.0})
    assert got["R31"] == got["R45"] == got["R58"] == (1, 1, 0)        # more call OI, and it fell
    assert got["Straddle: close within range"] == (1, 1, 0)


def test_breadth_is_counted_from_the_morning_level():
    rows = pd.DataFrame([{"date": "2026-12-01", "nifty": 100, "advances_500": 300, "declines_500": 100},
                         {"date": "2026-12-02", "nifty": 100, "advances_500": 100, "declines_500": 300}])
    closes = {date(2026, 12, 1): 101, date(2026, 12, 2): 99}
    assert score_readings.score_breadth(rows, closes) == (1, 1, 2, 1)


def test_growth_needs_four_years_and_pledge_is_shown_as_typed(tmp_path, monkeypatch):
    statement = pd.DataFrame([[800.0, 400, 200, 100]], index=["Total Revenue"])
    assert round(screener.growth_3y(statement, "Total Revenue"), 6) == 1.0
    assert screener.growth_3y(statement.iloc[:, :3], "Total Revenue") is None
    f = tmp_path / "pledge.csv"
    f.write_text("symbol,pledge_pct,as_of\ntcs,0,Sep 2026\n")
    monkeypatch.setattr(screener, "PLEDGE_FILE", f)
    assert screener.extras("TCS", {}, screener.pledges())[-1]["value"] == "0% (Sep 2026)"


def test_failed_shares_are_retried_once(monkeypatch, capsys, tmp_path):
    asked = []

    def candles(symbol, days):
        asked.append(symbol)
        return None if symbol == "LT" and asked.count("LT") == 1 else pd.DataFrame()

    monkeypatch.setattr(rule_lab_stocks, "candles", candles)
    monkeypatch.setattr(rule_lab_stocks, "trades", lambda df: [])
    monkeypatch.setattr(rule_lab_stocks.time_module, "sleep", lambda s: None)
    monkeypatch.setattr(rule_lab_stocks, "ROOT", tmp_path)
    monkeypatch.setattr("sys.argv", ["x"])
    (tmp_path / "data").mkdir()
    rule_lab_stocks.main()
    assert asked.count("LT") == 2 and "R2: FAIL" in capsys.readouterr().out
