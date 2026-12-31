import json
import sys

import pandas as pd

from scripts import compare_data, swing_audit, swing_nse
from src.data import angel_history


def frame(closes):
    days = pd.bdate_range("2026-01-01", periods=len(closes))
    return pd.DataFrame({"open": closes, "high": closes, "low": closes, "close": closes, "volume": 1.0}, index=days)


def test_a_trade_across_an_unadjusted_bonus_is_flagged():
    df = frame([100.0, 101.0, 102.0, 68.0, 69.0, 70.0])
    days = df.index
    assert list(swing_audit.jump_days(df)) == [days[3]]
    trades = [{"symbol": 1, "entry_date": days[1], "exit_date": days[3], "pnl": -30.0, "reason": "stop (gap)"},
              {"symbol": 1, "entry_date": days[4], "exit_date": days[5], "pnl": 1.0, "reason": "stop"}]
    table = swing_audit.flag(trades, {1: df}, {1: "ABC"}, set())
    assert table["jump_while_held"].tolist() == [str(days[3].date()), ""]
    assert table["jump_before_entry"].tolist() == ["", str(days[3].date())]


def test_price_check_retries_a_refused_share(tmp_path, monkeypatch):
    calls = []

    class Adapter:
        _smart_api = None
        def connect(self):
            return True

    def fetch(api, exchange, token, days):
        calls.append(token)
        if len(calls) == 1:
            raise RuntimeError("refused")
        return frame([1.0, 2.0])

    monkeypatch.setattr(compare_data, "AngelOneAdapter", Adapter)
    monkeypatch.setattr(compare_data, "OUT", tmp_path)
    monkeypatch.setattr(compare_data, "RETRY_WAIT", 0)
    monkeypatch.setattr(compare_data, "dividends", lambda s: None)
    monkeypatch.setattr(compare_data, "quiet", lambda: None)
    monkeypatch.setattr(compare_data, "daily", lambda s, d: frame([1.0, 2.0]))
    monkeypatch.setattr(compare_data.ah, "download_master", lambda: [])
    monkeypatch.setattr(compare_data.ah, "find_token", lambda m, s: ("NSE", s))
    monkeypatch.setattr(compare_data.ah, "wrong_tokens", lambda m, t: {})
    monkeypatch.setattr(compare_data.ah, "fetch_daily", fetch)
    monkeypatch.setattr(sys, "argv", ["compare", "--symbols", "ITC"])
    compare_data.main()
    assert len(calls) == 2
    assert json.loads((tmp_path / "comparison.json").read_text())["symbols"]["ITC"]["verdict"] == "MATCH"


def test_a_dividend_day_is_excused_only_when_the_gap_is_that_size():
    angel = frame([100.0] * 10)
    yahoo = angel.copy()
    yahoo.iloc[:4] *= 0.96                              # adjusted for a Rs 4 dividend on day 5
    paid = pd.Series([4.0], index=[angel.index[4]])
    assert angel_history.compare(angel, yahoo)["days_differing"] == 1
    fine = angel_history.compare(angel, yahoo, paid)
    assert (fine["days_differing"], fine["dividend_days"], fine["verdict"]) == (0, 1, "MATCH")
    yahoo.iloc[:4] *= 0.90                              # a much bigger gap on the same day is a wrong price
    assert angel_history.compare(angel, yahoo, paid)["days_differing"] == 1


def test_doubtful_shares_follow_renames():
    store = pd.DataFrame({"symbol": ["OLDNAME", "NEWNAME", "OTHER"], "sid": [1, 1, 2]})
    actions = pd.DataFrame({"symbol": ["OLDNAME", "OTHER"], "status": ["unreadable", "applied"]})
    found = swing_nse.doubtful_names(store, actions, {1: "NEWNAME", 2: "OTHER"})
    assert found == swing_nse.DOUBTFUL | {"NEWNAME"}
