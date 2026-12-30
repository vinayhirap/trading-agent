from datetime import date

import numpy as np
import pandas as pd

from src.backtesting import universe_test as ut


def store(n=600):
    days = pd.date_range("2021-01-01", periods=n, freq="B")
    frames = []
    for sid in (1, 2):
        c = 200 + 25 * np.sin(np.arange(n) / (11 + sid)) + np.arange(n) * 0.1
        frames.append(pd.DataFrame({"date": days, "sid": sid, "symbol": f"S{sid}", "open": c,
                                    "high": c * 1.02, "low": c * 0.98, "close": c, "volume": 1e6}))
    return pd.concat(frames), days


def test_a_share_counts_only_after_the_list_that_named_it():
    prices, days = store()
    universe = pd.DataFrame({"as_of": [days[99], days[299]], "sid": [1, 2]})
    members = ut.member_days(universe, days)
    assert min(members[1]) == days[100].date() and max(members[1]) == days[299].date()
    assert min(members[2]) == days[300].date()


def test_no_trade_starts_outside_membership(monkeypatch):
    prices, days = store()
    universe = pd.DataFrame({"as_of": [days[299]], "sid": [1]})
    seen = []
    original = ut._rows
    monkeypatch.setattr(ut, "_rows", lambda r: seen.extend(t.entry_date for t in r.trades) or original(r))
    out = ut.evaluate(prices, universe, [("early", date(2021, 1, 1), days[299].date()),
                                        ("late", days[300].date(), days[-1].date())], seeds=1)
    assert out[0]["trades"] == 0 and out[0]["shares"] == 0
    assert out[1]["trades"] > 0 and len(seen) > out[1]["trades"]      # rule and random runs
    assert all(d > days[300].date() for d in seen)          # signalled inside, filled next open


def test_the_range_is_wide_when_one_month_carries_the_result():
    trades = pd.DataFrame({"month": ["a"] * 50 + ["b"] * 50, "net": [2.0] * 50 + [-1.0] * 50})
    low, high = ut.interval(trades)
    assert low < 0 < high
    assert not ut.summary("x", trades.assign(gross=0.0).to_dict("records"), [{"net": 0.0}], 1)["passed"]
