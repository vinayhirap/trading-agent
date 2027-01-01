"""The dip rule: decided on a close, filled at the next open, stopped out first, judged against a control."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import dip_rule as dip


def history(tail_open, tail_low, tail_close):
    """220 rising days, two sharp down days, then the days given."""
    close = list(np.linspace(100, 300, 220)) + [290, 280] + tail_close
    open_ = close[:222] + tail_open
    low = [c - 1 for c in close[:222]] + tail_low
    return pd.DataFrame({"date": pd.date_range("2020-01-01", periods=len(close), freq="B"), "open": open_,
                         "high": [max(a, b) + 1 for a, b in zip(open_, close)], "low": low, "close": close,
                         "volume": 1_000_000.0})


def test_buys_the_next_open_and_sells_the_open_after_the_bounce():
    trades = dip.dips(history([281, 300, 305], [278, 299, 304], [299, 304, 306]))
    date, net = trades[0]
    # signal on the first sharp fall (row 220), bought at the next open (280), sold at the open after the bounce (300)
    assert date == pd.date_range("2020-01-01", periods=225, freq="B")[221]
    assert 0.055 < net < (300 - 280) / 280          # charges and slippage come out


def test_the_stop_limits_the_loss():
    net = dip.dips(history([281, 279], [250, 249], [255, 252]))[0][1]
    assert -0.075 < net < -0.06


def test_no_trade_without_an_uptrend():
    falling = history([281], [278], [285])
    for column in ("open", "close"):
        falling.loc[:219, column] = np.linspace(600, 300, 220)
    assert dip.dips(falling) == []


@pytest.mark.parametrize("rule_return,base_return,passed", [(0.01, 0.005, True), (0.01, 0.02, False), (-0.01, -0.02, False)])
def test_passing_needs_profit_and_an_edge_over_any_day(rule_return, base_return, passed):
    days = pd.date_range("2020-01-01", periods=200, freq="B")
    out = dip.verdict([(d, rule_return) for d in days], [(d, base_return) for d in days])
    assert out["pass"] is passed
