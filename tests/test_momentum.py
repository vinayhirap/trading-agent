"""Monthly momentum rule. Synthetic prices only."""
import numpy as np
import pandas as pd

from src.strategy.momentum import HOLD, backtest, scores

IDX = pd.bdate_range("2021-01-01", periods=800)


def frame(seed, drift):
    r = np.random.default_rng(seed)
    c = 100 * np.exp(np.cumsum(r.normal(drift, 0.015, 800)))
    o = np.r_[c[0], c[:-1]]
    return pd.DataFrame({"open": o, "high": np.maximum(o, c) * 1.01, "low": np.minimum(o, c) * 0.99,
                         "close": c, "volume": 1e6}, index=IDX)


PRICES = {i: frame(i, 0.001 - i * 0.0002) for i in range(10)}
UP = pd.Series(np.linspace(100, 300, 800), index=IDX)
MEMBERS = {d: list(PRICES) for d in IDX[::21]}


def open_positions(trades, day):
    return sum(t["entry_date"] <= day < t["exit_date"] for t in trades)


def test_score_skips_the_latest_month_and_never_looks_ahead():
    close = PRICES[0]["close"]
    full = scores(close)
    jumped = close.copy()
    jumped.iloc[-10:] *= 3
    assert scores(jumped).iloc[-1] == full.iloc[-1]
    assert np.isclose(scores(close.iloc[:500]).iloc[-1], full.iloc[499])


def test_history_does_not_change_when_more_data_arrives():
    full, _ = backtest(PRICES, UP, 25000, MEMBERS)
    early, _ = backtest({s: d.iloc[:600] for s, d in PRICES.items()}, UP.iloc[:600], 25000, MEMBERS)
    assert np.allclose(early, full.iloc[:600])


def test_limits_on_positions_and_money():
    for sizing in ("rules", "full"):
        equity, trades = backtest(PRICES, UP, 25000, MEMBERS, sizing)
        assert trades and (equity > 0).all()
        assert max(open_positions(trades, d) for d in IDX[::5]) <= HOLD


def test_cash_when_market_is_weak_or_share_not_a_member():
    down = pd.Series(np.linspace(300, 100, 800), index=IDX)
    for index, members in ((down, MEMBERS), (UP, {d: [] for d in MEMBERS})):
        equity, trades = backtest(PRICES, index, 25000, members)
        assert trades == [] and (equity == 25000).all()
