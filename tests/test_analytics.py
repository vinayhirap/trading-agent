import numpy as np
import pandas as pd

from src.analytics import rotation, stats, volatility


def bars(n=600, seed=1):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    open_ = np.r_[close[0], close[:-1]] * np.exp(rng.normal(0, 0.003, n))
    return pd.DataFrame({"open": open_, "close": close,
                         "high": np.maximum(open_, close) * 1.004, "low": np.minimum(open_, close) * 0.996},
                        index=pd.bdate_range("2023-01-02", periods=n))


def test_drawdown_and_sortino_by_hand():
    assert stats.max_drawdown([100, 120, 90, 130]) == 0.25
    r = [0.02, -0.01, 0.02, -0.01]
    assert np.isclose(stats.sortino(r), 0.005 / np.sqrt(0.00005) * np.sqrt(252))


def test_flat_returns_give_no_ratio():
    assert stats.sharpe([0.001] * 50) is None and stats.sortino([0.001] * 50) is None


def test_beta_of_twice_the_market():
    b = bars().close.pct_change().dropna()
    out = stats.alpha_beta(2 * b, b)
    assert np.isclose(out["beta"], 2) and np.isclose(out["alpha_annual"], 0, atol=1e-9)


def test_more_trials_lower_the_deflated_sharpe():
    r = np.random.default_rng(3).normal(0.001, 0.01, 500)
    assert stats.deflated_sharpe(r, 1) > stats.deflated_sharpe(r, 10) > stats.deflated_sharpe(r, 500)


def trades(n, pnl, start="2026-01-05"):
    days = pd.date_range(start, periods=n, freq="3D")
    return [{"pnl": pnl[i % len(pnl)], "date": str(d.date()), "opened_at": str(d.date()), "charges": 5,
             "risk_rs": 100} for i, d in enumerate(days)]


def test_scorecard_needs_enough_trades():
    card = stats.scorecard(trades(10, [200]), 25000)
    assert not card["passed"] and not card["checks"]["at least 50 closed trades"]


def test_scorecard_pass_and_luck():
    bench = pd.Series(100.0, index=pd.date_range("2026-01-01", periods=400))
    assert stats.scorecard(trades(60, [200, 150, -50]), 25000, bench)["passed"]
    noisy = stats.scorecard(trades(60, [1000, -490, -490]), 25000, bench)
    assert noisy["expectancy"] > 0 and not noisy["passed"]


def test_no_benchmark_cannot_pass():
    assert not stats.scorecard(trades(60, [200, 150, -50]), 25000)["passed"]


def test_portfolio_risk_reports_missing_symbols():
    closes = pd.DataFrame({"A": bars().close})
    out = stats.portfolio_risk({"A": 10000, "B": 5000}, closes)
    assert 0 < out["var95_rs"] <= out["es95_rs"] and out["missing"] == ["B"]


def test_volatility_estimators_are_sane():
    df = bars()
    for f in (volatility.close_to_close, volatility.parkinson, volatility.garman_klass, volatility.yang_zhang):
        assert 0.05 < f(df).dropna().median() < 0.4
    assert len(volatility.cones(df)) == 4


def test_rotation_does_not_look_ahead():
    closes = pd.DataFrame({"A": bars(seed=2).close, "B": bars(seed=3).close})
    bench = bars(seed=4).close
    full = rotation.indicators(closes, bench)
    part = rotation.indicators(closes.iloc[:450], bench.iloc[:450])
    for a, b in zip(full, part):
        pd.testing.assert_frame_equal(a.iloc[:450], b)
    assert set(rotation.forward_test(closes, bench).quadrant) == {*rotation.QUADRANTS, "all"}


def test_liquid_mask_uses_only_past_turnover():
    turnover = pd.DataFrame({"A": [10.0] * 100 + [1.0] * 100, "B": [5.0] * 200})
    mask = rotation.liquid_mask(turnover, top=1, window=20)
    assert mask.A.iloc[99] and not mask.B.iloc[99] and mask.B.iloc[199]
