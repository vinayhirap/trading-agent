import numpy as np
import pandas as pd

from src.research import factors


def market(n=900, shares=30, seed=1):
    days = pd.bdate_range("2020-01-01", periods=n)
    r = np.random.default_rng(seed).normal(0.0005, 0.02, (n, shares))
    close = pd.DataFrame(100 * np.exp(r.cumsum(0)), index=days, columns=range(shares))
    return {"open": close.shift().fillna(100), "low": close * 0.99, "close": close}


def quiet_market(n=900, shares=30):
    """Prices wobble around 100 without drifting; each share has its own size of wobble."""
    days = pd.bdate_range("2020-01-01", periods=n)
    wobble = np.where(np.arange(n)[:, None] % 2, 1.0, -1.0) * np.linspace(0.0005, 0.002, shares)
    close = pd.DataFrame(100 * (1 + wobble), index=days, columns=range(shares))
    return {"open": close.shift().fillna(100), "low": close * 0.995, "close": close}


def run(bars, sizing="limits", rule="low_vol"):
    days = bars["close"].index
    members = {d: list(bars["close"].columns) for d in factors.quarter_ends(days)}
    return factors.backtest(rule, sizing, bars, factors.measures(bars["close"]), members, 25000)


def test_later_prices_cannot_change_earlier_results():
    bars = market()
    cut = {k: v.iloc[:600] for k, v in bars.items()}
    for rule in factors.RULES:
        full, _, _ = run(bars, rule=rule)
        short, _, _ = run(cut, rule=rule)
        pd.testing.assert_series_equal(full.iloc[:520], short.iloc[:520])


def test_limits_keep_most_money_out_and_charges_are_paid():
    bars = market()
    _, _, invested = run(bars, "limits")
    _, _, full = run(bars, "full")
    assert invested < 0.5 < full
    flat = quiet_market()
    equity, trades, _ = run(flat, "full")
    assert equity.iloc[-1] < 25000          # prices go nowhere: charges and slippage show


def test_stop_sells_at_the_stop_or_the_gap():
    bars = quiet_market()
    day = bars["close"].index[500]
    for k in bars:
        bars[k].loc[day:] = bars[k].loc[day:] * 0.5
    _, trades, _ = run(bars, "full")
    assert [t for t in trades if t["reason"] == "stop" and t["pnl"] < 0]
