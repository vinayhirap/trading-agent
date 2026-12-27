import numpy as np
import pandas as pd

from src.research import factors


def market(n=900, shares=30, seed=1):
    days = pd.bdate_range("2020-01-01", periods=n)
    r = np.random.default_rng(seed).normal(0.0005, 0.02, (n, shares))
    close = pd.DataFrame(100 * np.exp(r.cumsum(0)), index=days, columns=range(shares))
    return {"open": close.shift().fillna(100), "low": close * 0.99, "close": close}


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
    flat = {k: v * 0 + 100 for k, v in bars.items()}
    flat["low"] = flat["low"] * 0.999
    equity, _, _ = run(flat, "full")
    assert equity.iloc[-1] < 25000


def test_stop_sells_at_the_stop_or_the_gap():
    bars = market()
    for k in bars:
        bars[k] = bars[k] * 0 + 100
    day = bars["close"].index[500]
    for k in bars:
        bars[k].loc[day:] = 50.0
    _, trades, _ = run(bars, "full")
    assert [t for t in trades if t["reason"] == "stop" and t["pnl"] < 0]
