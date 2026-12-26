"""Swing rule and holdings review. Synthetic prices only."""
import numpy as np
import pandas as pd
import pytest

from scripts._data import daily
from src.portfolio.review import review
from src.strategy.swing import backtest, judge, signals


def walk(seed, drift=0.0006, n=900):
    r = np.random.default_rng(seed)
    idx = pd.bdate_range("2022-01-03", periods=n)
    c = 500 * np.exp(np.cumsum(r.normal(drift, 0.016, n)))
    o = np.r_[c[0], c[:-1]] * np.exp(r.normal(0, 0.004, n))
    return pd.DataFrame({"open": o, "high": np.maximum(o, c) * 1.008, "low": np.minimum(o, c) * 0.992,
                         "close": c, "volume": 5_000_000.0}, index=idx)


MARKET = walk(1, 0.0004)["close"]
PRICES = {f"S{i}": walk(i + 10) for i in range(8)}


def test_signals_never_use_the_future():
    df = PRICES["S0"]
    full = signals(df, MARKET)
    for t in range(250, 900, 37):
        part = signals(df.iloc[: t + 1], MARKET.iloc[: t + 1]).iloc[-1]
        assert part["entry"] == full["entry"].iloc[t] and part["exit"] == full["exit"].iloc[t]
        assert np.isclose(part["atr"], full["atr"].iloc[t])


def test_backtest_accounts_for_every_rupee():
    equity, trades = backtest(PRICES, MARKET, 25000)
    assert trades and (equity > 0).all()
    cut = 600      # a shorter run must produce the same history
    early, _ = backtest({s: d.iloc[:cut] for s, d in PRICES.items()}, MARKET.iloc[:cut], 25000)
    assert np.allclose(early, equity.iloc[:cut])


def test_flat_account_balances_to_trade_pnl():
    equity, trades = backtest(PRICES, MARKET, 25000)
    closed = 25000 + sum(t["pnl"] for t in trades)
    assert abs(equity.iloc[-1] - closed) < 25000 * 0.1     # difference is open positions only


def test_judge_fails_with_too_few_trades():
    equity, trades = backtest({"S0": PRICES["S0"]}, MARKET, 25000)
    result = judge(equity, MARKET, trades[:5])
    assert result["passed"] is False and "need 50" in result["reasons"][0]


def test_review_actions():
    idx = pd.bdate_range("2024-01-01", periods=300)
    flat = pd.Series(100.0, index=idx)
    up, down = pd.Series(np.linspace(100, 200, 300), index=idx), pd.Series(np.linspace(200, 100, 300), index=idx)
    act = lambda close, **kw: review("X", close, flat, **{"avg_price": 120, "weight": 0.1, "score": 9, **kw})["action"]
    assert act(up) == "ADD CANDIDATE"
    assert act(up, avg_price=500) == "HOLD"                 # never average down
    assert act(up, weight=0.4) == "TRIM REVIEW"
    assert act(down) == "HOLD, DO NOT ADD"
    assert act(down, score=2) == "EXIT REVIEW"
    assert act(down, score=None) == "HOLD, DO NOT ADD"      # missing data never forces a sale
    assert act(up.iloc[:100]) == "NO DATA"


@pytest.mark.parametrize("symbol,ticker", [("LT", "LT.NS"), ("ITC", "ITC.NS"), ("NIFTY50", "^NSEI")])
def test_scripts_download_the_exact_ticker(monkeypatch, symbol, ticker):
    asked = []

    class Fake:
        def __init__(self, name):
            asked.append(name)

        def history(self, **kw):
            idx = pd.date_range("2024-01-01", periods=3, tz="Asia/Kolkata")
            return pd.DataFrame({k: [1.0, 2.0, 3.0] for k in ("Open", "High", "Low", "Close", "Volume")}, index=idx)

    monkeypatch.setattr("scripts._data.yf.Ticker", Fake)
    df = daily(symbol, 800)
    assert asked == [ticker] and list(df["close"]) == [1.0, 2.0, 3.0]


def test_download_is_retried(monkeypatch):
    calls = []

    class Flaky:
        def __init__(self, name):
            pass

        def history(self, **kw):
            calls.append(1)
            if len(calls) == 1:
                raise TypeError("'NoneType' object is not subscriptable")
            idx = pd.date_range("2024-01-01", periods=2, tz="Asia/Kolkata")
            return pd.DataFrame({k: [1.0, 2.0] for k in ("Open", "High", "Low", "Close", "Volume")}, index=idx)

    monkeypatch.setattr("scripts._data.yf.Ticker", Flaky)
    monkeypatch.setattr("scripts._data.time.sleep", lambda s: None)
    assert len(daily("NIFTY50", 800)) == 2 and len(calls) == 2


def test_concentration_is_flagged_without_a_year_of_history():
    idx = pd.bdate_range("2026-01-01", periods=240)
    flat = pd.Series(100.0, index=idx)
    big = review("NEW", flat, flat, avg_price=80, weight=0.6)
    assert big["action"] == "TRIM REVIEW" and big["pnl_pct"] == 25.0 and "240 days" in big["why"] and "200-day average" in big["why"]
    assert review("NEW", flat, flat, avg_price=80, weight=0.1)["action"] == "NO DATA"


def test_only_members_are_bought():
    none = {s: pd.Series(False, index=MARKET.index) for s in PRICES}
    equity, trades = backtest(PRICES, MARKET, 25000, allowed=none)
    assert trades == [] and (equity == 25000).all()


def test_position_is_closed_when_trading_stops():
    _, normal = backtest(PRICES, MARKET, 25000)
    held = normal[0]
    cut = {s: (d.loc[:held["entry_date"]] if s == held["symbol"] else d) for s, d in PRICES.items()}
    _, trades = backtest(cut, MARKET, 25000)
    gone = [t for t in trades if t["symbol"] == held["symbol"] and t["entry_date"] == held["entry_date"]]
    assert gone and gone[0]["reason"] in ("stopped trading", "stop", "stop (gap)")


def test_universe_applies_from_the_day_after_it_is_decided():
    from scripts.swing_nse import prepare
    days = pd.bdate_range("2024-01-29", periods=5)
    store = pd.DataFrame({"sid": 1, "date": days, "symbol": "ABC", "open": 1.0, "high": 1.0,
                          "low": 1.0, "close": 1.0, "volume": 1.0})
    universe = pd.DataFrame({"as_of": [days[2]], "sid": [1]})
    _, allowed, names = prepare(store, universe, days)
    assert list(allowed[1]) == [False, False, False, True, True] and names[1] == "ABC"
