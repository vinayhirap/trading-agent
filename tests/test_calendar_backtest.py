from datetime import date, datetime

import numpy as np
import pandas as pd

from src.backtesting.nsp_backtest import prepare, signals, simulate
from src.fotrading.fo_models import LOT_SIZES
from src.fotrading.option_chain import OptionChainFetcher
from src.utils.market_hours import IST, market_hours


def at(*a):
    return datetime(*a, tzinfo=IST)


def test_holidays():
    assert not market_hours.is_nse_tradeable(at(2027, 1, 26, 11, 0))
    assert not market_hours.is_nse_tradeable(at(2026, 11, 10, 11, 0))
    assert market_hours.is_nse_tradeable(at(2026, 10, 19, 11, 0))      # was wrongly closed
    assert market_hours.is_mcx_tradeable(at(2027, 3, 10, 18, 0))
    assert not market_hours.is_mcx_tradeable(at(2027, 3, 10, 11, 0))
    assert not market_hours.is_mcx_tradeable(at(2027, 3, 26, 18, 0))
    assert not market_hours.is_mcx_tradeable(at(2027, 1, 1, 18, 0))


def test_expiry_moves_off_holidays_and_lots():
    chain = OptionChainFetcher.__new__(OptionChainFetcher)
    assert chain._nearest_expiry("BANKNIFTY", date(2027, 1, 4)) == date(2027, 1, 25)
    assert chain._nearest_expiry("BANKNIFTY", date(2027, 1, 26)) == date(2027, 2, 23)
    assert chain._nearest_expiry("NIFTY", date(2027, 4, 14)) == date(2027, 4, 20)
    assert (LOT_SIZES["HDFCBANK"], LOT_SIZES["TCS"], LOT_SIZES["SENSEX"]) == (750, 250, 25)


def candles(days=20, volume=True, seed=1):
    rng, idx = np.random.default_rng(seed), []
    for d in pd.bdate_range("2026-02-02", periods=days):
        idx += list(pd.date_range(f"{d.date()} 09:15", periods=75, freq="5min", tz=IST))
    c = 24000 + np.cumsum(rng.normal(0, 18, len(idx)))
    o = np.r_[c[0], c[:-1]]
    return pd.DataFrame(dict(open=o, high=np.maximum(o, c) + rng.uniform(1, 12, len(c)),
                             low=np.minimum(o, c) - rng.uniform(1, 12, len(c)), close=c,
                             volume=rng.integers(500, 5000, len(c)) if volume else 0),
                        index=pd.DatetimeIndex(idx))


def test_zero_volume_index_still_signals():
    assert signals(prepare(candles(volume=False)))


def test_signals_do_not_look_ahead():
    df = prepare(candles())
    cut = 900
    assert signals(df.iloc[:cut]) == [s for s in signals(df) if s[0] < cut]


def test_simulation_fills_next_open_and_charges():
    df = prepare(candles())
    sigs = signals(df)
    res = simulate(df, sigs, 25_000, scale=0.01)
    assert res["trades"] > 0
    signal_times = {df.index[s[0]] for s in sigs}
    for t in res["trade_list"]:
        i = df.index.get_loc(t["entry_time"])
        assert df.index[i - 1] in signal_times
        assert t["entry_time"].date() == t["exit_time"].date()
        assert t["charges"] > 0
    assert abs(sum(t["net"] for t in res["trade_list"]) - res["net_pnl_rs"]) < 0.01


def test_signal_flip_fills_next_open(monkeypatch):
    from src.backtesting.backtest_engine import BacktestEngine
    idx = pd.date_range("2026-01-01", periods=70, freq="D", tz="UTC")
    df = pd.DataFrame(dict(open=100.0, high=101.0, low=99.0, close=100.0, volume=1), index=idx)
    df.iloc[61, df.columns.get_loc("open")] = 100.5
    feat = pd.DataFrame({"atr_14": 5.0, "i": range(70)}, index=idx)
    engine = BacktestEngine(initial_capital=25_000, use_trailing=False)
    monkeypatch.setattr(engine, "_signal", lambda f: ("BUY", 0.7) if f["i"] == 55 else
                        ("SELL", 0.7) if f["i"] == 60 else ("HOLD", 0.4))
    trades, equity, _ = engine._simulate("X", df, feat)
    assert trades[0].exit_date == idx[61].date()
    assert trades[0].exit_price == round(100.5 * (1 - 0.0005), 2)      # open, less slippage
    assert equity.iloc[-1] < 25_000 + trades[0].gross_pnl
