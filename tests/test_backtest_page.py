"""The backtest engine behind the Backtest page."""
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.backtesting.backtest_engine import BacktestEngine


def candles(close, start="2023-01-02", tz="UTC"):
    i = pd.date_range(start, periods=len(close), freq="B", tz=tz)
    c = np.asarray(close, float)
    return pd.DataFrame({"open": c, "high": c * 1.01, "low": c * 0.99, "close": c, "volume": 1e6}, index=i)


def wavy(n=500):
    return 200 + 30 * np.sin(np.arange(n) / 15) + np.arange(n) * 0.2


def run(df, start=None, end=None, **kw):
    start = start or df.index[0].date()
    return BacktestEngine(**kw).run("X", start, end or df.index[-1].date(), df=df, verbose=False)


@pytest.mark.parametrize("kw", [{"risk_per_trade": 1.0}, {"risk_per_trade": 0}, {"initial_capital": -5},
                                {"initial_capital": float("nan")}])
def test_unsafe_settings_are_refused(kw):
    with pytest.raises(ValueError):
        BacktestEngine(**kw)


def test_reversed_dates_and_dollar_markets_are_refused():
    with pytest.raises(ValueError, match="before the end"):
        BacktestEngine().run("X", date(2025, 2, 1), date(2025, 1, 1))
    with pytest.raises(ValueError, match="US dollars"):
        BacktestEngine().run("BTC", date(2024, 1, 1), date(2025, 1, 1))


def test_buy_and_hold_covers_the_same_days_and_pays_costs():
    df = candles(np.r_[np.linspace(100, 200, 50), np.full(350, 200.0)])
    r = run(df)
    assert -2 < r.benchmark_return < 0          # flat once trading can start, less costs
    assert r.benchmark.index[0] == r.equity_curve.index[0]


def test_history_before_the_start_warms_up_so_the_whole_range_is_tested():
    df = candles(wavy())
    r = run(df, start=df.index[200].date())
    assert r.equity_curve.index[0].date() == df.index[200].date()


def test_later_candles_do_not_change_earlier_trades():
    df = candles(wavy())
    cut = df.index[350].date()
    short, long = run(df.iloc[:351]), run(df)
    done = lambda r: [(t.entry_date, t.exit_date, t.entry_price, t.exit_price)
                      for t in r.trades if t.exit_date < cut]
    assert done(long) and done(short) == done(long)


def test_indian_dates_are_not_a_day_early():
    ist = candles(wavy(120), tz="Asia/Kolkata")
    stored = ist.tz_convert("UTC")
    assert BacktestEngine._ist_dates(stored).index[0].date() == ist.index[0].date()


def test_old_date_range_asks_for_history_back_to_its_start(monkeypatch):
    import src.data.manager as manager
    asked = {}

    def fake(self, symbol, interval, days_back=365, **kw):
        asked["days"] = days_back
        return candles(wavy(60))

    monkeypatch.setattr(manager.DataManager, "__init__", lambda self: None)
    monkeypatch.setattr(manager.DataManager, "get_ohlcv", fake)
    BacktestEngine()._load_data("X", date(2020, 1, 1), date(2020, 12, 31))
    assert asked["days"] > (date.today() - date(2020, 1, 1)).days


def test_page_offers_only_supported_symbols():
    page = Path("web/templates/backtest.html").read_text(encoding="utf-8")
    assert '"BTC"' not in page and '"GOLD"' not in page
