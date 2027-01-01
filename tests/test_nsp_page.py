"""NSP page bugs found 31 Dec 2026."""
from datetime import datetime, timedelta

import pandas as pd
import pytest

from src.data.models import Interval
from src.nsp import nsp_manager as m
from src.nsp import nsp_status
from src.nsp.nsp_signal_engine import IST, NSPSignalEngine, _SymbolState


@pytest.fixture(autouse=True)
def files(tmp_path, monkeypatch):
    monkeypatch.setattr(m, "WATCHLIST_PATH", tmp_path / "w.json")
    monkeypatch.setattr(nsp_status, "STATUS_PATH", tmp_path / "s.json")


def test_stops_keep_paise():
    s = lambda v: pd.Series([v] * 10)
    off = "is_choppy is_flat choppy_gate_b choppy_gate_s allow_b allow_s bb_sq open_blk not_compressed in_sess"
    ind = dict(close=s(150.4), high=s(150.6), low=s(150.2), atr14=s(.3), atr5=s(.3), buy_sc=s(90.),
               sell_sc=s(10.), adx=s(30.), min_conf=s(70.), **{k: s(False) for k in off.split()})
    ctx = NSPSignalEngine.__new__(NSPSignalEngine)._eval_last_bar(ind, _SymbolState())[2]
    assert ctx["b_sl"] == 150.1 and ctx["b_t1"] == 150.76


def test_fallback_includes_today_and_never_prices_mcx_from_yahoo():
    seen = []

    class Adapter:
        def _yf_fallback_ohlcv(self, symbol, interval, start, end):
            seen.append((symbol, end))
            return pd.DataFrame()

    engine = NSPSignalEngine.__new__(NSPSignalEngine)
    engine.adapter, engine._yahoo = Adapter(), set()
    engine._guard_fallback()
    end = datetime(2026, 12, 31, 11, tzinfo=IST)
    engine.adapter._yf_fallback_ohlcv("GOLD", Interval.M5, end, end)
    engine.adapter._yf_fallback_ohlcv("TCS", Interval.M5, end, end)
    assert seen == [("TCS", end + timedelta(days=1))]


def test_history_is_kept_once_per_candle():
    manager = m.NSPWatchlistManager()
    for bar in ("a", "a", "b"):
        manager.update_last_signal("NIFTY50", "BUY", {"bar": bar})
    assert [h["bar"] for h in manager.get("NIFTY50").history] == ["b", "a"]


def test_damaged_watchlist_is_kept(tmp_path):
    (tmp_path / "w.json").write_text("{broken")
    m.NSPWatchlistManager()
    assert (tmp_path / "w.damaged.json").read_text() == "{broken"


def test_engine_shows_as_running_only_after_a_heartbeat():
    assert not nsp_status.read()["running"]
    nsp_status.beat()
    nsp_status.note("TCS", "No signal")
    assert nsp_status.read()["running"] and nsp_status.read()["symbols"]["TCS"]["text"] == "No signal"


def test_replay_matches_the_backtest_on_the_last_candle():
    import numpy as np
    from src.backtesting.nsp_backtest import signals
    days = pd.bdate_range("2026-12-01", periods=4, tz=IST)
    index = pd.DatetimeIndex([d + pd.Timedelta(hours=9, minutes=15 + 5 * i) for d in days for i in range(75)])
    rng = np.random.default_rng(3)
    close = 1000 + np.cumsum(rng.normal(0.4, 2.5, len(index)))
    opens = np.r_[close[0], close[:-1]]
    df = pd.DataFrame({"open": opens, "high": np.maximum(opens, close) + 1, "low": np.minimum(opens, close) - 1,
                       "close": close, "volume": rng.integers(100, 1000, len(index)).astype(float)}, index=index)
    found = signals(df)
    assert found, "the fixture must produce signals"
    at, side = found[-1][0], found[-1][1]
    buy, sell, _, _ = NSPSignalEngine.__new__(NSPSignalEngine)._replay(df.iloc[:at + 1], None)
    assert (buy, sell) == (side == "BUY", side == "SELL")


def test_switching_nsp_on_starts_the_engine(monkeypatch):
    from src.nsp import nsp_runner
    calls = []
    monkeypatch.setattr(nsp_runner, "start", lambda: calls.append(1))
    manager = m.NSPWatchlistManager()
    manager.set_global(False)
    assert not calls
    manager.set_global(True)
    assert calls == [1]


def test_no_second_engine_while_one_is_beating():
    from src.nsp import nsp_runner
    nsp_status.beat()
    assert nsp_runner.start() is False


def test_dashboard_engine_never_logs_in_again(monkeypatch):
    from src.nsp.nsp_runner import DashboardEngine
    from src.streaming.angel_one_ticker import angel_one_ticker
    monkeypatch.setattr(angel_one_ticker, "_smart_api", None, raising=False)
    engine = DashboardEngine()
    engine.adapter.connect = lambda: pytest.fail("second Angel One login")
    assert engine.connect() and engine._login_day is None


def test_preview_records_no_signal(monkeypatch):
    engine = NSPSignalEngine.__new__(NSPSignalEngine)
    engine._yahoo = set()
    index = pd.date_range("2026-12-31 09:15", periods=60, freq="5min", tz=IST)
    engine._fetch_ohlcv = lambda *a: pd.DataFrame({"close": 1.0}, index=index)
    engine._replay = lambda *a: (True, False, {"buy_sc": 90, "sell_sc": 5}, 70)
    assert engine.preview("NIFTY50")
    assert m.nsp_manager.get("NIFTY50").last_signal is None
    assert nsp_status.read()["symbols"]["NIFTY50"]["text"].startswith("Preview only")


def test_outcome_follows_the_backtest_exit_rules():
    from src.nsp.nsp_outcome import outcome
    index = pd.date_range("2026-12-31 10:00", periods=3, freq="5min", tz=IST)
    df = pd.DataFrame({"open": [100, 100, 101.], "high": [101, 101, 103.], "low": [99, 99.5, 100.],
                       "close": [100, 100.5, 102.]}, index=index)
    signal = {"kind": "BUY", "bar": index[0].isoformat(), "b_sl": 99.0, "b_t1": 102.0}
    assert outcome(signal, df) == {"result": "T1", "r": 2.0}
    assert outcome({**signal, "b_t1": 110.0}, df) is None          # still open
    assert outcome({**signal, "b_sl": 99.6}, df)["result"] == "Stop"


def test_outcome_is_saved_with_the_signal():
    manager = m.NSPWatchlistManager()
    manager.update_last_signal("NIFTY50", "BUY", {"bar": "a"})
    manager.set_outcomes("NIFTY50", {"a": {"result": "T1", "r": 1.2}})
    assert m.NSPWatchlistManager().get("NIFTY50").history[0]["outcome"]["result"] == "T1"


def test_preview_is_redone_once_angel_one_logs_in(monkeypatch):
    from src.nsp import nsp_runner
    from src.streaming.angel_one_ticker import angel_one_ticker
    monkeypatch.setattr(angel_one_ticker, "_auth_token", None, raising=False)
    before = nsp_runner._preview_key("NIFTY50")
    monkeypatch.setattr(angel_one_ticker, "_auth_token", "x", raising=False)
    assert nsp_runner._preview_key("NIFTY50") != before


def test_dashboard_engine_retries_angel_one_before_settling_for_yahoo(monkeypatch):
    from src.nsp import nsp_runner
    from src.data import angel_candles
    monkeypatch.setattr(angel_candles, "_wait_turn", lambda: None)
    monkeypatch.setattr(nsp_runner.time, "sleep", lambda s: None)
    calls = []

    def fetch(self, symbol, interval, bars):
        calls.append(symbol)
        if len(calls) == 1:              # refused once
            self._yahoo.add(symbol)
        return pd.DataFrame()

    monkeypatch.setattr(NSPSignalEngine, "_fetch_ohlcv", fetch)
    engine = nsp_runner.DashboardEngine.__new__(nsp_runner.DashboardEngine)
    engine._yahoo, engine._login_day = set(), "today"
    engine._fetch_ohlcv("BANKNIFTY", Interval.M5, 200)
    assert len(calls) == 2 and not engine._yahoo
