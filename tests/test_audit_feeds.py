"""Quote times on Yahoo prices, and the pause between broker logins."""
from datetime import datetime, timedelta, timezone

import pandas as pd

from src.streaming import angel_one_ticker as ticker_module
from src.streaming.price_store import PriceStore


def yahoo(monkeypatch, minutes_ago):
    index = pd.DatetimeIndex([datetime.now(timezone.utc) - timedelta(minutes=minutes_ago)])

    class Ticker:
        def __init__(self, symbol):
            self.fast_info = type("F", (), {"last_price": 800.0})()

        def history(self, **kwargs):
            return pd.DataFrame({"Close": [800.0]}, index=index)

    monkeypatch.setattr("yfinance.Ticker", Ticker)


def test_a_delayed_yahoo_price_is_not_counted_as_fresh(monkeypatch):
    yahoo(monkeypatch, minutes_ago=20)
    store = PriceStore()
    store.warm_up(["SBIN"])
    assert store.age_seconds("SBIN") > 18 * 60


def test_a_current_yahoo_price_is_fresh(monkeypatch):
    yahoo(monkeypatch, minutes_ago=1)
    store = PriceStore()
    assert store.get("SBIN") == 800.0
    assert store.age_seconds("SBIN") < 90


def test_a_closed_socket_waits_before_logging_in_again(monkeypatch):
    t = ticker_module.AngelOneTicker()
    waits, logins = [], []

    def login():
        logins.append(1)
        if len(logins) == 2:
            t._running = False
        return True

    monkeypatch.setattr(t, "_authenticate", login)
    monkeypatch.setattr(t, "_start_websocket", lambda: None)      # closed without an error
    monkeypatch.setattr(ticker_module.time, "sleep", waits.append)
    t._running = True
    t._run_loop()
    assert waits and waits[0] >= t.RECONNECT_DELAY
