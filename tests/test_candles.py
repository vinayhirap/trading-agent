"""Candle loading and the routes that must not block the price stream. No network."""
import inspect

import pandas as pd
import pytest

import web.candles as candles
import web.main as main


@pytest.fixture(autouse=True)
def empty_cache():
    candles._cache.clear()


def frame(times):
    index = pd.DatetimeIndex(pd.to_datetime(times, utc=True))
    return pd.DataFrame({"open": 10.0, "high": 12.0, "low": 9.0, "close": 11.0, "volume": 5.0}, index=index)


def test_daily_candles_keep_the_indian_date(monkeypatch):
    # midnight IST is the previous day in UTC
    monkeypatch.setattr(candles, "_angel", lambda *a: frame(["2026-12-23 18:30"]))
    out = candles.load("RELIANCE", "1d")
    assert out["source"] == "Angel One" and out["candles"][0]["time"] == "2026-12-24"


def test_weekly_is_built_from_days_and_dated_monday(monkeypatch):
    monkeypatch.setattr(candles, "_angel", lambda *a: frame(["2026-12-21", "2026-12-22", "2026-12-24"]))
    rows = candles.load("TCS", "1wk")["candles"]
    assert [(r["time"], r["volume"]) for r in rows] == [("2026-12-21", 15.0)]


def test_mcx_never_falls_back_to_dollar_prices(monkeypatch):
    def no_broker(*a):
        raise RuntimeError("Angel One is not logged in")
    monkeypatch.setattr(candles, "_angel", no_broker)
    monkeypatch.setattr(candles, "_yahoo", lambda *a: pytest.fail("used Yahoo for MCX"))
    assert not candles.load("GOLD", "1d")["ok"]
    monkeypatch.setattr(candles, "_yahoo", lambda *a: frame(["2026-12-24"]))
    assert candles.load("SBIN", "1d")["source"].startswith("Yahoo")


def test_unknown_symbol_or_interval_is_refused():
    assert not candles.load("../etc", "1d")["ok"]
    assert not candles.load("TCS", "2m")["ok"]


def test_routes_that_call_the_internet_run_off_the_event_loop():
    for route in (main.api_news, main.api_fii_dii, main.api_events, main.api_regime, main.api_candles):
        assert not inspect.iscoroutinefunction(route), route.__name__
