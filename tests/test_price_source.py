from datetime import datetime, timedelta, timezone

import web.main as main
from src.analysis.realtime_advisor import market_open_for
from src.streaming.price_store import price_store
from src.utils.market_hours import market_hours


def test_delayed_feed_cannot_overwrite_a_fresh_angel_price():
    price_store.update("TESTSYM", 100.0, source="angel")
    price_store.update("TESTSYM", 90.0)
    assert price_store.get("TESTSYM", fallback=False) == 100.0 and price_store.source("TESTSYM") == "angel"
    price_store._timestamps["TESTSYM"] = datetime.now(timezone.utc) - timedelta(seconds=61)
    price_store.update("TESTSYM", 90.0)
    assert price_store.get("TESTSYM", fallback=False) == 90.0 and price_store.source("TESTSYM") == "other"


def test_paper_buy_price_must_come_from_angel(monkeypatch):
    monkeypatch.setattr(market_hours, "is_nse_tradeable", lambda dt=None: True)
    for name in ("_prices", "_timestamps", "_sources", "_history"):      # leave the shared store as found
        monkeypatch.setattr(price_store, name, {})
    price_store.update("TCS", 100.0)
    assert main.live_price("TCS") is None
    price_store.update("TCS", 101.0, source="angel")
    assert main.live_price("TCS") == 101.0


def test_closed_markets_record_nothing(monkeypatch):
    monkeypatch.setattr(market_hours, "is_nse_tradeable", lambda dt=None: False)
    monkeypatch.setattr(market_hours, "is_mcx_tradeable", lambda dt=None: False)
    assert not market_open_for("RELIANCE") and not market_open_for("GOLD")
    assert market_open_for("BTC")


def test_same_token_number_on_two_exchanges_stays_separate(monkeypatch):
    from src.streaming.angel_one_ticker import AngelOneTicker, token_map
    for name in ("_prices", "_timestamps", "_sources", "_history"):
        monkeypatch.setattr(price_store, name, {})
    ticker = AngelOneTicker()
    ticker._token_to_symbol = token_map({"USDINR": ("CDS", "1518"), "PENNY": ("NSE", "1518")})
    ticker._on_tick(None, {"token": "1518", "exchange_type": 1, "last_traded_price": 199})
    ticker._on_tick(None, {"token": "1518", "exchange_type": 13, "last_traded_price": 953300000})
    assert price_store.get("PENNY", fallback=False) == 1.99
    assert price_store.get("USDINR", fallback=False) == 95.33


def test_impossible_exchange_rate_is_ignored(monkeypatch):
    for name in ("_prices", "_timestamps", "_sources", "_history"):
        monkeypatch.setattr(price_store, name, {})
    price_store.update("USDINR", 95.33)
    price_store.update("USDINR", 1.99, source="angel")
    assert price_store.get("USDINR", fallback=False) == 95.33


def test_a_delayed_yahoo_bar_is_not_fresh():
    from datetime import datetime, timedelta, timezone
    import pandas as pd
    from src.streaming.price_store import PriceStore
    store = PriceStore()
    bar = pd.Timestamp.now(tz="UTC") - pd.Timedelta(minutes=15)
    store.update("SBIN", 800.0, as_of=store._quote_time("SBIN", bar))
    assert store.age_seconds("SBIN") > 800 and store.is_stale("SBIN")
    store._yfinance_fallback = lambda s: 800.0               # the same number, no quote time
    store.get("SBIN")
    assert store.is_stale("SBIN")
    assert store._quote_time("USDINR", bar) is None           # a shut currency market keeps its rate
    store.update("SBIN", 801.0, as_of=datetime.now(timezone.utc) + timedelta(hours=1))
    assert 0 <= store.age_seconds("SBIN") < 5
