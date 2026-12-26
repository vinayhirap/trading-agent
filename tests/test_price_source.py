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
