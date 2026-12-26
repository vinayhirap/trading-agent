"""Currency prices: liquid monthly contract, and impossible rates never reach the screen."""
from datetime import datetime, timedelta

import pytest

from src.streaming.mcx_token_manager import COMMODITY_CONFIG, _find_near_month
from src.streaming.price_store import PriceStore


def future(symbol, token, days):
    return dict(exch_seg="CDS", instrumenttype="FUTCUR", name="USDINR", symbol=symbol, token=token,
                expiry=(datetime.now() + timedelta(days=days)).strftime("%d%b%Y").upper())


def test_monthly_currency_future_beats_a_nearer_weekly():
    rows = [future("USDINR27101FUT", "weekly", 6), future("USDINR27JANFUT", "monthly", 30)]
    assert _find_near_month(rows, "USDINR", COMMODITY_CONFIG["USDINR"])["token"] == "monthly"
    only_weekly = _find_near_month(rows[:1], "USDINR", COMMODITY_CONFIG["USDINR"])
    assert only_weekly["token"] == "weekly"


@pytest.mark.parametrize("bad", [1.99, 9532750.0])
def test_impossible_exchange_rate_is_ignored(bad):
    store = PriceStore()
    store.update("USDINR", bad)
    assert not store.get("USDINR", fallback=False)
    store.update("USDINR", 95.33)
    store.update("USDINR", bad)
    assert store.get("USDINR", fallback=False) == 95.33


def test_other_prices_are_not_filtered():
    store = PriceStore()
    store.update("RELIANCE", 1.99)
    assert store.get("RELIANCE", fallback=False) == 1.99


def test_nsp_page_does_not_promise_alerts():
    from pathlib import Path
    page = Path("web/templates/nsp.html").read_text(encoding="utf-8")
    assert "Telegram alert fires on BUY or SELL signal" not in page
    assert "Signals go to your configured Telegram bot" not in page
