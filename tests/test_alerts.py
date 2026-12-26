from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pandas as pd
import pytest
import requests

import src.alerts.daily_summary as ds
import src.alerts.market_alerts as ma
import src.alerts.price_alert_manager as pam
from src.alerts import dedupe
from src.alerts.telegram_sender import TelegramSender
from src.streaming.price_store import price_store

IST = ZoneInfo("Asia/Kolkata")


class Reply:
    def __init__(self, body):
        self.body = body

    def json(self):
        return self.body


@pytest.fixture
def phone(monkeypatch):
    """Messages that 'arrived', with a configured bot."""
    got = []
    monkeypatch.setattr(requests, "post", lambda url, data=None, **k: got.append(data["text"]) or Reply({"ok": True}))
    from config.settings import settings
    monkeypatch.setattr(settings, "TELEGRAM_BOT_TOKEN", "1:test")
    monkeypatch.setattr(settings, "TELEGRAM_CHAT_ID", "1")
    monkeypatch.setattr(ds, "_PREFS_FILE", dedupe.DB_PATH.with_name("prefs.json"))
    return got


@pytest.fixture
def manager(tmp_path, monkeypatch):
    monkeypatch.setattr(pam, "DATA_DIR", tmp_path)
    monkeypatch.setattr(pam, "ALERTS_FILE", tmp_path / "alerts.json")
    m = pam.PriceAlertManager()
    m.price = 101.0
    m._get_price = lambda s: m.price
    return m


def test_repeating_alert_fires_on_each_new_crossing_only(phone, manager, monkeypatch):
    monkeypatch.setattr(pam, "REPEAT_GAP", 0)
    manager.add_alert("RELIANCE", "ABOVE", 100, fire_once=False)
    for _ in range(5):
        manager.check_now()
    assert len(phone) == 1
    manager.price = 99
    manager.check_now()
    manager.price = 102
    manager.check_now()
    assert len(phone) == 2


def test_sent_state_survives_a_restart(phone, manager):
    manager.add_alert("RELIANCE", "ABOVE", 100, fire_once=False)
    manager.check_now()
    again = pam.PriceAlertManager()
    again._get_price = lambda s: 101.0
    again.check_now()
    assert len(phone) == 1


def test_undelivered_alert_is_kept_and_retried(phone, manager, monkeypatch):
    manager.add_alert("RELIANCE", "ABOVE", 100)
    ok = requests.post
    monkeypatch.setattr(requests, "post", lambda *a, **k: (_ for _ in ()).throw(requests.ConnectTimeout()))
    assert manager.check_now() == [] and manager.get_alerts()
    monkeypatch.setattr(requests, "post", ok)
    manager.check_now()
    assert len(phone) == 1 and not manager.get_alerts()


def test_timeout_after_sending_is_not_retried(phone, monkeypatch):
    calls = []
    def slow(*a, **k):
        calls.append(1)
        raise requests.ReadTimeout()
    monkeypatch.setattr(requests, "post", slow)
    s = TelegramSender()
    assert s.send_once("k", 60, "x")
    assert not s.send_once("k", 60, "x") and len(calls) == 1


def test_rate_limit_is_waited_out(phone, monkeypatch):
    replies = [{"ok": False, "parameters": {"retry_after": 2}}, {"ok": True}]
    monkeypatch.setattr(requests, "post", lambda *a, **k: Reply(replies.pop(0)))
    waited = []
    monkeypatch.setattr("src.alerts.telegram_sender.time.sleep", waited.append)
    assert TelegramSender().send_message("x") and waited == [2]


@pytest.mark.parametrize("age,open_,expected", [(10, True, 2500.0), (600, True, 0.0), (10, False, 0.0)])
def test_only_fresh_prices_in_market_hours(monkeypatch, age, open_, expected):
    import src.analysis.realtime_advisor as ra
    monkeypatch.setattr(ra, "market_open_for", lambda s: open_)
    monkeypatch.setattr(price_store, "age_seconds", lambda s: age)
    monkeypatch.setattr(price_store, "get", lambda s, fallback=True: 2500.0)
    assert pam.PriceAlertManager._get_price(None, "RELIANCE") == expected


def test_crypto_threshold_is_compared_in_rupees(monkeypatch):
    import src.analysis.realtime_advisor as ra
    monkeypatch.setattr(ra, "market_open_for", lambda s: True)
    monkeypatch.setattr(price_store, "age_seconds", lambda s: 5)
    monkeypatch.setattr(price_store, "get", lambda s, fallback=True: {"BTC": 100.0, "USDINR": 90.0}[s])
    assert pam.PriceAlertManager._get_price(None, "BTC") == 9000.0


def test_fii_alert_once_and_never_for_old_figures(phone):
    today = datetime.now(IST).date()
    for _ in range(3):
        ma.send_fii_dii_extreme_alert(-3000, 100, today.isoformat())
    ma.send_fii_dii_extreme_alert(-3000, 100, (today - timedelta(days=20)).isoformat())
    assert len(phone) == 1


def test_flapping_regime_is_reported_once_a_day(phone):
    for old, new in [("RANGING", "VOLATILE"), ("VOLATILE", "RANGING")] * 4:
        ma.send_regime_change_alert("NIFTY50", old, new, 0.6, 50)
    assert len(phone) == 2


def test_summary_once_a_day_and_without_untested_signals(phone, monkeypatch):
    monkeypatch.delenv("SUMMARY_SIGNALS", raising=False)
    monkeypatch.setattr(ds, "_is_holiday", lambda: False)
    monkeypatch.setattr(ds, "_fetch_price_change", lambda s: (0.0, 0.0))
    monkeypatch.setattr(ds, "_scan_signals", lambda: pytest.fail("must not scan"))
    monkeypatch.setattr(ds, "_fetch_fii_dii", lambda: {"fii": 0, "dii": 0})
    monkeypatch.setattr(ds, "_fetch_regime", lambda: "UNKNOWN")
    monkeypatch.setattr(ds, "_portfolio_summary", lambda: {"cash": 100.0, "total_value": 900.0})
    monkeypatch.setattr(ds, "_accuracy_stats", lambda: {})
    ds.send_daily_summary()
    ds.send_daily_summary()
    assert len(phone) == 1
    assert "SIGNALS" not in phone[0] and "900" in phone[0] and "No figure for today: NIFTY50" in phone[0]


def test_summary_window():
    at = lambda h, m: datetime(2026, 12, 28, h, m, tzinfo=IST)
    assert not ds.summary_due(at(15, 30)) and ds.summary_due(at(15, 35))
    assert ds.summary_due(at(17, 0)) and not ds.summary_due(at(20, 0))


def test_index_figures_must_be_todays():
    today = datetime.now(IST).date()
    assert ds._is_current("NIFTY50", today)
    assert not ds._is_current("NIFTY50", today - timedelta(days=1))
    assert ds._is_current("BTC", today - timedelta(days=1))


def test_stop_hit_sends_one_note(phone, tmp_path, monkeypatch):
    import src.execution.paper_broker as pb
    from src.risk.models import OrderSide, OrderStatus, TradeOrder
    monkeypatch.setattr(pb.PaperBroker, "LOG_PATH", tmp_path / "p.json")
    class Now:                                   # run the thread inline
        def __init__(self, target, args, **k): self.run = lambda: target(*args)
        def start(self): self.run()
    monkeypatch.setattr(pb.threading, "Thread", Now)
    broker = pb.PaperBroker(25000)
    broker.execute(TradeOrder(order_id="a", symbol="AAA", created_at=datetime.now(timezone.utc),
                              side=OrderSide.BUY, quantity=5, entry_price=100, stop_loss=95,
                              target_price=0, status=OrderStatus.APPROVED, confidence=0), 100)
    broker.check_exits({"AAA": 90})
    broker.check_exits({"AAA": 90})
    assert len(phone) == 1 and "stop-loss" in phone[0]


@pytest.mark.parametrize("failures,delivered,tries", [(1, True, 2), (9, False, 3)])
def test_tradingview_message_is_retried(phone, monkeypatch, failures, delivered, tries):
    from src.integrations import tradingview
    calls = []
    def post(url, data=None, **k):
        calls.append(1)
        if len(calls) <= failures:
            raise requests.ConnectTimeout()
        return Reply({"ok": True})
    monkeypatch.setattr(requests, "post", post)
    monkeypatch.setattr(tradingview.time, "sleep", lambda s: None)
    assert tradingview.send_with_retry("x") is delivered and len(calls) == tries


def test_today_page_is_in_the_menu():
    from pathlib import Path
    assert '"/static/today/index.html"' in Path("web/templates/base.html").read_text(encoding="utf-8")
