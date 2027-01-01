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
    assert manager.check_now() == [] and manager.get_alerts()[0]["delivery"] == "retrying"
    monkeypatch.setattr(requests, "post", ok)
    manager.check_now()
    assert len(phone) == 1 and not manager.get_alerts()[0]["active"]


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


@pytest.mark.parametrize("kind,threshold", [("ABOVE", 0), ("RSI_OVERSOLD", 500), ("price_above", 5)])
def test_impossible_alerts_are_refused(manager, kind, threshold):
    with pytest.raises(ValueError):
        manager.add_alert("RELIANCE", kind, threshold)


def test_same_alert_twice_is_refused_and_long_note_is_cut(manager):
    manager.add_alert("RELIANCE", "ABOVE", 200, note="x" * 9000)
    with pytest.raises(ValueError, match="already exists"):
        manager.add_alert("reliance", "ABOVE", 200)
    assert len(manager.get_alerts()[0]["note"]) == pam.MAX_NOTE


@pytest.mark.parametrize("switched_on,delivery", [(True, "not_set_up"), (False, "off")])
def test_unsent_alert_stays_visible_and_says_so(manager, monkeypatch, tmp_path, switched_on, delivery):
    from config.settings import settings
    monkeypatch.setattr(settings, "TELEGRAM_BOT_TOKEN", "")
    monkeypatch.setattr(ds, "_PREFS_FILE", tmp_path / "prefs.json")
    ds.NotificationPrefs.load().set("price_alert", switched_on)
    manager.add_alert("RELIANCE", "ABOVE", 100)
    manager.check_now()
    row = manager.get_alerts()[0]
    assert (row["active"], row["delivery"], row["fired_value"]) == (False, delivery, 101.0)


def test_percent_alert_made_without_a_price_takes_the_first_one(phone, manager):
    manager.price = 0.0
    manager._last_price = lambda s: 0.0
    manager.add_alert("RELIANCE", "PCT_CHANGE", 2)
    manager.price = 100.0
    manager.check_now()
    assert manager.get_alerts()[0]["ref_price"] == 100.0 and not phone
    manager.price = 103.0
    manager.check_now()
    assert len(phone) == 1


def test_old_alerts_expire_and_never_fire(phone, manager):
    manager.add_alert("RELIANCE", "ABOVE", 100)
    manager._alerts[0].created_at = "2020-01-01 10:00 IST"
    assert manager.check_now() == [] and manager.get_alerts()[0]["expired"] and not phone


def test_damaged_alert_file_is_kept(manager):
    pam.ALERTS_FILE.write_text("{broken")
    assert pam.PriceAlertManager().get_alerts() == []
    assert pam.ALERTS_FILE.with_name("alerts.json.bad").read_text() == "{broken"


@pytest.mark.parametrize("symbol,value,text", [("NIFTY50", 24000, "24,000.00"), ("USDINR", 83.2525, "₹83.2525"),
                                               ("SBIN", 800, "₹800.00")])
def test_values_are_shown_in_the_right_unit(symbol, value, text):
    assert pam.format_value(symbol, value) == text


def test_daily_rsi_moves_with_the_live_price(monkeypatch):
    days = pd.date_range(end=datetime.now(IST).date(), periods=60, freq="D", tz=IST).tz_convert("UTC")
    closes = [100 + (i % 3) for i in range(60)]                     # last bar is today's, still forming
    m = pam.PriceAlertManager.__new__(pam.PriceAlertManager)
    m._dm = type("D", (), {"get_ohlcv": lambda *a, **k: pd.DataFrame({"close": closes}, index=days)})()
    monkeypatch.setattr(price_store, "get", lambda s, fallback=True: 110.0)
    high = m._get_rsi("RELIANCE")
    monkeypatch.setattr(price_store, "get", lambda s, fallback=True: 90.0)
    assert high > 65 and m._get_rsi("RELIANCE") < 35


def test_pause_and_edit(phone, manager):
    aid = manager.add_alert("RELIANCE", "ABOVE", 100)
    manager.update_alert(aid, paused=True)
    assert manager.check_now() == [] and not phone
    manager.update_alert(aid, threshold=200, note="new", paused=False)
    assert manager.check_now() == []
    manager.price = 201.0
    assert len(manager.check_now()) == 1 and len(phone) == 1
    with pytest.raises(ValueError):
        manager.update_alert(aid, threshold=300)          # already triggered


def test_day_change_uses_the_previous_close(phone, manager):
    manager._prev_close = lambda s: 0.0
    manager.add_alert("RELIANCE", "DAY_CHANGE", 3)
    assert manager.check_now() == [] and manager.get_alerts()[0]["waiting"]
    manager._prev_close = lambda s: 100.0
    assert manager.check_now() == []                      # 1% so far
    manager.price = 96.0
    assert len(manager.check_now()) == 1
    with pytest.raises(ValueError, match="NSE and MCX"):
        manager.add_alert("BTC", "DAY_CHANGE", 3)


def test_page_sends_alert_types_the_server_accepts():
    import re
    from pathlib import Path
    page = Path("web/templates/alerts.html").read_text(encoding="utf-8")
    options = re.search(r'id="a-type".*?</select>', page, re.S).group(0)
    assert set(re.findall(r'value="(\w+)"', options)) == set(pam.ALERT_TYPES)


@pytest.mark.parametrize("enabled", [True, False])
def test_signal_switch_covers_nsp_and_tradingview(monkeypatch, tmp_path, enabled):
    from src.alerts.telegram_sender import TelegramSender
    from src.integrations.tradingview import send_with_retry
    from src.nsp.nsp_signal_engine import NSPSignalEngine
    monkeypatch.setattr(ds, "_PREFS_FILE", tmp_path / "prefs.json")
    ds.NotificationPrefs.load().set("signal_alert", enabled)
    monkeypatch.setenv("NSP_ALERTS", "1")
    sent = []
    monkeypatch.setattr(TelegramSender, "is_configured", True, raising=False)
    monkeypatch.setattr(TelegramSender, "send_message", lambda self, text, *a, **k: sent.append(text) or True)
    monkeypatch.setattr(TelegramSender, "send_once", lambda self, key, ttl, text: sent.append(text) or True)
    engine = NSPSignalEngine.__new__(NSPSignalEngine)
    engine.telegram = TelegramSender()
    engine._alert("nsp", "k")
    send_with_retry("tv")
    assert len(sent) == (2 if enabled else 0)


def test_every_model_signal_says_it_is_unproven():
    from src.alerts.signal_formatter import UNPROVEN, format_signal_telegram
    from src.alerts.telegram_sender import _enrich_if_signal
    text = format_signal_telegram("SBIN", {"bias": "BUY", "price": 800.0, "confidence": 0.7})
    assert text.startswith(UNPROVEN) and _enrich_if_signal(text) == text


def test_opt_in_summary_signals_carry_the_warning_and_no_made_up_confidence(monkeypatch):
    from src.alerts import daily_summary
    from src.alerts.signal_formatter import UNPROVEN

    monkeypatch.setenv("SUMMARY_SIGNALS", "1")
    row = {"symbol": "SBIN", "bias": "STRONG BUY", "conf": 0.78, "score": 4, "price": 800.0, "chg_pct": 1.0,
           "rsi": 60.0, "adx": 25.0, "sl": 780.0, "target": 840.0}
    for name, value in (("_scan_signals", [row]), ("_portfolio_summary", {}), ("_accuracy_stats", {}),
                        ("_fetch_fii_dii", {}), ("_fetch_regime", "BULL_TREND")):
        if hasattr(daily_summary, name):
            monkeypatch.setattr(daily_summary, name, lambda v=value: v)
    text = daily_summary.build_summary()
    assert UNPROVEN in text and "Reading up" in text
    assert "Long:" not in text and "78%" not in text
