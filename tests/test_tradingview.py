import json
from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.integrations import alerts as store
from src.integrations import forward
from src.integrations.tradingview import create_app

SECRET = "s" * 40
NOW = datetime(2026, 1, 5, 6, 0, tzinfo=timezone.utc)
LIMITS = forward.Limits(25000)


def body(**kw):
    d = {"secret": SECRET, "strategy": "s1", "action": "buy", "symbol": "ABC", "exchange": "NSE",
         "price": "100", "stop": 95, "sent": NOW.isoformat()}
    d.update(kw)
    return json.dumps(d).encode()


def bars(rows, start="2026-01-05", factor=None, series="EQ"):
    """rows of (open, high, low, close)"""
    df = pd.DataFrame(rows, columns=["open", "high", "low", "close"], dtype=float)
    df["date"] = pd.bdate_range(start, periods=len(rows))
    df["adj_factor"] = factor or 1.0
    df["series"], df["turnover"] = series, 1e9
    return df


def run(rows, extra=(), days=None, **kw):
    b = bars(rows, **kw)
    alerts = [store.parse(body(), SECRET, NOW), *extra]
    books = forward.replay(alerts, {"ABC": b}, list(days if days is not None else b["date"]), LIMITS)
    return books["s1"]


FLAT = (100, 101, 99, 100)


@pytest.mark.parametrize("change,status", [
    ({"secret": "x"}, 401), ({"action": "short"}, 400), ({"symbol": "../etc"}, 400),
    ({"strategy": "<b>"}, 400), ({"price": "nan"}, 400), ({"stop": -1}, 400),
    ({"sent": (NOW - timedelta(hours=1)).isoformat()}, 409), ({"sent": "yesterday"}, 400),
])
def test_bad_alerts_are_refused(change, status):
    with pytest.raises(store.Rejected) as e:
        store.parse(body(**change), SECRET, NOW)
    assert e.value.status == status


def test_tradingview_formats_parse_and_secret_is_dropped():
    a = store.parse(body(sent="2026-01-05T06:00:00Z", price="1234.5", stop=1200), SECRET, NOW)
    assert a["price"] == 1234.5 and a["day"] == "2026-01-05" and "secret" not in a
    exit_ = store.parse(body(action="sell", stop="REPLACE_WITH_STOP_PRICE"), SECRET, NOW)
    assert exit_["action"] == "exit" and exit_["stop"] is None


def test_entry_is_next_open_and_stop_wins_over_target():
    a = store.parse(body(target=110), SECRET, NOW)
    b = bars([FLAT, (102, 103, 101, 102), (102, 111, 94, 100)])
    t = forward.replay([a], {"ABC": b}, list(b["date"]), LIMITS)["s1"]["trades"][0]
    assert t["entry"] == pytest.approx(102 * 1.0005)
    assert t["why"] == "stop" and t["exit"] == pytest.approx(95 * 0.9995)
    assert t["net"] < (95 - 102) * t["qty"]


def test_gap_through_stop_fills_at_the_open():
    t = run([FLAT, FLAT, (90, 92, 88, 91)])["trades"][0]
    assert t["why"] == "gap below stop" and t["exit"] == pytest.approx(90 * 0.9995)


def test_size_keeps_the_loss_at_stop_inside_two_percent():
    t = run([FLAT, FLAT, (100, 100, 95, 96)])["trades"][0]
    assert -500 <= t["net"] < 0


def test_split_during_a_trade_is_not_a_crash():
    b = bars([FLAT, FLAT, (50, 50.5, 49.5, 50)])
    b["adj_factor"] = [0.5, 0.5, 1.0]
    t = forward.replay([store.parse(body(), SECRET, NOW)], {"ABC": b}, list(b["date"]), LIMITS)["s1"]["trades"][0]
    assert t["why"] == "open"


def test_exit_before_the_fill_is_not_scored():
    out = store.parse(body(action="exit"), SECRET, NOW)
    book = run([FLAT, FLAT], extra=[out])
    assert not book["trades"] and "before the fill" in book["skipped"][0][1]


def test_exit_alert_fills_at_the_following_open():
    later = NOW + timedelta(days=1)
    out = store.parse(body(action="exit", sent=later.isoformat()), SECRET, later)
    t = run([FLAT, FLAT, (104, 105, 103, 104)], extra=[out])["trades"][0]
    assert t["why"] == "exit alert" and t["exit"] == pytest.approx(104 * 0.9995)


def test_position_limit_and_pending():
    b = bars([FLAT, FLAT])
    alerts = [store.parse(body(symbol=s), SECRET, NOW) for s in "ABCD"]
    book = forward.replay(alerts, {s: b for s in "ABCD"}, list(b["date"]), LIMITS)["s1"]
    assert len(book["trades"]) <= 3 and book["skipped"]
    assert "waiting" in run([FLAT])["skipped"][0][1]


def test_stopped_trading_is_closed_not_left_open():
    days = pd.bdate_range("2026-01-05", periods=30)
    assert run([FLAT, FLAT], days=days)["trades"][0]["why"] == "stopped trading"


def test_verdict_needs_enough_trades():
    s = forward.summary(run([FLAT, FLAT, (100, 100, 90, 91)]), LIMITS.capital)
    assert s["closed"] == 1 and s["verdict"].startswith("NOT ENOUGH DATA")


def test_check_rejects_restricted_series_and_maps_tradingview_names():
    a = store.parse(body(), SECRET, NOW)
    c = forward.check_alert(a, bars([FLAT], series="BE"), LIMITS, {})
    assert c["qty"] == 0 and "Trade-to-trade" in c["reject"][0]
    assert "M&M" in forward.candidates("M_M") and "BAJAJ-AUTO" in forward.candidates("BAJAJ_AUTO")


def test_history_is_read_from_the_store_following_renames(tmp_path):
    df = bars([FLAT, FLAT, FLAT])
    df["symbol"], df["sid"] = ["OLD", "OLD", "NEW"], 7
    df.to_parquet(tmp_path / "prices.parquet")
    history, days = forward.load_history({"OLD", "NONE"}, tmp_path)
    assert len(history["OLD"]) == 3 and "NONE" not in history and len(days) == 3


def client(tmp_path, sent, **kw):
    app = create_app(secret=SECRET, data_dir=tmp_path, nse_dir=tmp_path / "none", limits=LIMITS,
                     send=lambda text: sent.append(text) or True, **kw)
    return TestClient(app)


def test_endpoint_stores_once_notifies_and_hides_the_secret(tmp_path):
    sent = []
    c = client(tmp_path, sent)
    now = datetime.now(timezone.utc).isoformat()
    assert c.post("/tv", content=body(sent=now, bar_time="b1")).text == "ok"
    assert c.post("/tv", content=body(sent=now, bar_time="b1")).text == "already received"
    assert len(sent) == 1 and "No order was placed" in sent[0]
    assert SECRET not in (tmp_path / "alerts.jsonl").read_text()
    assert (tmp_path / ".gitignore").read_text().strip() == "*"
    assert c.post("/tv", content=body(secret="bad", sent=now)).status_code == 401
    assert c.post("/tv", content=b"x" * 5000).status_code == 413
    assert c.get("/docs").status_code == 404


def test_endpoint_rate_limit_and_ip_check(tmp_path):
    now = datetime.now(timezone.utc).isoformat()
    c = client(tmp_path, [])
    codes = [c.post("/tv", content=body(sent=now, bar_time=str(i))).status_code for i in range(31)]
    assert codes[-1] == 429 and codes[:30] == [200] * 30
    strict = client(tmp_path, [], check_ip=True)
    assert strict.post("/tv", content=body(sent=now)).status_code == 403


def test_secret_is_created_once(tmp_path):
    assert store.load_secret(tmp_path) == store.load_secret(tmp_path)


def test_cut_off_line_does_not_swallow_the_next_alert(tmp_path):
    (tmp_path / "alerts.jsonl").write_text('{"id": "1')
    store.save_alert(store.parse(body(), SECRET, NOW), tmp_path)
    assert len(store.read_alerts(tmp_path)) == 1


def test_report_and_phone_message_from_a_real_store(tmp_path):
    df = bars([FLAT, FLAT, (100, 100, 90, 91)])
    df["symbol"], df["sid"] = "ABC", 1
    df.to_parquet(tmp_path / "prices.parquet")
    text = forward.report([store.parse(body(), SECRET, NOW)], LIMITS, tmp_path)
    assert "closed 1" in text and "NOT ENOUGH DATA" in text

    sent, now = [], datetime.now(timezone.utc).isoformat()
    app = create_app(secret=SECRET, data_dir=tmp_path, nse_dir=tmp_path, limits=LIMITS,
                     send=lambda t: sent.append(t) or True)
    TestClient(app).post("/tv", content=body(sent=now))
    assert "Paper candidate" in sent[0] and "Up to" in sent[0]


def test_cooldown_after_a_loss_applies_to_replay_and_phone_check():
    later = NOW + timedelta(days=3)
    again = store.parse(body(sent=later.isoformat()), SECRET, later)
    book = run([FLAT, FLAT, (100, 100, 90, 91), FLAT, FLAT, FLAT], extra=[again])
    assert len(book["trades"]) == 1 and book["skipped"][0][1] == "Cooldown"
    check = forward.check_alert(again, bars([FLAT]), LIMITS, {}, forward.closed_record(book["trades"]))
    assert check["qty"] == 0 and check["reject"][0].startswith("Cooldown")
