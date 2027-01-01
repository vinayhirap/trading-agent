import json

import pandas as pd
import pytest

from src.integrations import alerts as store
from src.integrations import forward, intraday, web

LIMITS = forward.Limits(25000)


@pytest.mark.parametrize("name,text", [("alerts.jsonl", "123\n"), ("alerts.jsonl", '{"strategy":"x"}\n'),
                                       ("nifty.csv", "junk\n"), ("angel_account.json", "[]"),
                                       ("refused.json", "5")])
def test_a_damaged_file_does_not_take_the_page_down(tmp_path, name, text):
    (tmp_path / name).write_text(text)
    assert web.snapshot(tmp_path, tmp_path, LIMITS)["account"] is None


def test_old_list_is_marked_stale(tmp_path):
    (tmp_path / "surveillance.json").write_text(json.dumps({"asm": {"day": "2020-01-01", "items": []}}))
    assert all(row["stale"] for row in web.snapshot(tmp_path, tmp_path, LIMITS)["lists"])


def test_refusals_are_kept_capped_and_shown(tmp_path):
    for n in range(store.KEEP_REFUSED + 5):
        store.log_refused(f"reason {n}", tmp_path)
    assert len(store.read_refused(tmp_path)) == store.KEEP_REFUSED
    assert web.snapshot(tmp_path, tmp_path, LIMITS)["refused"][0]["reason"] == f"reason {store.KEEP_REFUSED + 4}"


def test_receiver_records_why_without_the_request(tmp_path):
    from starlette.testclient import TestClient

    from src.integrations.tradingview import create_app
    app = create_app("s" * 32, tmp_path, tmp_path, LIMITS, send=lambda t: True, check_ip=False)
    assert TestClient(app).post("/tv", content=b'{"secret":"guess-123"}').status_code == 401
    saved = (tmp_path / "refused.json").read_text()
    assert "wrong secret" in saved and "guess-123" not in saved


def test_drawdown_counts_an_open_loss():
    days = pd.to_datetime(["2026-01-05", "2026-01-06"])
    trade = {"entry_date": days[0], "exit_date": None, "entry": 100.0, "qty": 10, "charges": 0.0, "net": -200.0,
             "closes": pd.Series([100.0, 80.0], index=days)}
    assert forward.summary({"trades": [trade], "skipped": []}, 1000)["max_drawdown"] == pytest.approx(0.2)


def test_swing_positions_take_intraday_slots(tmp_path):
    (tmp_path / "candles").mkdir()
    (tmp_path / "candles" / "X_2026-01-06.csv").write_text(
        "time,open,high,low,close,volume\n2026-01-06T10:00:00,100,101,99,100,1\n2026-01-06T15:15:00,100,101,99,100,1\n")
    alert = {"strategy": "s", "symbol": "X", "day": "2026-01-06", "received": "2026-01-06T04:00:00+00:00",
             "product": "intraday", "action": "buy", "exchange": "NSE", "price": 100.0, "stop": 95.0, "target": None}
    held = [{"symbol": f"H{n}", "entry_date": pd.Timestamp("2026-01-05"), "exit_date": None, "entry": 100.0,
             "qty": 1, "stop": 95.0, "net": 0.0} for n in range(3)]
    assert len(intraday.replay([alert], LIMITS, tmp_path)["s"]["trades"]) == 1
    assert not intraday.replay([alert], LIMITS, tmp_path, {"s": held})["s"]["trades"]


def test_a_swing_loss_at_the_open_stops_intraday_buys(tmp_path):
    (tmp_path / "candles").mkdir()
    (tmp_path / "candles" / "X_2026-01-06.csv").write_text(
        "time,open,high,low,close,volume\n2026-01-06T10:00:00,100,101,99,100,1\n2026-01-06T15:15:00,100,101,99,100,1\n")
    alert = {"strategy": "s", "symbol": "X", "day": "2026-01-06", "received": "2026-01-06T04:00:00+00:00",
             "product": "intraday", "action": "buy", "exchange": "NSE", "price": 100.0, "stop": 95.0, "target": None}
    lost = [{"symbol": "H", "entry_date": pd.Timestamp("2026-01-05"), "exit_date": pd.Timestamp("2026-01-06"),
             "entry": 100.0, "qty": 10, "stop": 95.0, "net": -600.0, "why": "gap below stop"}]
    book = intraday.replay([alert], LIMITS, tmp_path, {"s": lost})["s"]
    assert not book["trades"] and book["skipped"][0][1] == "daily loss limit"


def test_phone_message_says_daily_loss_is_not_checked(tmp_path):
    from src.integrations.tradingview import notify
    sent = []
    alert = {"id": "1", "strategy": "s", "symbol": "X", "exchange": "NSE", "action": "buy", "price": 100.0,
             "stop": 95.0, "target": None, "day": "2026-12-31"}
    notify(alert, tmp_path, tmp_path, LIMITS, sent.append)
    assert "daily loss limit is NOT checked" in sent[0]
