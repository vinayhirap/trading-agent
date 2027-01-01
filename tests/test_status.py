import json
from types import SimpleNamespace

from fastapi.testclient import TestClient

from web import status
from web.main import app, _get_prices


def test_report_has_no_secret_values(monkeypatch):
    from config.settings import settings
    monkeypatch.setattr(settings, "ANGEL_API_KEY", "SECRET-KEY-VALUE")
    monkeypatch.setattr(settings, "TELEGRAM_BOT_TOKEN", "SECRET-TOKEN-VALUE")
    r = TestClient(app).get("/api/status-report")
    assert r.status_code == 200 and r.json()["ok"]
    assert "SECRET-" not in r.text
    assert {c["level"] for c in r.json()["checks"]} <= {"ok", "warn", "bad", "off"}


def test_forex_keeps_four_decimals_and_source():
    from src.streaming.price_store import price_store
    price_store.update("EURUSD", 1.06425, source="angel")
    row = _get_prices()["prices"]["EURUSD"]
    assert row["display"] == round(1.06425, 4) and row["source"] == "angel"


def test_ledger_checks(tmp_path):
    path = tmp_path / "paper_trades.json"
    assert status.ledger_row(path)["level"] == "off"
    path.write_text("{broken")
    assert status.ledger_row(path)["level"] == "bad"
    path.write_text(json.dumps({"cash": 100, "positions": {"TCS": {"stop_loss": 0}}}))
    assert status.ledger_row(path)["level"] == "bad"
    path.write_text(json.dumps({"cash": 100, "positions": {"TCS": {"stop_loss": 5}}}))
    assert status.ledger_row(path)["level"] == "ok"


def test_database_check_does_not_create_or_change(tmp_path):
    path = tmp_path / "sent.db"
    assert status.database_row(path)["level"] == "off" and not path.exists()
    path.write_bytes(b"not a database" * 100)
    assert status.database_row(path)["level"] == "bad"


def test_paper_watcher_heartbeat(monkeypatch):
    monkeypatch.setattr(status, "_beats", {})
    monkeypatch.setattr(status, "_started", 0)
    assert status.paper_exit_row(True)["level"] == "bad"
    status.beat("paper_exits")
    assert status.paper_exit_row(True)["level"] == "ok"
    status.beat("paper_exits", "ValueError")
    assert status.paper_exit_row(True)["level"] == "bad"


def test_missing_angel_keys_are_a_problem():
    settings = SimpleNamespace(ANGEL_API_KEY="x", ANGEL_CLIENT_ID=None, ANGEL_PASSWORD=None, ANGEL_TOTP_SECRET=None)
    assert status.feed_rows(settings, True, True)[0]["level"] == "bad"


def test_old_models_are_reported_in_one_row(tmp_path):
    from datetime import date, timedelta
    for name in ("index", "equity", "futures", "crypto"):
        (tmp_path / f"ensemble_{name}.pkl").write_bytes(b"x")
    (tmp_path / "regime_hmm.pkl").write_bytes(b"x")
    rows = status.model_rows(tmp_path, today=date.today() + timedelta(days=200))
    assert len(rows) == 1 and rows[0]["level"] == "warn" and "Equity (200 d)" in rows[0]["detail"]
