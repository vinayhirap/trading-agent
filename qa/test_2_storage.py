"""What gets written to disk: survives a restart, survives a damaged write, leaks nothing."""
import json
import uuid
from datetime import date, datetime, timedelta, timezone

import pandas as pd
import pytest

from qa import sandbox
from src.execution.paper_broker import PaperBroker
from src.risk.models import OrderSide, OrderStatus, TradeOrder


def order(side="BUY", qty=2, price=500.0, symbol="SBIN"):
    return TradeOrder(order_id=uuid.uuid4().hex[:8], symbol=symbol, created_at=datetime.now(timezone.utc),
                      side=OrderSide(side), quantity=qty, entry_price=price, stop_loss=price * 0.96,
                      target_price=price * 1.1, status=OrderStatus.APPROVED, confidence=0.5)


@pytest.fixture
def account(tmp_path, monkeypatch):
    monkeypatch.setattr(PaperBroker, "LOG_PATH", tmp_path / "paper_trades.json")
    return PaperBroker.LOG_PATH


@pytest.mark.severity("Critical")
def test_records_survive_a_restart(tmp_path):
    """Trades, alerts, watchlist, settings and FII entries are still there after a restart"""
    folder = sandbox.build(tmp_path / "app", offline=True)
    first = sandbox.Server(folder, "offline")
    first.start()
    try:
        with_client = first.client()
        price = None
        for _ in range(60):
            price = with_client.get("/api/prices").json()["prices"].get("SBIN", {}).get("raw")
            if price:
                break
        recent = str(date.today() - timedelta(days=5))
        writes = [
            ("/api/trade/execute", {"symbol": "SBIN", "side": "BUY", "quantity": 1, "price": price,
                                    "sl": round(price * 0.97, 2)}),
            ("/api/alert/add", {"symbol": "TCS", "type": "ABOVE", "threshold": 99999}),
            ("/api/nsp/set_conf", {"symbol": "NIFTY50", "min_conf": 77}),
            ("/api/notification-prefs", {"category": "daily_summary", "enabled": False}),
            ("/api/fii-dii/add", {"date": recent, "fii_buy": 123, "fii_sell": 23,
                                  "dii_buy": 5, "dii_sell": 1}),
        ]
        for path, body in writes:
            reply = with_client.post(path, json=body).json()
            assert reply["ok"], f"{path}: {reply}"
    finally:
        first.stop()

    second = sandbox.Server(folder, "offline")
    second.start()
    try:
        c = second.client()
        assert "SBIN" in [p["symbol"] for p in c.get("/api/portfolio").json()["portfolio"]["positions"]]
        assert any(a["symbol"] == "TCS" for a in c.get("/api/alerts").json()["alerts"]), "alert lost"
        entries = c.get("/api/nsp/watchlist").json()["entries"]
        assert any(e["symbol"] == "NIFTY50" and e["min_conf"] == 77 for e in entries), "watchlist lost"
        assert c.get("/api/notification-prefs").json()["prefs"]["daily_summary"]["enabled"] is False
        history = c.get("/api/fii-dii").json()["data"]["history"]
        assert any(recent in str(h) for h in history), f"FII/DII entry lost: {history[:2]}"
    finally:
        second.stop()


@pytest.mark.severity("Low")
def test_adding_a_listed_symbol_applies_the_new_confidence(api):
    """Adding an NSP symbol that is already listed does not silently drop the confidence typed in"""
    api.post("/api/nsp/add", json={"symbol": "BANKNIFTY"})
    entry = api.post("/api/nsp/add", json={"symbol": "BANKNIFTY", "min_conf": 88}).json()["entry"]
    assert entry["min_conf"] == 88, f"typed 88, saved {entry['min_conf']}"


@pytest.mark.severity("High")
def test_paper_account_survives_an_interrupted_write(account, monkeypatch):
    """A crash while saving must not destroy the paper account"""
    broker = PaperBroker(initial_capital=25000)
    broker.execute(order(), current_price=500)
    good = account.read_text()

    def crash(obj, handle, **kwargs):
        handle.write('{"cash": ')
        raise KeyboardInterrupt

    monkeypatch.setattr("src.execution.paper_broker.json.dump", crash)
    with pytest.raises(KeyboardInterrupt):
        broker.execute(order(qty=1), current_price=500)
    assert account.read_text() == good, "the file on disk was left half written"


@pytest.mark.severity("High")
def test_damaged_account_is_not_silently_reset(account):
    """A damaged account file raises an error instead of starting again with fresh money"""
    account.write_text('{"cash": ')
    with pytest.raises(ValueError):
        PaperBroker(initial_capital=25000)


def test_candle_cache_round_trip(tmp_path):
    """Saved candles load back unchanged, merged without duplicates and in date order"""
    from src.data.store import LocalDataStore
    store = LocalDataStore(tmp_path)
    index = pd.date_range("2026-01-01", periods=10, freq="D", tz="UTC")
    frame = pd.DataFrame({c: range(10) for c in ("open", "high", "low", "close", "volume")},
                         index=index).astype(float)
    store.save(frame.iloc[5:], "X", "1d")
    store.save(frame.iloc[:8], "X", "1d")
    loaded = store.load("X", "1d")
    pd.testing.assert_frame_equal(loaded, frame, check_freq=False, check_names=False)


@pytest.mark.severity("Critical")
def test_password_is_not_stored(server, api):
    """The login file holds a salted hash, never the password"""
    text = (server.folder / "data" / "dashboard_auth.json").read_text()
    assert sandbox.PASSWORD not in text and set(json.loads(text)) == {"salt", "hash", "key"}


@pytest.mark.parametrize("path", [".env", "data/paper_trades.json", "data/groww_portfolio.json",
                                  "data/dashboard_auth.json", "data/learning_v2.json",
                                  pytest.param("data/price_alerts.json", marks=pytest.mark.severity("Low")),
                                  "logs/a.log"])
def test_private_files_are_ignored_by_git(path):
    """Secrets, holdings and trade records cannot be committed by accident"""
    import subprocess
    result = subprocess.run(["git", "check-ignore", "-q", path], cwd=sandbox.PROJECT)
    assert result.returncode == 0, f"git would commit {path}"
