import uuid
from datetime import datetime, timezone

import pytest

from src.execution.paper_broker import PaperBroker
from src.risk.guard import check_order, max_quantity
from src.risk.models import OrderSide, OrderStatus, TradeOrder


def buy(target):
    return TradeOrder(order_id=uuid.uuid4().hex[:8], symbol="SBIN", created_at=datetime.now(timezone.utc),
                      side=OrderSide.BUY, quantity=1, entry_price=500, stop_loss=480, target_price=target,
                      status=OrderStatus.APPROVED, confidence=0.0)


@pytest.fixture
def broker(tmp_path, monkeypatch):
    monkeypatch.setattr(PaperBroker, "LOG_PATH", tmp_path / "p.json")
    return PaperBroker(initial_capital=25000)


def test_target_below_entry_is_refused(broker):
    with pytest.raises(ValueError, match="target"):
        broker.execute(buy(450), current_price=500)
    assert not broker.portfolio.positions


def test_adding_without_a_target_keeps_the_old_one(broker):
    broker.execute(buy(550), current_price=500)
    broker.execute(buy(0), current_price=505)
    assert broker.portfolio.positions["SBIN"]["target_price"] == 550


def test_slippage_counts_against_the_risk_limit():
    qty = max_quantity(500, 495, 25000, 25000, 0.02)
    fill = 500 * 1.0005
    ok, why = check_order(side="BUY", qty=qty, price=500, stop_loss=495, symbol="X", cash=25000,
                          capital=25000, positions={}, realized_today=0, max_risk_pct=0.02,
                          max_daily_loss_pct=0.02, max_positions=3)
    assert ok, why
    assert qty * fill <= 25000


@pytest.fixture
def web(broker, monkeypatch):
    from fastapi.testclient import TestClient

    import web.main as main
    from src.alerts.daily_summary import NotificationPrefs
    monkeypatch.setattr(NotificationPrefs, "load",
                        classmethod(lambda cls: type("P", (), {"is_enabled": lambda s, k: False})()))
    monkeypatch.setattr("config.settings.settings.DASHBOARD_API_KEY", None)
    monkeypatch.setattr("config.settings.settings.INITIAL_CAPITAL", 25000.0)
    monkeypatch.setattr(main, "live_price", lambda s: 500.0)
    client = TestClient(main.app)
    body = {"symbol": "SBIN", "side": "BUY", "quantity": 1, "price": 500, "sl": 480}
    return main, lambda **kw: client.post("/api/trade/execute", json={**body, **kw}).json()


def test_orders_fill_at_the_server_price_not_the_typed_one(web):
    _, send = web
    assert send(price=491)["fill_price"] == pytest.approx(500 * 1.0005)
    assert send(side="SELL", price=509)["fill_price"] == pytest.approx(500 * 0.9995)


def test_sell_without_any_price_is_refused(web, monkeypatch):
    main, send = web
    assert send()["ok"]
    monkeypatch.setattr(main, "live_price", lambda s: None)
    monkeypatch.setattr(main, "rupee_prices", lambda *a, **k: {})
    reply = send(side="SELL", price=5000)
    assert not reply["ok"] and "No price" in reply["error"]


def test_fractional_quantity_is_refused(web):
    assert "whole" in web[1](quantity=1.7)["error"]
