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
