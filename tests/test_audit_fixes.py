import uuid
from datetime import datetime, timedelta, timezone

import pytest

from src.execution import paper_broker as pb
from src.risk import corporate
from src.risk.guard import check_order
from src.risk.models import OrderSide, OrderStatus, TradeOrder


@pytest.fixture
def broker(tmp_path, monkeypatch):
    monkeypatch.setattr(pb.PaperBroker, "LOG_PATH", tmp_path / "ledger.json")
    monkeypatch.setattr(pb, "notify_exit", lambda *a: None)
    monkeypatch.setattr(corporate, "ACTIONS", tmp_path / "actions.csv")
    monkeypatch.setattr(corporate.pending, "__defaults__", (tmp_path / "actions.csv",))
    b = pb.PaperBroker(initial_capital=25000)
    b.execute(TradeOrder(order_id=str(uuid.uuid4())[:8], symbol="X", created_at=datetime.now(timezone.utc),
                         side=OrderSide.BUY, quantity=10, entry_price=1000, stop_loss=970, target_price=0,
                         status=OrderStatus.APPROVED, confidence=0), current_price=1000)
    b.portfolio.positions["X"]["opened_at"] = (datetime.now(timezone.utc) - timedelta(days=5)).isoformat()
    b._save()
    return b


def actions(broker, status="future", factor="0.5"):
    corporate.pending.__defaults__[0].write_text(
        "symbol,ex_date,purpose,factor,gap,status\n"
        f"X,{pb._today_ist()},FV SPLIT RS 10 TO RS 5,{factor},,{status}\n")


def test_split_adjusts_instead_of_stopping_out(broker):
    actions(broker)
    assert broker.check_exits({"X": 500.0}) == []
    assert broker.check_exits({"X": 500.0}) == []          # applied once only
    pos = broker.portfolio.positions["X"]
    assert pos["quantity"] == 20 and pos["stop_loss"] == 485 and broker.portfolio.closed_trades == []


def test_stop_still_works_after_a_split(broker):
    actions(broker)
    assert len(broker.check_exits({"X": 480.0})) == 1


def test_unreadable_action_and_unexplained_fall_are_held(broker):
    actions(broker, status="unreadable", factor="")
    assert broker.check_exits({"X": 960.0}) == [] and broker.portfolio.positions["X"]["note"]
    corporate.pending.__defaults__[0].unlink()
    assert broker.check_exits({"X": 500.0}) == []
    assert len(broker.check_exits({"X": 960.0})) == 1      # an ordinary stop


def test_risk_limit_shrinks_with_the_account():
    kw = dict(side="BUY", qty=9, price=1000, stop_loss=960, symbol="Y", positions={}, realized_today=0,
              max_risk_pct=0.02, max_daily_loss_pct=0.02, max_positions=3, capital=25000)
    assert check_order(cash=25000, **kw)[0]
    assert not check_order(cash=15000, **kw)[0]
