"""Open items from docs/notes/audit.md (2 Jan 2027)."""
import os
import time
from datetime import datetime, timezone

import pytest

from src.execution.paper_broker import PaperBroker
from src.risk import corporate
from src.risk.models import OrderSide, OrderStatus, TradeOrder
from web import main as app


@pytest.fixture
def broker(tmp_path, monkeypatch):
    monkeypatch.setattr(PaperBroker, "LOG_PATH", tmp_path / "paper.json")
    actions = tmp_path / "actions.csv"
    actions.write_text("symbol,ex_date,purpose,factor,status\n")
    monkeypatch.setattr(corporate, "ACTIONS", actions)
    monkeypatch.setattr(corporate.pending, "__defaults__", (actions,))
    monkeypatch.setattr("src.execution.paper_broker.notify_exit", lambda *a: None)
    return PaperBroker(initial_capital=25_000)


def order(symbol, qty, price, stop, side=OrderSide.BUY):
    return TradeOrder(order_id="t", symbol=symbol, created_at=datetime.now(timezone.utc), side=side,
                      quantity=qty, entry_price=price, stop_loss=stop, target_price=0,
                      status=OrderStatus.APPROVED, confidence=0.0)


def test_open_losses_trip_the_drawdown_lock_and_it_stays(broker):
    broker.execute(order("INFY", 10, 1000, 700), 1000)
    broker.check_exits({"INFY": 740})                       # 2,600 down: over 10% of 25,000
    with pytest.raises(ValueError, match="Drawdown lock"):
        broker.execute(order("TCS", 1, 1000, 950), 1000)
    broker.check_exits({"INFY": 1000})                      # recovering does not lift it
    with pytest.raises(ValueError, match="Drawdown lock"):
        broker.execute(order("TCS", 1, 1000, 950), 1000)
    broker.mark_reviewed()
    broker.execute(order("TCS", 1, 1000, 950), 1000)


def test_review_is_not_undone_by_the_same_open_loss(broker):
    broker.execute(order("INFY", 10, 1000, 700), 1000)
    broker.check_exits({"INFY": 740})
    broker.mark_reviewed()
    broker.check_exits({"INFY": 740})
    broker.execute(order("TCS", 1, 1000, 950), 1000)


def test_a_sale_needs_a_live_price(monkeypatch):
    monkeypatch.setattr(app, "live_price", lambda s: None)
    monkeypatch.setattr(app, "rupee_prices", lambda s, *a, **k: {"INFY": 900.0})
    assert app.fill_quote("INFY", "SELL") is None
    assert app.paper_order_error("INFY", "SELL", 900.0)


def test_old_split_data_holds_a_fall_that_may_be_a_bonus(broker):
    broker.execute(order("INFY", 2, 1000, 950), 1000)
    old = time.time() - 10 * 86400
    os.utime(corporate.ACTIONS, (old, old))
    assert broker.check_exits({"INFY": 800}) == []          # a 1:4 bonus looks like this
    assert broker.portfolio.positions["INFY"]["note"]


def test_current_split_data_sells_the_same_fall(broker):
    broker.execute(order("INFY", 2, 1000, 950), 1000)
    assert len(broker.check_exits({"INFY": 800})) == 1


def test_portfolio_page_gets_the_held_note_and_the_stale_warning(broker):
    from web import portfolio_view
    broker.execute(order("INFY", 2, 1000, 950), 1000)
    broker.check_exits({"INFY": 500})
    os.utime(corporate.ACTIONS, (0, 0))
    data = portfolio_view.view(broker, {"INFY": 500}, {"INFY": 500}, datetime.now().date())
    assert data["positions"][0]["note"] and data["actions_stale"]
