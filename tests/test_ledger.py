"""Two users of the paper ledger must not overwrite each other."""
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

import pytest

from src.execution.paper_broker import PaperBroker, _ledger_lock, _lock_file
from src.risk.models import OrderSide, OrderStatus, TradeOrder

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def ledger(tmp_path, monkeypatch):
    path = tmp_path / "paper.json"
    monkeypatch.setattr(PaperBroker, "LOG_PATH", path)
    monkeypatch.setattr("src.execution.paper_broker.notify_exit", lambda *a: None)
    return path


def order(symbol, side=OrderSide.BUY, stop=90):
    return TradeOrder(order_id=uuid.uuid4().hex[:8], symbol=symbol, created_at=datetime.now(timezone.utc),
                      side=side, quantity=1, entry_price=100, stop_loss=stop, target_price=0,
                      status=OrderStatus.APPROVED, confidence=0.0)


def test_an_older_copy_does_not_erase_a_newer_trade():
    first, second = PaperBroker(10_000), PaperBroker(10_000)
    first.execute(order("AAA"), 100)
    second.execute(order("BBB"), 100)
    now = PaperBroker(10_000).portfolio
    assert set(now.positions) == {"AAA", "BBB"} and len(now.trade_log) == 2
    assert now.cash == pytest.approx(10_000 - sum(t["net_cost"] for t in now.trade_log), abs=0.05)


def test_an_older_copy_does_not_sell_a_holding_twice():
    PaperBroker(10_000).execute(order("AAA"), 100)
    first, stale = PaperBroker(10_000), PaperBroker(10_000)
    assert len(first.check_exits({"AAA": 85})) == 1
    assert stale.check_exits({"AAA": 85}) == []
    with pytest.raises(ValueError):
        stale.execute(order("AAA", OrderSide.SELL), 85)
    assert len(PaperBroker(10_000).portfolio.closed_trades) == 1


def test_review_and_reset_keep_the_latest_ledger():
    stale = PaperBroker(10_000)
    PaperBroker(10_000).execute(order("AAA"), 100)
    stale.mark_reviewed()
    assert "AAA" in PaperBroker(10_000).portfolio.positions
    stale.reset()
    assert PaperBroker(10_000).portfolio.positions == {}


def test_a_held_lock_is_reported_not_overwritten(ledger):
    with _ledger_lock(ledger):
        with open(str(ledger) + ".lock", "a+b") as other, pytest.raises(TimeoutError):
            _lock_file(other, timeout=0.2)


def test_separate_processes_lose_no_trade(ledger):
    code = """
import sys, uuid
from datetime import datetime, timezone
from pathlib import Path
from src.execution.paper_broker import PaperBroker
from src.risk.models import OrderSide, OrderStatus, TradeOrder
PaperBroker.LOG_PATH = Path(sys.argv[1])
broker = PaperBroker(100_000)
for i in range(5):
    broker.execute(TradeOrder(order_id=uuid.uuid4().hex[:8], symbol=f"{sys.argv[2]}{i}",
        created_at=datetime.now(timezone.utc), side=OrderSide.BUY, quantity=1, entry_price=100,
        stop_loss=90, target_price=0, status=OrderStatus.APPROVED, confidence=0.0), 100)
"""
    running = [subprocess.Popen([sys.executable, "-c", code, str(ledger), name], cwd=ROOT) for name in "ABCD"]
    assert [p.wait(timeout=90) for p in running] == [0, 0, 0, 0]
    now = PaperBroker(100_000).portfolio
    assert len(now.positions) == 20 and len(now.trade_log) == 20


def test_raising_a_stop_from_an_older_copy_keeps_newer_trades():
    PaperBroker(10_000).execute(order("AAA"), 100)
    stale = PaperBroker(10_000)
    PaperBroker(10_000).execute(order("BBB"), 100)
    stale.raise_stop("AAA", 95, 100)
    now = PaperBroker(10_000).portfolio
    assert set(now.positions) == {"AAA", "BBB"} and now.positions["AAA"]["stop_loss"] == 95


def test_raising_a_stop_does_not_bring_back_a_sold_holding():
    PaperBroker(10_000).execute(order("AAA"), 100)
    stale = PaperBroker(10_000)
    assert PaperBroker(10_000).check_exits({"AAA": 85})
    with pytest.raises(ValueError):
        stale.raise_stop("AAA", 95, 100)
    assert PaperBroker(10_000).portfolio.positions == {}
