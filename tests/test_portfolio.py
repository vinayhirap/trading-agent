"""The paper ledger and the Paper portfolio figures. No network."""
import json
import uuid
from datetime import date, datetime, timezone
from pathlib import Path

import pytest

import web.portfolio_view as portfolio_view
from src.execution.paper_broker import PaperBroker
from src.research.today import journal
from src.risk.models import OrderSide, OrderStatus, TradeOrder
from src.risk.protections import entry_block, whole_trades

DEFAULT_PATH = PaperBroker.LOG_PATH


@pytest.fixture
def broker(tmp_path, monkeypatch):
    monkeypatch.setattr(PaperBroker, "LOG_PATH", tmp_path / "paper.json")
    return PaperBroker(initial_capital=25_000)


def order(side, quantity, price, stop=0.0, symbol="SBIN"):
    return TradeOrder(order_id=str(uuid.uuid4())[:8], symbol=symbol, created_at=datetime.now(timezone.utc),
                      side=side, quantity=quantity, entry_price=price, stop_loss=stop, target_price=0,
                      status=OrderStatus.APPROVED, confidence=0)


def buy(broker, quantity=10, price=800.0, stop=780.0):
    broker.execute(order(OrderSide.BUY, quantity, price, stop), price)


def sell(broker, quantity, price=800.0):
    broker.execute(order(OrderSide.SELL, quantity, price), price)


def test_part_sales_are_one_trade_and_only_when_finished(broker):
    buy(broker)
    for _ in range(3):
        sell(broker, 1)
    assert journal(broker.portfolio, date.today(), False)["closed"] == 0
    day = date.fromisoformat(broker.portfolio.closed_trades[-1]["date"])
    assert entry_block(broker.portfolio.closed_trades, 25_000, "TCS", day) is None
    sell(broker, 7)
    whole = whole_trades(broker.portfolio.closed_trades, broker.portfolio.positions)
    assert len(whole) == 1 and whole[0]["quantity"] == 10
    assert whole[0]["pnl"] == pytest.approx(sum(t["pnl"] for t in broker.portfolio.closed_trades), abs=0.02)


def test_old_records_without_an_opening_time_count_one_each():
    old = {"symbol": "A", "quantity": 1, "pnl": -1, "date": "2026-12-01"}
    assert len(whole_trades([old, dict(old)])) == 2


def test_value_if_sold_takes_off_every_charge(broker):
    buy(broker)
    out = broker.value_if_sold("SBIN", 800.4)
    assert out["net_pnl"] < -30 and out["exit_charges"] > 20      # flat price still loses the charges
    sell(broker, 10, 800.4)
    assert broker.portfolio.closed_trades[-1]["pnl"] == pytest.approx(out["net_pnl"], abs=0.1)


def test_a_stop_only_moves_up(broker):
    buy(broker)
    for stop, price in ((770, 820), (780, 820), (825, 820)):
        with pytest.raises(ValueError):
            broker.raise_stop("SBIN", stop, price)
    broker.raise_stop("SBIN", 805, 820)
    saved = json.loads(broker.LOG_PATH.read_text())["positions"]["SBIN"]
    assert saved["stop_loss"] == 805 and saved["initial_stop"] == 780


def test_exit_reason_is_recorded(broker):
    buy(broker)
    broker.check_exits({"SBIN": 770.0})
    assert broker.portfolio.closed_trades[-1]["exit_reason"] == "stop-loss"


def test_ledger_is_backed_up_once_a_day(broker):
    buy(broker)
    before = broker.LOG_PATH.read_text()
    sell(broker, 1)
    sell(broker, 1)
    copies = list(broker.LOG_PATH.parent.glob("paper.backup-*.json"))
    assert len(copies) == 1 and copies[0].read_text() == before


def test_ledger_does_not_depend_on_the_starting_folder():
    assert DEFAULT_PATH.is_absolute() and DEFAULT_PATH.parent.name == "data"


def test_view_and_csv(broker):
    buy(broker)
    sell(broker, 4, 820)
    today = datetime.now(portfolio_view.IST).date()
    out = portfolio_view.view(broker, {"SBIN": 820.0}, {"SBIN": 820.0}, today)
    assert out["stats"]["closed"] == 0 and out["stats"]["realised"] > 0 and len(out["equity"]) == 2
    assert out["positions"][0]["quantity"] == 6 and out["positions"][0]["net_pnl"] > 0
    assert out["first_trade"] == today.isoformat() and len(out["orders"]) == 2
    assert portfolio_view.trades_csv(broker).count("\n") == 2


def test_days_are_counted_on_indian_dates(broker):
    buy(broker)
    broker.portfolio.trade_log[0]["timestamp"] = "2026-12-27T19:49:00+00:00"   # 01:19 on the 28th in India
    assert journal(broker.portfolio, date(2026, 12, 28), False)["days"] == 0
