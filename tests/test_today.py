from datetime import date, datetime, timezone

import pytest

from src.execution.paper_broker import PaperBroker
from src.research import today as view
from src.risk.models import OrderSide, OrderStatus, TradeOrder

TODAY, LAST = date(2026, 12, 29), date(2026, 12, 28)
LIMITS = dict(capital=10000, risk_pct=0.02, max_positions=3, max_portfolio_risk=0.04, max_daily_loss_pct=0.02)


@pytest.fixture
def broker(tmp_path, monkeypatch):
    monkeypatch.setattr(PaperBroker, "LOG_PATH", tmp_path / "p.json")
    return PaperBroker(initial_capital=10000)


def buy(broker, symbol="AAA", price=100.0, stop=95.0, qty=10):
    broker.execute(TradeOrder(order_id="t", symbol=symbol, created_at=datetime.now(timezone.utc),
                              side=OrderSide.BUY, quantity=qty, entry_price=price, stop_loss=stop,
                              target_price=0, status=OrderStatus.APPROVED, confidence=0), price)


def scan(day=LAST, names=("B", "C", "D", "E")):
    return {"made": "x", "market": {"date": str(day), "nifty": 1, "avg200": 1, "uptrend": True},
            "rule": "momentum", "ranked": [{"symbol": n, "close": 100.0, "stop": 90.0, "chart": []} for n in names]}


def page(broker, scan_, price=None, stale=False, realized=0.0):
    priced = [{"symbol": s, "current": price or p["entry_price"], "priced": price is not None, "stale": stale}
              for s, p in broker.portfolio.positions.items()]
    return view.live(scan_, broker.portfolio, priced, TODAY, LAST, realized, **LIMITS)


def test_candidates_together_stay_inside_cash_and_risk(broker):
    found = page(broker, scan())["candidates"]
    assert found and sum(c["loss_at_stop_rs"] for c in found) <= 401
    assert sum(c["cost_rs"] for c in found) <= 10000


def test_open_positions_use_up_the_room(broker):
    buy(broker, stop=90)                                # about Rs 100 of risk
    d = page(broker, scan(), price=101.0)
    assert d["limits"]["open_risk"] + sum(c["loss_at_stop_rs"] for c in d["candidates"]) <= 401


def test_trade_after_the_scan_shows_at_once(broker):
    saved = scan(names=("AAA", "B"))
    assert [c["symbol"] for c in page(broker, saved)["candidates"]][0] == "AAA"
    buy(broker)
    d = page(broker, saved, price=101.0)
    assert [p["symbol"] for p in d["positions"]] == ["AAA"]
    assert "AAA" not in [c["symbol"] for c in d["candidates"]]


def test_old_scan_suggests_nothing(broker):
    d = page(broker, scan(day=date(2026, 12, 23)))
    assert d["candidates"] == [] and d["scan"]["old"]


def test_never_scanned(broker):
    d = page(broker, None)
    assert d["scan"] is None and d["candidates"] == [] and d["market"] is None


def test_daily_loss_blocks_suggestions(broker):
    d = page(broker, scan(), realized=-200.0)
    assert "Daily loss" in d["blocked"] and d["candidates"] == []
    buy(broker)
    d = page(broker, scan(), price=75.0)
    assert "open losses" in d["blocked"] and d["positions"][0]["note"] == view.AT_STOP_NOTE


def test_missing_price_is_not_shown_as_entry_price(broker):
    buy(broker)
    d = page(broker, scan())
    p = d["positions"][0]
    assert p["price"] is None and p["net"] is None and any("No fresh price" in w for w in d["warnings"])
    assert d["unchecked"] and d["candidates"]        # still listed for planning


def test_net_counts_both_sides_of_charges(broker):
    buy(broker)
    assert page(broker, None, price=110.0)["positions"][0]["net"] < (110 - 100.05) * 10


def test_result_is_recorded_as_multiple_of_first_risk(broker):
    buy(broker)
    broker.check_exits({"AAA": 95.0})
    trade = broker.portfolio.closed_trades[0]
    assert trade["risk_rs"] > 50 and -1.3 < trade["pnl"] / trade["risk_rs"] < -0.8
    j = view.journal(broker.portfolio, TODAY, False)
    assert j["r_trades"] == 1 and j["win_rate"] == 0 and j["avg_r"] < 0


def test_short_history_has_no_average(broker):
    import pandas as pd
    assert view.regime(pd.Series(range(150), index=pd.date_range("2026-01-01", periods=150))) is None


def test_api_and_scan_button(tmp_path, monkeypatch, broker):
    from fastapi.testclient import TestClient
    import src.research.today_web as web_today
    from web.main import app
    monkeypatch.setattr(web_today, "SCAN_FILE", tmp_path / "none.json")
    ran = []
    monkeypatch.setattr(web_today, "run_scan", lambda: ran.append(1) or web_today._scan.update(running=False))
    client = TestClient(app)
    body = client.get("/api/today").json()
    assert body["ok"] and body["data"]["scan"] is None
    assert client.post("/api/today/scan").json()["ok"]
    assert client.post("/api/today/scan", headers={"origin": "http://evil.example"}).status_code == 403
