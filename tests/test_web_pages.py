import json

import pytest
from fastapi.testclient import TestClient

import web.main as main
from src.execution.paper_broker import PaperBroker
from web.safety import clean


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(PaperBroker, "LOG_PATH", tmp_path / "paper.json")
    monkeypatch.setattr("config.settings.settings.DASHBOARD_API_KEY", None)
    monkeypatch.setattr("config.settings.settings.INITIAL_CAPITAL", 25000.0)
    monkeypatch.setattr(main, "rupee_prices", lambda symbols, *a, **k: {s: 1000.0 for s in symbols if s == "TCS"})
    return TestClient(main.app)


def order(client, **kw):
    body = {"symbol": "TCS", "side": "BUY", "quantity": 1, "price": 1000, "sl": 990, **kw}
    return client.post("/api/trade/execute", content=json.dumps(body)).json()


def test_outside_text_cannot_inject_html():
    out = clean({"title": "<img src=x onerror=a()>", "url": "javascript:a()", "link": "https://x.in/a'b", "v": float("nan")})
    assert "<" not in out["title"] and out["url"] == "#" and "'" not in out["link"] and out["v"] is None


def test_alert_note_is_returned_harmless(client, monkeypatch):
    from src.alerts.price_alert_manager import alert_manager
    monkeypatch.setattr(alert_manager, "get_alerts", lambda: [{"note": "<script>"}])
    res = client.get("/api/alerts").json()
    assert res["alerts"] == [{"note": "‹script›"}]


def test_paper_orders_need_an_equity_and_a_real_price(client):
    assert "equities" in order(client, symbol="BTC")["error"]
    assert "equities" in order(client, symbol="NOTASTOCK")["error"]
    assert "2%" in order(client, price=900, sl=890)["error"]
    assert order(client)["ok"]


def test_size_respects_risk_limit(client):
    res = client.get("/api/size?price=1000&sl=990").json()
    assert res["ok"] and 0 < res["quantity"] * 10 <= 25000 * 0.02
    assert not client.get("/api/size?price=1000&sl=1100").json()["ok"]


@pytest.mark.parametrize("url,body", [
    ("/api/alert/add", {"symbol": "TCS", "type": "PRICE_ABOVE", "threshold": -5}),
    ("/api/alert/add", {"symbol": "NOPE", "type": "PRICE_ABOVE", "threshold": 5}),
    ("/api/fii-dii/add", {"fii_buy": -1}),
    ("/api/fii-dii/add", {"fii_buy": 1, "date": "2999-01-01"}),
])
def test_bad_form_input_is_rejected(client, url, body):
    assert not client.post(url, json=body).json()["ok"]


@pytest.mark.parametrize("path", [route for _, route, *_ in main.PAGES])
def test_every_page_renders(client, path):
    assert client.get(path).status_code == 200
