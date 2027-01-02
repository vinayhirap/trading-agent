"""Every page, API route and WebSocket, over real HTTP against the sandbox server."""
import asyncio
import json
import re
import time

import httpx
import pytest
import websockets

PAGES = ["/", "/scanner", "/charts", "/news", "/events", "/trade", "/nsp", "/alerts", "/portfolio",
         "/holdings", "/research", "/analytics", "/astro", "/accuracy", "/backtest", "/status", "/fii-dii", "/flow", "/options-oi",
         "/regime"]
STATIC_PAGES = ["/static/today/index.html", "/static/ml/index.html"]
REDIRECTS = {"/ai": "/", "/crude": "/charts?sym=CRUDEOIL", "/timing": "/events", "/nerve-center": "/news",
             "/system-health": "/status"}

# method, path, query or body. Every route in the OpenAPI schema must appear here.
CALLS = [
    ("GET", "/api/prices", None), ("GET", "/api/signals", {"symbols": "SBIN,NIFTY50"}),
    ("GET", "/api/market-status", None), ("GET", "/api/portfolio", {"source": "paper"}),
    ("GET", "/api/portfolio", {"source": "groww"}), ("GET", "/api/portfolio", {"source": "all"}),
    ("GET", "/api/risk", None), ("GET", "/api/news", None), ("GET", "/api/accuracy", None),
    ("GET", "/api/alerts", None), ("GET", "/api/config-status", None), ("GET", "/api/mcx-tokens", None),
    ("GET", "/api/fii-dii", None), ("GET", "/api/options-oi", {"symbol": "NIFTY50"}),
    ("GET", "/api/regime", {"symbol": "NIFTY50"}), ("GET", "/api/system-health", None),
    ("GET", "/api/system-health/modules", None), ("GET", "/api/notification-prefs", None),
    ("GET", "/api/optuna/status", None), ("GET", "/api/events", None), ("GET", "/api/event-bus", None),
    ("GET", "/api/charges", {"price": 500, "qty": 10, "sl": 480}),
    ("GET", "/api/size", {"price": 500, "sl": 480}), ("GET", "/api/nsp/watchlist", None),
    ("GET", "/api/holdings", None), ("GET", "/api/research", None), ("GET", "/api/astro", None),
    ("POST", "/api/signal-action", {"symbol": "SBIN"}),
    ("POST", "/api/alert/add", {"symbol": "SBIN", "type": "ABOVE", "threshold": 1}),
    ("POST", "/api/alert/delete", {"id": "none"}),
    ("POST", "/api/backtest/run", {"symbol": "SBIN", "start": "2025-01-01", "end": "2026-06-30",
                                   "capital": 25000, "risk": 0.01}),
    ("POST", "/api/trade/execute", {"symbol": "SBIN", "side": "BUY", "quantity": 1, "price": 1}),
    ("POST", "/api/fii-dii/add", {"date": "2026-12-01", "fii_buy": 1, "fii_sell": 1,
                                  "dii_buy": 1, "dii_sell": 1}),
    ("POST", "/api/notification-prefs", {"category": "price_alert", "enabled": True}),
    ("POST", "/api/notification-test", {}),
    ("POST", "/api/optuna/run", {"asset_class": "index", "n_trials": 1}),
    ("POST", "/api/nsp/{action}", None), ("POST", "/api/holdings/refresh", {}),
    ("POST", "/api/holdings/history", {"clear": True}),
    ("GET", "/api/candles", {"symbol": "SBIN", "interval": "1d"}), ("GET", "/api/dashboard", None),
    ("GET", "/api/paper", None), ("GET", "/api/quotes", None), ("GET", "/api/today", None),
    ("GET", "/api/bridge", None), ("GET", "/api/status-report", None), ("GET", "/api/today/context", None), ("GET", "/api/today/journal", None),
    ("POST", "/api/alert/update", {"id": "none"}), ("POST", "/api/fii-dii/delete", {"date": "2000-01-03"}),
    ("POST", "/api/research/run/{name}", None),
    ("GET", "/api/analytics/share", {"symbol": "SBIN"}), ("GET", "/api/analytics/rotation", None),
    ("GET", "/api/analytics/heatmap", None), ("GET", "/api/analytics/live-flow", None), ("GET", "/api/analytics/screener", None),
    ("GET", "/api/analytics/correlation", {"symbols": "SBIN,TCS"}), ("GET", "/api/analytics/paper", None),
]
# Routes that change something or return a file: only checked for not crashing on an empty request
SMOKE = [("GET", "/api/paper/trades.csv"), ("POST", "/api/paper/stop"), ("POST", "/api/today/scan"),
         ("POST", "/api/bridge/account"), ("POST", "/api/bridge/candles"), ("POST", "/api/bridge/lists")]
# These answer ok=false offline for a good reason; the test only needs a clean JSON reply.
MAY_REFUSE = {"/api/options-oi", "/api/notification-test", "/api/alert/delete", "/api/trade/execute",
              "/api/alert/update", "/api/fii-dii/delete",
              "/api/analytics/share", "/api/analytics/rotation", "/api/analytics/correlation",
              "/api/analytics/heatmap", "/api/analytics/screener",
              "/api/analytics/live-flow"}   # no NSE store here


def send(api, method, path, data):
    path = path.replace("{action}", "add").replace("{name}", "no-such-job")
    if path == "/api/nsp/add":
        data = {"symbol": "NIFTY50"}
    return api.request(method, path, params=data if method == "GET" else None,
                       json=data if method == "POST" else None)


@pytest.mark.severity("High")
def test_every_route_is_covered(api):
    """No API route exists without a test"""
    served = set(api.get("/openapi.json").json()["paths"]) - {"/login", "/logout"}
    tested = {path for _, path, _ in CALLS} | {path for _, path in SMOKE}
    assert not served - tested, f"routes with no test: {sorted(served - tested)}"


@pytest.mark.parametrize("method,path", SMOKE)
def test_route_survives_an_empty_request(api, method, path):
    """A route given nothing answers or refuses, without a server error"""
    reply = api.request(method, path, json={} if method == "POST" else None)
    assert reply.status_code < 500, f"HTTP {reply.status_code}: {reply.text[:300]}"


@pytest.mark.parametrize("path", PAGES + STATIC_PAGES + ["/docs", "/favicon.ico"])
def test_page_loads(api, path):
    """Page returns successfully"""
    reply = api.get(path)
    assert reply.status_code in (200, 204), f"{reply.status_code}: {reply.text[:300]}"


@pytest.mark.parametrize("path,target", REDIRECTS.items())
def test_removed_page_redirects(api, path, target):
    """An old bookmark to a removed page forwards to its replacement"""
    reply = api.get(path)
    assert reply.status_code == 200 and f"url={target}" in reply.text, reply.text[:200]


@pytest.mark.severity("Critical")
def test_tradingview_bridge_over_http(tmp_path):
    """The webhook receiver stores a good alert once and rejects a wrong secret"""
    from datetime import datetime, timezone

    from fastapi.testclient import TestClient

    from src.integrations.tradingview import create_app
    sent = []
    app = create_app(secret="q" * 40, data_dir=tmp_path, nse_dir=tmp_path / "none",
                     send=lambda text: sent.append(text) or True)
    alert = {"secret": "q" * 40, "strategy": "qa", "action": "buy", "symbol": "SBIN", "exchange": "NSE",
             "price": "800", "stop": "780", "bar_time": "1", "sent": datetime.now(timezone.utc).isoformat()}
    with TestClient(app) as client:
        bad = client.post("/tv", json={**alert, "secret": "wrong"})
        first, again = client.post("/tv", json=alert), client.post("/tv", json=alert)
    assert bad.status_code >= 400, f"wrong secret got {bad.status_code}"
    assert first.status_code == 200, first.text
    assert again.status_code < 500 and len(sent) <= 1, f"duplicate notified {len(sent)} times"


@pytest.mark.parametrize("method,path,data", CALLS, ids=[f"{m} {p} {i}" for i, (m, p, _) in enumerate(CALLS)])
def test_api_route(api, method, path, data):
    """API route answers with valid JSON and succeeds"""
    reply = send(api, method, path, data)
    assert reply.status_code == 200, f"HTTP {reply.status_code}: {reply.text[:300]}"
    body = reply.json()
    assert "NaN" not in reply.text and "Infinity" not in reply.text, "invalid number in JSON"
    if path not in MAY_REFUSE | {"/api/prices", "/api/astro"} and "{name}" not in path:
        assert body.get("ok") is True, f"ok is not true: {reply.text[:300]}"


@pytest.mark.severity("Critical")
@pytest.mark.parametrize("path", PAGES[:5] + ["/api/portfolio", "/api/risk", "/openapi.json"])
def test_no_access_without_login(server, path):
    """Pages and data are closed to a visitor who has not logged in"""
    reply = httpx.get(server.url + path)
    assert reply.status_code in (303, 401), f"{path} answered {reply.status_code} without a login"


@pytest.mark.severity("Critical")
def test_wrong_password_and_forged_cookie(server, api):
    """A wrong password or a made-up session cookie is refused"""
    assert httpx.post(server.url + "/login", data={"password": "wrong-password"}).status_code == 401
    reply = httpx.get(server.url + "/api/risk", cookies={"session": "9999999999.abc.def"})
    assert reply.status_code == 401


@pytest.mark.severity("Critical")
@pytest.mark.parametrize("headers", [{"Host": "evil.example"}, {"Origin": "http://evil.example"}])
def test_other_sites_blocked(api, headers):
    """Another website or DNS name cannot post orders through your browser"""
    reply = api.post("/api/trade/execute", json={}, headers=headers)
    assert reply.status_code == 403


@pytest.mark.severity("Critical")
@pytest.mark.parametrize("mode", ["live", "LIVE", "angel"])
def test_live_orders_disabled(api, mode):
    """Live orders cannot be placed"""
    reply = api.post("/api/trade/execute", json={"mode": mode, "symbol": "SBIN", "side": "BUY",
                                                 "quantity": 1, "price": 800, "sl": 790}).json()
    assert reply["ok"] is False and "disabled" in reply["error"]


@pytest.mark.severity("High")
def test_alert_types_on_the_page_are_accepted(api):
    """Every alert type offered on the Alerts page can actually be saved"""
    options = re.findall(r'<option value="([a-zA-Z_]+)">', api.get("/alerts").text.split('id="a-type"')[1]
                         .split("</select>")[0])
    refused = []
    for kind in options:
        reply = api.post("/api/alert/add", json={"symbol": "SBIN", "type": kind, "threshold": 5}).json()
        if reply["ok"]:
            api.post("/api/alert/delete", json={"id": reply["id"]})
        else:
            refused.append(kind)
    assert options and not refused, f"the server rejects these page options: {refused}"


@pytest.mark.parametrize("path,body", [
    ("/api/alert/add", {"symbol": "NOPE", "type": "price_above", "threshold": 5}),
    ("/api/alert/add", {"symbol": "SBIN", "type": "price_above", "threshold": -5}),
    ("/api/alert/add", {"symbol": "SBIN", "type": "not_a_type", "threshold": 5}),
    ("/api/fii-dii/add", {"date": "2099-01-01", "fii_buy": 1}),
    ("/api/fii-dii/add", {"fii_buy": -1}),
    ("/api/notification-prefs", {"category": "nope"}),
    ("/api/nsp/add", {"symbol": "NOPE"}),
    ("/api/nsp/add", {"symbol": "NIFTY50", "min_conf": 5}),
    ("/api/nsp/bogus", {"symbol": "NIFTY50"}),
    ("/api/backtest/run", {"symbol": "SBIN", "start": "bad", "end": "bad"}),
    ("/api/backtest/run", {"symbol": "SBIN", "start": "2026-06-30", "end": "2025-01-01"}),
    ("/api/research/run/no-such-job", {}),
], ids=lambda v: json.dumps(v) if isinstance(v, dict) else v)
def test_bad_input_is_refused(api, path, body):
    """Invalid input gets ok=false, not a crash or a saved record"""
    reply = api.post(path, json=body)
    assert reply.status_code == 200, f"HTTP {reply.status_code}"
    assert reply.json()["ok"] is False, f"accepted: {reply.text[:200]}"


@pytest.mark.parametrize("channel", ["prices", "prices/", "signals", "signals/"])
def test_websocket(server, api, channel):
    """Live WebSocket accepts a logged-in browser and sends data"""
    async def run():
        cookie = f"session={api.cookies['session']}"
        async with websockets.connect(f"ws://127.0.0.1:{server.port}/ws/{channel}",
                                      additional_headers={"Cookie": cookie}) as ws:
            return json.loads(await asyncio.wait_for(ws.recv(), 45))

    message = asyncio.run(run())
    assert message["type"] == channel.strip("/")


@pytest.mark.severity("Critical")
def test_websocket_needs_login(server):
    """WebSocket refuses a visitor with no session"""
    async def run():
        async with websockets.connect(f"ws://127.0.0.1:{server.port}/ws/prices") as ws:
            await asyncio.wait_for(ws.recv(), 10)

    with pytest.raises(Exception):
        asyncio.run(run())


@pytest.mark.parametrize("job", ["screener", "swing", "nsp", "compare"])
def test_research_job(api, job):
    """A Research button's script starts, finishes and reports success or a readable reason"""
    for _ in range(600):
        if not api.get("/api/research").json()["job"]["running"]:
            break
        time.sleep(0.5)
    assert api.post(f"/api/research/run/{job}").json()["ok"]
    for _ in range(600):
        state = api.get("/api/research").json()["job"]
        if not state["running"]:
            break
        time.sleep(0.5)
    assert not state["running"], "still running after 5 minutes"
    if job == "compare":   # needs a real Angel One login, which the sandbox does not have
        assert state["ok"] is False and state["output"], "failure gave no reason"
    else:
        assert state["ok"], state["output"]
