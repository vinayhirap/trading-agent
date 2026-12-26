import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from web import auth
from web.main import app

PASSWORD = "correct-horse-battery"


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(auth, "ITERATIONS", 1000)
    monkeypatch.setitem(auth._failures, "count", 0)
    monkeypatch.setitem(auth._failures, "until", 0.0)
    monkeypatch.setattr("config.settings.settings.DASHBOARD_API_KEY", None)
    return TestClient(app, follow_redirects=False)


def login(client, password=PASSWORD, confirm=PASSWORD):
    return client.post("/login", data={"password": password, "confirm": confirm})


def test_everything_is_closed_without_a_session(client):
    for path in ("/", "/trade", "/docs", "/openapi.json"):
        assert client.get(path).headers["location"] == "/login"
    assert client.get("/api/portfolio").status_code == 401
    assert client.post("/api/trade/execute", json={}).status_code == 401
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/ws/prices") as ws:
            ws.receive_text()


def test_setup_stores_a_hash_and_logs_in(client):
    assert login(client, "short", "short").status_code == 400
    assert login(client, confirm="different-one").status_code == 400
    assert not auth.AUTH_PATH.exists()
    res = login(client)
    assert res.status_code == 303 and "httponly" in res.headers["set-cookie"].lower()
    assert PASSWORD not in auth.AUTH_PATH.read_text()
    assert client.get("/").status_code == 200


def test_wrong_password_locks_after_five_tries(client):
    auth.set_password(PASSWORD)
    for _ in range(5):
        assert login(client, "wrong-password").status_code == 401
    assert login(client).status_code == 429


def test_logout_and_forged_cookies(client):
    login(client)
    old = client.cookies.get(auth.COOKIE)
    client.post("/logout")
    client.cookies.set(auth.COOKIE, old)
    assert client.get("/api/portfolio").status_code == 401      # old cookie no longer signed
    client.cookies.set(auth.COOKIE, "9999999999.aa.bb")
    assert client.get("/api/portfolio").status_code == 401


def test_other_websites_cannot_open_the_socket(client):
    login(client)
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/ws/prices", headers={"origin": "http://evil.example"}) as ws:
            ws.receive_text()
