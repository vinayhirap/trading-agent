"""Groww holdings sync. No network, no real keys."""
import pytest

from scripts import review_portfolio
from src.portfolio import groww_api

SECRET = "JBSWY3DPEHPK3PXP"


class Reply:
    def __init__(self, body, status=200):
        self.status_code, self.body = status, body

    def json(self):
        return self.body


@pytest.fixture
def keys(monkeypatch, tmp_path):
    monkeypatch.setattr(groww_api, "ENV_FILE", tmp_path / ".env")
    monkeypatch.setenv("GROWW_TOTP_TOKEN", "tok-private")
    monkeypatch.setenv("GROWW_TOTP_SECRET", SECRET)


def test_fetch_maps_holdings(keys, monkeypatch):
    sent = {}

    def post(url, **kw):
        sent["post"] = (url, kw["json"]["key_type"], kw["headers"]["Authorization"])
        return Reply({"token": "access"})

    def get(url, **kw):
        sent["get"] = (url, kw["headers"]["Authorization"])
        return Reply({"status": "SUCCESS", "payload": {"holdings": [
            {"trading_symbol": "ABC-EQ", "quantity": 10, "average_price": 100},
            {"trading_symbol": "SOLD", "quantity": 0, "average_price": 5}]}})

    monkeypatch.setattr(groww_api.requests, "post", post)
    monkeypatch.setattr(groww_api.requests, "get", get)
    assert groww_api.fetch_holdings() == [
        {"symbol": "ABC", "name": "ABC", "quantity": 10.0, "avg_buy_price": 100.0}]
    assert sent["post"] == (f"{groww_api.BASE}/token/api/access", "totp", "Bearer tok-private")
    assert sent["get"] == (f"{groww_api.BASE}/holdings/user", "Bearer access")


def test_errors_do_not_leak_secrets(keys, monkeypatch):
    monkeypatch.setattr(groww_api.requests, "post",
                        lambda *a, **k: Reply({"error": "tok-private"}, 401))
    with pytest.raises(groww_api.GrowwError) as err:
        groww_api.fetch_holdings()
    assert "401" in str(err.value) and "tok-private" not in str(err.value) and SECRET not in str(err.value)


@pytest.mark.parametrize("result", [[], groww_api.GrowwError("down")])
def test_failed_sync_keeps_saved_holdings(monkeypatch, result):
    class Saved:
        _holdings = ["old"]

        def _save(self):
            raise AssertionError("must not write")

    def fake():
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr(review_portfolio, "fetch_holdings", fake)
    saved = Saved()
    with pytest.raises(SystemExit):
        review_portfolio.sync_groww(saved)
    assert saved._holdings == ["old"]
