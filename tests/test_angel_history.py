"""Angel One: no secrets in logs, exact tokens, strict history, honest comparison."""
import json
from datetime import date

import pandas as pd
import pytest
import requests

from src.data import angel_history as ah


def test_failed_login_does_not_log_password_key_or_code(monkeypatch, tmp_path, capfd):
    SmartApi = pytest.importorskip("SmartApi")

    class Reply:
        status_code, headers = 200, {"Content-type": "application/json"}
        content = json.dumps({"status": False, "message": "Invalid totp", "data": None}).encode()
        text = content.decode()

        def json(self):
            return json.loads(self.content)

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(requests, "request", lambda *a, **k: Reply())
    monkeypatch.setattr(requests, "get", lambda *a, **k: Reply())
    api = SmartApi.SmartConnect(api_key="FAKEKEY123")
    try:
        api.generateSession("CLIENT1", "FAKEPASSWORD", "987654")
    except Exception:
        pass
    seen = "".join(capfd.readouterr()) + "".join(p.read_text() for p in tmp_path.rglob("*.log"))
    for secret in ("FAKEKEY123", "FAKEPASSWORD", "987654"):
        assert secret not in seen


MASTER = [dict(exch_seg="NSE", symbol="LT-EQ", token="11483"),
          dict(exch_seg="BSE", symbol="ITC-EQ", token="999"),
          dict(exch_seg="NSE", symbol="ITC-EQ", token="1660"),
          dict(exch_seg="NSE", symbol="ITCHOTELS-EQ", token="5")]


def test_token_lookup_is_exact():
    assert ah.find_token(MASTER, "ITC") == ("NSE", "1660")
    assert ah.find_token(MASTER, "NIFTY50") == ("NSE", "99926000")
    assert ah.find_token(MASTER, "HAL") is None
    assert ah.wrong_tokens(MASTER, {"LT": ("NSE", "1"), "ITC": ("NSE", "1660")}) == {"LT": ("1", "11483")}


class Api:
    def __init__(self, fail=False):
        self.calls, self.fail = [], fail

    def getCandleData(self, params):
        self.calls.append(params)
        if self.fail:
            return {"status": False, "message": "Too many requests", "data": None}
        day = params["todate"][:10]
        return {"status": True, "data": [[f"{day}T00:00:00+05:30", 1, 2, 0.5, 1.5, 10]]}


def test_history_is_fetched_in_chunks_without_today(monkeypatch):
    monkeypatch.setattr(ah.time, "sleep", lambda s: None)
    api = Api()
    df = ah.fetch_daily(api, "NSE", "1660", 4500, today=date(2026, 12, 26))
    assert len(api.calls) == 3 and df.index.max() < pd.Timestamp("2026-12-26")
    assert df.index.is_monotonic_increasing and df.index.is_unique


def test_history_never_falls_back_quietly(monkeypatch):
    monkeypatch.setattr(ah.time, "sleep", lambda s: None)
    with pytest.raises(RuntimeError):
        ah.fetch_daily(Api(fail=True), "NSE", "1660", 100)


def frame(closes):
    idx = pd.bdate_range("2026-01-01", periods=len(closes))
    return pd.DataFrame({"close": closes}, index=idx)


def test_compare_ignores_scale_but_finds_an_unadjusted_split():
    yahoo = frame([100.0, 101, 102, 103, 104])
    same = ah.compare(yahoo * 1.02, yahoo)
    assert same["verdict"] == "MATCH" and same["days_differing"] == 0
    split = ah.compare(frame([200.0, 202, 102, 103, 104]), yahoo)
    assert split["verdict"] == "CHECK" and len(split["split_like"]) == 1
    assert ah.compare(frame([]), yahoo)["verdict"] == "NO DATA"
