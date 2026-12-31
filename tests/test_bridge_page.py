import json

import pytest

from src.integrations import alerts as store
from src.integrations import forward, web

LIMITS = forward.Limits(25000)


@pytest.mark.parametrize("name,text", [("alerts.jsonl", "123\n"), ("alerts.jsonl", '{"strategy":"x"}\n'),
                                       ("nifty.csv", "junk\n"), ("angel_account.json", "[]"),
                                       ("refused.json", "5")])
def test_a_damaged_file_does_not_take_the_page_down(tmp_path, name, text):
    (tmp_path / name).write_text(text)
    assert web.snapshot(tmp_path, tmp_path, LIMITS)["account"] is None


def test_old_list_is_marked_stale(tmp_path):
    (tmp_path / "surveillance.json").write_text(json.dumps({"asm": {"day": "2020-01-01", "items": []}}))
    assert all(row["stale"] for row in web.snapshot(tmp_path, tmp_path, LIMITS)["lists"])


def test_refusals_are_kept_capped_and_shown(tmp_path):
    for n in range(store.KEEP_REFUSED + 5):
        store.log_refused(f"reason {n}", tmp_path)
    assert len(store.read_refused(tmp_path)) == store.KEEP_REFUSED
    assert web.snapshot(tmp_path, tmp_path, LIMITS)["refused"][0]["reason"] == f"reason {store.KEEP_REFUSED + 4}"


def test_receiver_records_why_without_the_request(tmp_path):
    from starlette.testclient import TestClient

    from src.integrations.tradingview import create_app
    app = create_app("s" * 32, tmp_path, tmp_path, LIMITS, send=lambda t: True, check_ip=False)
    assert TestClient(app).post("/tv", content=b'{"secret":"guess-123"}').status_code == 401
    saved = (tmp_path / "refused.json").read_text()
    assert "wrong secret" in saved and "guess-123" not in saved
