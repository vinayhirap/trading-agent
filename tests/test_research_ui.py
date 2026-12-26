"""Research page: run jobs and read results without a terminal."""
import time

from fastapi.testclient import TestClient

from scripts import screener
from src import research_ui
from web.main import app


def test_banks_are_not_marked_on_debt_and_margin():
    info = dict(revenueGrowth=0.2, earningsGrowth=0.2, returnOnEquity=0.2, debtToEquity=900,
                operatingMargins=0.0, trailingPE=20, above_200dma=True, return_12m=0.2)
    bank, maker = screener.detail("ICICIBANK", info), screener.detail("LT", info)
    assert (bank["points"], bank["max"]) == (9, 9)
    assert (maker["points"], maker["max"]) == (9, 11)
    missing = screener.detail("LT", {})
    assert missing["points"] == 0 and all(c["state"] == "missing" for c in missing["checks"])


def test_page_and_reports_load_when_nothing_has_run(tmp_path, monkeypatch):
    monkeypatch.setattr(research_ui, "DATA", tmp_path)
    client = TestClient(app)
    assert client.get("/research").status_code == 200
    body = client.get("/api/research").json()
    assert body["ok"] and set(body["reports"]) == set(research_ui.JOBS)
    assert all(v is None for v in body["reports"].values())


def test_only_listed_jobs_run_one_at_a_time(monkeypatch):
    client = TestClient(app)
    assert not client.post("/api/research/run/rm").json()["ok"]
    monkeypatch.setattr(research_ui, "JOBS", {"screener": (["-c", "import time; time.sleep(1); print('done')"], "x.json")})
    assert client.post("/api/research/run/screener").json()["ok"]
    assert not client.post("/api/research/run/screener").json()["ok"]
    for _ in range(100):
        job = research_ui.state()
        if not job["running"]:
            break
        time.sleep(0.1)
    assert job["ok"] is True and "done" in job["output"]


def test_another_website_cannot_start_a_job():
    reply = TestClient(app).post("/api/research/run/screener", headers={"origin": "http://evil.example"})
    assert reply.status_code == 403
