"""Research page: run jobs and read results without a terminal."""
import json
import os
import sys
import time
from datetime import datetime, timedelta

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from scripts import nsp_backtest, screener, swing
from src import research_auto, research_ui
from web.main import app


REMEMBER = research_ui._remember
NOTE = research_ui._note


@pytest.fixture(autouse=True)
def _leave_the_real_run_status_alone(monkeypatch):
    monkeypatch.setattr(research_ui, "_remember", lambda: None)
    monkeypatch.setattr(research_ui, "_note", lambda *a: None)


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


def test_offline_screen_keeps_the_last_good_report(tmp_path, monkeypatch):
    (tmp_path / "data").mkdir()
    saved = tmp_path / "data" / "screener_detail.json"
    saved.write_text("old")
    monkeypatch.setattr(screener, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["screener"])
    for fetch in (lambda s: {}, lambda s: (_ for _ in ()).throw(ConnectionError())):
        monkeypatch.setattr(screener, "fetch", fetch)
        with pytest.raises(SystemExit):
            screener.main()
        assert saved.read_text() == "old"


def test_text_or_infinite_numbers_count_as_missing():
    assert screener.detail("LT", {"trailingPE": "Infinity"})["checks"][5]["state"] == "missing"
    assert screener.score({"trailingPE": "n/a", "returnOnEquity": "0.2"}) == (2, 1)


@pytest.mark.parametrize("start, kept, passed", [("2026-10-30", True, False), ("2025-12-26", False, True)])
def test_nsp_needs_a_year_and_a_short_run_keeps_a_full_report(tmp_path, monkeypatch, start, kept, passed):
    (tmp_path / "data").mkdir()
    saved = tmp_path / "data" / "nsp_backtest.json"
    result = {"from": start, "to": "2026-12-24", "trades": 60, "return_pct": 3, "buy_and_hold_pct": 1,
              "expectancy_rs": 5, "trade_list": [], "monthly_net_rs": {}}
    monkeypatch.setattr(nsp_backtest, "__file__", str(tmp_path / "scripts" / "x.py"))
    monkeypatch.setattr(nsp_backtest, "download", lambda *a: pd.DataFrame(index=pd.DatetimeIndex([start, "2026-12-24"])))
    monkeypatch.setattr(nsp_backtest, "prepare", lambda raw: raw)
    monkeypatch.setattr(nsp_backtest, "signals", lambda df: [])
    monkeypatch.setattr(nsp_backtest, "simulate", lambda *a: dict(result))
    monkeypatch.setattr(sys, "argv", ["nsp"])
    nsp_backtest.main()
    assert json.loads(saved.read_text())["passed"] is passed
    if kept:        # no full report yet: the short one is saved, marked as such
        assert json.loads(saved.read_text())["enough_history"] is False
        saved.write_text(json.dumps({"from": "2025-12-26", "to": "2026-12-24"}))
        with pytest.raises(SystemExit):
            nsp_backtest.main()
        assert "passed" not in json.loads(saved.read_text())


def test_swing_gives_no_verdict_when_most_shares_are_missing(monkeypatch):
    days = pd.bdate_range("2022-01-03", periods=600)
    frame = pd.DataFrame(1.0, index=days, columns=["open", "high", "low", "close", "volume"])
    monkeypatch.setattr(swing, "daily", lambda s, d: frame if s in ("NIFTY50", "RELIANCE") else frame.iloc[:0])
    monkeypatch.setattr(sys, "argv", ["swing"])
    monkeypatch.setattr(swing, "quiet", lambda: None)
    with pytest.raises(SystemExit, match="shares loaded"):
        swing.main()


def test_swing_extras():
    days = pd.bdate_range("2022-01-03", periods=300)
    flat = pd.Series(100.0, index=days)
    out = swing.extras(flat, flat, [{"pnl": 30, "reason": "stop"}, {"pnl": -10, "reason": "stop"}])
    assert out["profit_factor"] == 3 and out["exits"] == {"stop": 2} and out["curve"]["rule"][-1] == 100
    assert swing.extras(flat, flat, [])["profit_factor"] is None


def test_unreadable_report_is_not_called_never_run(tmp_path):
    bad = tmp_path / "x.json"
    bad.write_text("{half")
    assert research_ui._report(bad) == {"error": True}
    assert research_ui._report(tmp_path / "none.json") is None


def test_page_names_every_position_size():
    from src.research import factors
    page = (research_ui.ROOT / "web" / "templates" / "research.html").read_text(encoding="utf-8")
    labels = page.split("const SIZING = {")[1].split("}")[0]
    assert all(f"{size}:" in labels for size in [*factors.SIZING, "rules"])


def test_nsp_refuses_candles_with_a_hole():
    days = pd.bdate_range("2026-01-01", "2026-12-24")
    nsp_backtest.check_complete(days)
    with pytest.raises(SystemExit, match="missing"):
        nsp_backtest.check_complete(days[(days < "2026-03-01") | (days > "2026-05-01")])
    with pytest.raises(SystemExit, match="missing"):
        nsp_backtest.check_complete(days, pd.Timestamp("2027-02-01").to_pydatetime())


def test_universe_from_an_older_store_is_refused():
    from src.data import nse_store, nse_universe

    def store(rows):
        table = pd.DataFrame(rows, columns=["symbol", "isin", "date"])
        table["date"] = pd.to_datetime(table["date"])
        table["sid"] = nse_store.assign_ids(table)
        return table

    old = store([("INFY", "INE1", "2026-12-24"), ("TCS", "INE2", "2026-12-24")])
    universe = old.rename(columns={"date": "as_of"})[["as_of", "sid", "symbol"]]
    nse_universe.check_matches(universe, old)
    new = store([("INFY", "INE1", "2026-12-24"), ("TCS", "INE2", "2026-12-24"), ("AAA", "INE9", "2026-12-28")])
    with pytest.raises(SystemExit, match="does not match"):
        nse_universe.check_matches(universe, new)


def test_an_old_shortlist_is_scored_against_all_shares(tmp_path):
    days = pd.bdate_range("2026-01-01", "2026-06-01")
    names = [f"S{i}" for i in range(8)]
    closes = {n: pd.Series(100.0, index=days) for n in names}
    for n in names[:5]:
        closes[n].iloc[-1] = 110.0
    for day in ("2026-03-02", "2026-05-25"):
        (tmp_path / f"{day}.csv").write_text("symbol,points,max,close\n" + "".join(f"{n},1,1,1\n" for n in names))
    out = screener.track_record(tmp_path, closes, days[-1].date())
    assert len(out) == 1 and out[0]["date"] == "2026-03-02"          # the newer list is under 30 days old
    assert out[0]["top_pct"] == 10.0 and out[0]["all_pct"] == pytest.approx(6.25, abs=0.06)


def test_the_last_run_survives_a_restart(tmp_path, monkeypatch):
    monkeypatch.setattr(research_ui, "DATA", tmp_path)
    monkeypatch.setattr(research_ui, "_job", {**research_ui._job, "name": "nsp", "running": True})
    REMEMBER()
    back = research_ui._recall()
    assert back["name"] == "nsp" and back["ok"] is False and not back["running"]
    (tmp_path / "research_job.json").write_text("{half")
    assert research_ui._recall() == {}


def test_auto_run_picks_only_what_is_due(tmp_path, monkeypatch):
    monkeypatch.setattr(research_ui, "DATA", tmp_path)
    night = datetime(2027, 1, 4, 20, 0, tzinfo=research_auto.IST)
    assert research_auto.due(night, {}) == "compare"                     # nothing saved yet
    noon = night.replace(hour=12)
    assert research_auto.due(noon, {}) == "screener"                     # Angel One jobs wait for the close
    recent = {"compare": {"at": night.isoformat()}}
    assert research_auto.due(night, recent) == "screener"                # not retried for six hours
    for name, (_, out) in research_ui.JOBS.items():
        path = tmp_path / out
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"all": {"universe_checked": True}, "rules": {"universe_checked": True}}))
        os.utime(path, (night.timestamp(), night.timestamp()))
    assert research_auto.due(night, {}) is None
    assert research_auto.due(night + timedelta(days=8), {}) == "compare"
    (tmp_path / "momentum_nse_report.json").write_text('{"rules": {}}')
    assert research_auto.due(night, {}) == "momentum"                    # an unchecked report is redone


@pytest.mark.parametrize("fails, ran, ok", [
    ("", ["nse_sync", "nse_universe", "swing_nse"], True),
    ("nse_sync", ["nse_sync", "nse_universe", "swing_nse"], True),
    ("nse_universe", ["nse_sync", "nse_universe"], False)])
def test_nse_tests_prepare_their_own_data(monkeypatch, fails, ran, ok):
    seen = []

    def step(argv):
        name = argv[0].split("/")[-1][:-3]
        seen.append(name)
        return name != fails, "out"

    monkeypatch.setattr(research_ui, "_step", step)
    monkeypatch.setattr(research_ui, "_job", dict(research_ui._job))
    research_ui._run("swing_nse")
    assert seen == ran and research_ui._job["ok"] is ok
    assert ("download failed" in research_ui._job["output"]) == (fails == "nse_sync")


def test_each_run_is_noted(tmp_path, monkeypatch):
    monkeypatch.setattr(research_ui, "DATA", tmp_path)
    NOTE("nsp", False, "boom")
    assert research_ui.tries()["nsp"]["ok"] is False
    (tmp_path / "research_auto.json").write_text("{half")
    assert research_ui.tries() == {}
