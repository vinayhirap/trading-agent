"""My holdings analysis and API. Synthetic prices only."""
from datetime import date

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.portfolio import analysis

IDX = pd.bdate_range("2025-01-01", periods=420)


def frame(start, end):
    return pd.DataFrame({"close": np.linspace(start, end, 420), "volume": 1e6}, index=IDX)


def facts(profit=20.0, results=None):
    info = {"revenueGrowth": .2, "earningsGrowth": .2, "returnOnEquity": .2, "operatingMargins": .2,
            "debtToEquity": 10, "trailingPE": 20}
    return {"info": info, "quarter": {"ended": "2026-09-30", "profit_yoy": profit},
            "next_results": results, "news": []}


HOLD = {"symbol": "ABC", "quantity": 10, "avg_buy_price": 100}


def run(profit=20.0, group=0.0, results=None):
    return analysis.analyse(HOLD, frame(100, 300), frame(100, 110)["close"], facts(profit, results),
                            0.1, group, today=date(2026, 12, 26))


def test_verdict_and_downgrades():
    assert run()["verdict"] == "CAN ADD"
    assert run(profit=-5)["verdict"] == "HOLD"
    assert run(group=0.4)["verdict"] == "HOLD"


def test_check_date_is_after_results_or_in_30_days():
    assert run()["check_on"] == "2027-01-25"
    assert run(results="2027-01-10")["check_on"] == "2027-01-11"


def test_build_flags_group_concentration():
    holdings = [{"symbol": s, "quantity": 1, "avg_buy_price": 100} for s in ("ADANIENT", "ADANIPOWER", "XYZ", "PQR", "LMN")]
    report = analysis.build(holdings, lambda s, d: frame(100, 200), lambda s: facts())
    assert any("Adani group companies are 40%" in w for w in report["warnings"])


def test_api_serves_cache_and_reports_errors(monkeypatch, tmp_path):
    import web.main
    from src.portfolio import web as holdings_web
    monkeypatch.setattr(analysis, "CACHE", tmp_path / "a.json")
    client = TestClient(web.main.app)
    assert client.get("/api/holdings").json() == {"ok": True, "report": None}
    analysis.save({"rows": [], "note": "<script>"})
    assert "<" not in client.get("/api/holdings").json()["report"]["note"]
    monkeypatch.setattr(holdings_web, "refresh", lambda: (_ for _ in ()).throw(RuntimeError("no data")))
    assert client.post("/api/holdings/refresh").json() == {"ok": False, "error": "no data"}
    assert client.get("/holdings").status_code == 200


def test_news_feed_is_parsed_newest_first():
    xml = b"""<rss><channel>
    <item><title>Old</title><link>https://a.example</link><pubDate>Mon, 07 Dec 2026 05:00:00 GMT</pubDate></item>
    <item><title>New</title><link>https://b.example</link><pubDate>Tue, 22 Dec 2026 05:00:00 GMT</pubDate></item>
    </channel></rss>"""
    assert [(n["title"], n["date"]) for n in analysis.parse_news(xml)] == [("New", "2026-12-22"), ("Old", "2026-12-07")]


def test_results_fall_back_to_the_summary():
    got = analysis._quarter_from_info({"earningsQuarterlyGrowth": -0.12, "revenueGrowth": 0.08,
                                       "mostRecentQuarter": 1790726400})
    assert got == {"ended": "2026-09-30", "profit_yoy": -12.0, "sales_yoy": 8.0}
    assert analysis._quarter_from_info({}) is None


def test_lenders_are_not_scored_on_debt_rules():
    data = facts()
    data["info"].update(industry="Credit Services", debtToEquity=700, returnOnEquity=0.01,
                        revenueGrowth=0, earningsGrowth=0, operatingMargins=0, trailingPE=90)
    row = analysis.analyse(HOLD, frame(300, 100), frame(100, 110)["close"], data, 0.1, 0.0)
    assert row["verdict"] == "HOLD, DON'T ADD"
    assert [p for p in row["pillars"] if p["name"] == "Fundamentals"][0]["state"] == "unknown"


@pytest.mark.parametrize("symbol,company,good,bad", [
    ("HUDCO", "Housing & Urban Development Corporation Limited", "HUDCO signs MoU", "Seoul housing agency takes applications"),
    ("IRFC", "Indian Railway Finance Corporation Limited", "IRFC pays dividend", "4 Indian Railway Stocks to watch"),
    ("OLAELEC", "Ola Electric Mobility Limited", "Ola Electric shares fall", "Ola Cabs operator defaults on loan"),
    ("ICICIAMC", "ICICI Prudential Asset Management Company Limited", "ICICI Prudential AMC results", "Top 10 portfolio services"),
    ("AKASH", "Akash Infra-Projects Limited", "Akash Infra Projects court order", "Akash Institute opens centre"),
])
def test_news_must_name_the_company(symbol, company, good, bad):
    items = [{"title": good}, {"title": bad}, {"title": f"{company} Share Price today"}]
    assert [n["title"] for n in analysis.relevant(items, symbol, company)] == [good]


def test_serious_headlines_are_flagged():
    news = [{"title": "GTL Infrastructure faces CIRP application over default"},
            {"title": "Eternal gets GST demand notice"}]
    assert analysis.red_flags(news) == [news[0]["title"]]


def test_downloads_overlap_and_keep_each_share_with_its_own_data():
    import threading
    import time
    running, peak, lock = [0], [0], threading.Lock()

    def slow_daily(symbol, days):
        with lock:
            running[0] += 1
            peak[0] = max(peak[0], running[0])
        time.sleep(0.05)
        with lock:
            running[0] -= 1
        return frame(100, 100 + (int(symbol[1:]) * 10 if symbol != "NIFTY50" else 10))

    holdings = [{"symbol": f"S{i}", "quantity": 1, "avg_buy_price": 100} for i in range(1, 9)]
    report = analysis.build(holdings, slow_daily, lambda s: facts())
    assert 1 < peak[0] <= analysis.WORKERS
    assert {r["symbol"]: r["price"] for r in report["rows"]} == {f"S{i}": 100.0 + i * 10 for i in range(1, 9)}


def test_pages_show_which_rules_failed():
    import web.main
    client = TestClient(web.main.app)
    for page in ("/holdings", "/scanner"):
        assert "Tested and failed" in client.get(page).text
