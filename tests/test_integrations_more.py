import json
from datetime import date, datetime, timedelta, timezone

import pandas as pd
from fastapi.testclient import TestClient

from src.integrations import alerts as store
from src.integrations import angel_account, forward, intraday, surveillance
from src.integrations import web as bridge_web
from src.integrations.tradingview import create_app

SECRET = "s" * 40
LIMITS = forward.Limits(25000)
SENT = datetime(2026, 1, 5, 4, 32, tzinfo=timezone.utc)          # 10:02 IST


def alert(sent=SENT, **kw):
    d = {"secret": SECRET, "strategy": "s1", "action": "buy", "symbol": "ABC", "exchange": "NSE",
         "price": 100, "stop": 95, "sent": sent.isoformat(), **kw}
    return store.parse(json.dumps(d).encode(), SECRET, sent)


class Reply:
    def __init__(self, data, code=200):
        self.data, self.status_code = data, code

    def json(self):
        return self.data


class Session:
    def __init__(self, replies):
        self.replies, self.headers = replies, {}

    def get(self, url, timeout):
        return next((v for k, v in self.replies.items() if k in url), Reply({}))


FEEDS = {"reportASM": Reply({"longterm": {"data": [{"symbol": "BAD"}]}, "shortterm": {"data": [{"symbol": "M&M"}]}}),
         "reportGSM": Reply([{"symbol": "JUNK"}]),
         "event-calendar": Reply([{"symbol": "ABC", "purpose": "Financial Results", "date": "09-Jan-2026"},
                                  {"symbol": "DIV", "purpose": "Dividend", "date": "09-Jan-2026"}])}


def test_surveillance_flags_lists_and_results(tmp_path):
    status = surveillance.refresh(tmp_path, Session(FEEDS), date(2026, 1, 5))
    assert set(status.values()) == {"ok"}
    assert "ASM" in surveillance.check("M_M", "2026-01-05", tmp_path)["reject"][0]
    assert "GSM" in surveillance.check("JUNK", "2026-01-05", tmp_path)["reject"][0]
    assert "Results due 09 Jan" in surveillance.check("ABC", "2026-01-05", tmp_path)["warn"][0]
    assert surveillance.check("DIV", "2026-01-05", tmp_path) == {"reject": [], "warn": []}


def test_missing_old_or_failed_lists_are_never_clean(tmp_path):
    assert "NOT CHECKED" in surveillance.check("ABC", "2026-01-05", tmp_path)["warn"][0]
    surveillance.refresh(tmp_path, Session(FEEDS), date(2026, 1, 5))
    assert "NOT CHECKED" in surveillance.check("ABC", "2026-01-20", tmp_path)["warn"][0]
    status = surveillance.refresh(tmp_path, Session({"report": Reply({}, 403)}), date(2026, 1, 6))
    assert status["asm"] == "HTTP 403" and status["events"] == "no records in the reply"
    assert surveillance.check("BAD", "2026-01-06", tmp_path)["reject"]          # older copy kept


def test_hand_downloaded_csv_is_read(tmp_path):
    (tmp_path / "nse_manual").mkdir()
    (tmp_path / "nse_manual" / "asm.csv").write_text("SYMBOL ,STAGE\nXYZ,I\n")
    today = datetime.now(store.IST).date().isoformat()
    assert surveillance.check("XYZ", today, tmp_path)["reject"]


def test_listed_share_is_refused_on_the_phone_and_not_scored(tmp_path):
    now = datetime.now(timezone.utc)
    surveillance.refresh(tmp_path, Session(FEEDS), now.astimezone(store.IST).date())
    sent = []
    app = create_app(secret=SECRET, data_dir=tmp_path, nse_dir=tmp_path, limits=LIMITS,
                     send=lambda t: sent.append(t) or True)
    body = {"secret": SECRET, "strategy": "s1", "action": "buy", "symbol": "BAD", "exchange": "NSE",
            "price": 100, "stop": 95, "sent": now.isoformat()}
    assert TestClient(app).post("/tv", json=body).text == "ok"
    assert "DO NOT TAKE" in sent[0] and "ASM" in sent[0]
    days = pd.bdate_range("2026-01-05", periods=2)
    books = forward.replay(store.read_alerts(tmp_path), {"BAD": pd.DataFrame()}, list(days), LIMITS)
    assert books["s1"]["skipped"][0][1] == "under NSE surveillance"


class Angel:
    calls: list = []

    def allholding(self):
        self.calls.append("allholding")
        return {"status": True, "data": {"holdings": [{"tradingsymbol": "ITC-EQ", "quantity": 2, "t1quantity": 1,
                                                       "averageprice": 400, "ltp": 410}]}}

    def rmsLimit(self):
        self.calls.append("rmsLimit")
        return {"status": True, "data": {"availablecash": "1234.5"}}

    def position(self):
        self.calls.append("position")
        return {"status": True, "data": None}

    def getCandleData(self, params):
        base = f"{params['fromdate'][:10]}T"
        return {"status": True, "data": [[base + t + ":00+05:30", o, h, lo, c, 1] for t, o, h, lo, c in DAY]}


def test_account_is_read_only_and_saved(tmp_path):
    api = Angel()
    acc = angel_account.sync(tmp_path, api)
    assert api.calls == ["allholding", "rmsLimit", "position"]
    assert acc["cash"] == 1234.5 and acc["holdings"][0]["symbol"] == "ITC" and acc["holdings"][0]["pnl"] == 30
    assert angel_account.load(tmp_path) == acc


DAY = [("10:00", 99, 100, 98, 99), ("10:05", 101, 102, 100, 101), ("10:10", 102, 103, 101, 102),
       ("15:15", 104, 105, 103, 104)]
MASTER = [{"exch_seg": "NSE", "symbol": "ABC-EQ", "token": "1"}]


def score(tmp_path, rows, *alerts):
    global DAY
    old, DAY = DAY, rows
    try:
        stats = intraday.fetch_missing(list(alerts), Angel(), MASTER, tmp_path,
                                       now=datetime(2026, 1, 6, 9, tzinfo=store.IST), pause=0)
    finally:
        DAY = old
    assert not stats["failed"]
    return intraday.replay(list(alerts), LIMITS, tmp_path)["s1"]


def test_intraday_enters_on_the_next_bar_and_squares_off(tmp_path):
    t = score(tmp_path, DAY, alert(product="intraday"))["trades"][0]
    assert t["entry_date"].strftime("%H:%M") == "10:05"          # not the 10:00 bar already running
    assert t["why"] == "square off" and t["exit"] == 104 * 0.9995 and t["net"] > 0


def test_intraday_stop_and_exit_alert(tmp_path):
    t = score(tmp_path, [DAY[1], ("10:10", 101, 101, 94, 95), DAY[3]], alert(product="intraday"))["trades"][0]
    assert t["why"] == "stop" and -500 <= t["net"] < 0
    out = alert(SENT + timedelta(minutes=6), product="intraday", action="exit")
    other = tmp_path / "b"
    other.mkdir()
    t = score(other, DAY, alert(product="intraday"), out)["trades"][0]
    assert t["why"] == "exit alert" and t["exit"] == 102 * 0.9995


def test_intraday_is_kept_out_of_the_daily_test_and_half_days_are_not_cached(tmp_path):
    a = alert(product="intraday")
    assert forward.replay([a], {}, [], LIMITS) == {}
    stats = intraday.fetch_missing([a], Angel(), MASTER, tmp_path, now=datetime(2026, 1, 5, 11, tzinfo=store.IST))
    assert stats["saved"] == 0 and "waiting" in intraday.replay([a], LIMITS, tmp_path)["s1"]["skipped"][0][1]


def test_dashboard_page_and_data(tmp_path, monkeypatch):
    store.save_alert(alert(product="intraday"), tmp_path)
    d = bridge_web.snapshot(tmp_path, tmp_path, LIMITS)
    assert d["strategies"][0]["name"] == "s1 (intraday)" and d["alerts"][0]["symbol"] == "ABC"
    assert SECRET not in json.dumps(d)
    from web.main import app
    monkeypatch.setattr(bridge_web, "snapshot", lambda: d)
    c = TestClient(app)
    assert "TradingView test" in c.get("/bridge").text
    assert c.get("/api/bridge").json()["ok"]


def test_intraday_phone_check_sizes_with_intraday_charges(tmp_path):
    sent = []
    app = create_app(secret=SECRET, data_dir=tmp_path, nse_dir=tmp_path, limits=LIMITS,
                     send=lambda t: sent.append(t) or True)
    now = datetime.now(timezone.utc).isoformat()
    for symbol in ("AAA", "BBB", "CCC", "DDD"):
        TestClient(app).post("/tv", json={"secret": SECRET, "strategy": "s1", "action": "buy", "symbol": symbol,
                                          "product": "intraday", "exchange": "NSE", "price": 100, "stop": 95,
                                          "sent": now})
    assert "Up to" in sent[2] and "DO NOT TAKE" in sent[3]


def test_nifty_comparison_decides_the_verdict(tmp_path):
    from src.integrations import benchmark
    days = pd.bdate_range("2025-06-02", periods=200)
    benchmark.refresh(tmp_path, lambda: pd.DataFrame({"close": [20000 + i * 10 for i in range(200)]}, index=days))
    market = benchmark.load(tmp_path)
    trades = [{"symbol": "A", "entry_date": days[i], "exit_date": days[i + 2], "net": 10.0, "charges": 1.0}
              for i in range(1, 151, 3)]
    book = {"trades": trades, "skipped": []}
    s = forward.summary(book, 25000, market)
    assert s["nifty"] > s["return"] > 0 and s["verdict"] == "FAILED: holding NIFTY 50 did better"
    for t in trades:
        t["net"] = 100.0
    assert forward.summary(book, 25000, market)["verdict"].startswith("beats NIFTY 50")
    assert "not compared" in forward.summary(book, 25000)["verdict"]
    assert benchmark.hold_return(market, days[1], days[-1] + pd.Timedelta(days=30), 25000) is None


def test_unreadable_results_feed_is_not_ok(tmp_path):
    odd = {**FEEDS, "event-calendar": Reply([{"symbol": "ABC", "meetingOn": "09-Jan-2026"}])}
    status = surveillance.refresh(tmp_path, Session(odd), date(2026, 1, 5))
    assert "not recognised" in status["events"]
    assert "NOT CHECKED: results dates." in surveillance.check("ABC", "2026-01-05", tmp_path)["warn"]
