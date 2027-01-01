"""Charts page: symbol coverage, candle cleaning, fallback behaviour and indicator maths. No network."""
import json
import re
import shutil
import subprocess
from pathlib import Path

import pandas as pd
import pytest

import web.candles as candles
import web.pine_watch as watch
from src.data import angel_candles
from src.data.models import Interval

ROOT = Path(__file__).resolve().parent.parent
PAGE = (ROOT / "web/templates/charts.html").read_text(encoding="utf-8")


@pytest.fixture(autouse=True)
def empty_cache(monkeypatch, tmp_path):
    candles._cache.clear()
    monkeypatch.setattr(watch, "FOLDER", tmp_path)       # never the owner's script or Telegram


def frame(times, **columns):
    index = pd.DatetimeIndex(pd.to_datetime(times, utc=True))
    values = {"open": 10.0, "high": 12.0, "low": 9.0, "close": 11.0, "volume": 5.0, **columns}
    return pd.DataFrame(values, index=index)


def broken(*a):
    raise RuntimeError("Angel One sent no candles")


def test_every_symbol_with_candles_is_in_the_picker():
    block = re.search(r"const GROUPS = \{(.*?)\n\};", PAGE, re.S).group(1)
    listed = {s for group in re.findall(r"\[(.*?)\]", block) for s in re.findall(r'"([^"]+)"', group)}
    assert listed == candles.symbols()


def test_every_symbol_the_paper_account_trades_has_a_chart():
    common = (ROOT / "web/static/js/app.js").read_text(encoding="utf-8")
    block = re.search(r"const PAPER_SYMS = \[(.*?)\]", common, re.S).group(1)
    assert set(re.findall(r'"([^"]+)"', block)) <= candles.symbols()


def test_page_names_do_not_clash_with_the_shared_script():
    shared = (ROOT / "web/static/js/app.js").read_text(encoding="utf-8")
    top = re.compile(r"^(?:const|let|(?:async )?function) (\w+)", re.M)
    assert not set(top.findall(PAGE)) & set(top.findall(shared))


def test_share_known_only_to_the_nse_list_loads(monkeypatch):
    monkeypatch.setattr(candles, "_angel", lambda *a: frame(["2026-12-24"]))
    assert candles.load("M&M", "1d")["ok"]


def test_impossible_bars_are_dropped(monkeypatch):
    bad = frame(["2026-12-22", "2026-12-23", "2026-12-24"], high=[12.0, 8.0, 12.0], low=[9.0, 9.0, 0.0])
    monkeypatch.setattr(candles, "_angel", lambda *a: bad)
    assert [r["time"] for r in candles.load("TCS", "1d")["candles"]] == ["2026-12-22"]


def test_part_week_at_the_start_of_history_is_dropped(monkeypatch):
    monkeypatch.setattr(candles, "_angel", lambda *a: frame(["2026-12-17", "2026-12-21", "2026-12-22"]))
    assert [r["time"] for r in candles.load("TCS", "1wk")["candles"]] == ["2026-12-21"]


def test_one_failed_request_keeps_the_broker_candles(monkeypatch):
    monkeypatch.setattr(candles, "_angel", lambda *a: frame(["2026-12-24"]))
    assert not candles.load("TCS", "5m")["stale"]
    candles._cache.pop(("TCS", "5m"))
    monkeypatch.setattr(candles, "_angel", broken)
    monkeypatch.setattr(candles, "_yahoo", lambda *a: pytest.fail("switched source"))
    out = candles.load("TCS", "5m")
    assert out["stale"] and out["source"] == "Angel One" and "no candles" in out["note"]


def test_stand_in_candles_are_not_kept_for_long(monkeypatch):
    monkeypatch.setattr(candles, "_angel", broken)
    monkeypatch.setattr(candles, "_yahoo", lambda *a: frame(["2026-12-24"]))
    assert candles.load("TCS", "1d")["source"].startswith("Yahoo")
    assert candles._cache[("TCS", "1d")][1] == candles.FALLBACK_KEEP


def test_a_failing_stand_in_is_reported_not_raised(monkeypatch):
    monkeypatch.setattr(candles, "_angel", broken)
    monkeypatch.setattr(candles, "_yahoo", lambda *a: (_ for _ in ()).throw(ValueError("x")))
    assert not candles.load("TCS", "1d")["ok"]


@pytest.mark.parametrize("symbol,unit", [("NIFTY50", "points"), ("TCS", "rupees"), ("BTC", "US dollars")])
def test_units(symbol, unit):
    assert candles._unit(symbol) == unit


def test_the_chart_library_only_gets_copies_of_the_candles():
    # it rewrites "YYYY-MM-DD" in place, which stopped daily and weekly candles updating
    assert not re.search(r"bars\.(setData\(rows\)|update\(last\))", PAGE)


class Login:
    """Stands in for the feed's login: rejects the token until it is renewed."""

    def __init__(self, renews=True):
        self.logins, self.renews, self._auth_token = 0, renews, "x"
        self._smart_api = self.api(False)

    def api(self, good):
        rows = [["2026-12-24T00:00:00+05:30", 1, 2, 1, 2, 3]]
        reply = {"status": True, "data": rows} if good else {"success": False, "errorCode": "AG8001", "data": ""}
        return type("Api", (), {"getCandleData": lambda self, p: reply})()

    def _authenticate(self):
        self.logins += 1
        self._smart_api = self.api(self.renews)
        return True


def use(monkeypatch, login):
    import src.streaming.angel_one_ticker as feed
    monkeypatch.setattr(feed, "angel_one_ticker", login)
    monkeypatch.setattr(angel_candles, "_last_login", None)
    monkeypatch.setattr(angel_candles, "_quiet_until", 0.0)
    monkeypatch.setattr(angel_candles, "MIN_GAP", 0)


def test_an_expired_login_is_renewed_and_the_request_repeated(monkeypatch):
    login = Login()
    use(monkeypatch, login)
    assert len(angel_candles.fetch("RELIANCE", Interval.D1, 5)) == 1 and login.logins == 1


def test_a_login_that_stays_rejected_is_not_retried_again_and_again(monkeypatch):
    login = Login(renews=False)
    use(monkeypatch, login)
    for _ in range(3):
        with pytest.raises(RuntimeError, match="expired"):
            angel_candles.fetch("RELIANCE", Interval.D1, 5)
    assert login.logins == 1


@pytest.mark.skipif(not shutil.which("node"), reason="Node.js is not installed")
@pytest.mark.parametrize("instrument,side", [("BUY PUT", "sell"), ("BUY CALL", "buy"), ("SELL", "sell"),
                                             ("BUY", "buy"), ("HOLD", "hold")])
def test_signal_colour(instrument, side):
    shared = (ROOT / "web/static/js/app.js").read_text(encoding="utf-8")
    body = re.search(r"^function verdict\(s\).*?^}", shared, re.M | re.S).group(0)
    script = f"{body}\nconsole.log(verdict({{price: 1, recommended_instrument: {json.dumps(instrument)}}}).side)"
    assert subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True).stdout.strip() == side


def test_every_interval_has_a_button_and_a_length():
    buttons = set(re.findall(r'data-tf="(\w+)"', PAGE))
    assert buttons == set(candles.SPANS)
    lengths = set(re.findall(r'"(\w+)": \d+', re.search(r"const SECONDS = \{(.*?)\}", PAGE).group(1)))
    assert buttons - {"1d", "1wk"} == lengths


def test_one_minute_candles_load(monkeypatch):
    monkeypatch.setattr(candles, "_angel", lambda *a: frame(["2026-12-24 04:00", "2026-12-24 04:01"]))
    first, second = candles.load("TCS", "1m")["candles"]
    assert second["time"] - first["time"] == 60


@pytest.mark.parametrize("symbol,shown", [("NIFTY50", 1), ("GOLD", 2)])
def test_closing_auction_candles_are_left_off_share_and_index_charts(monkeypatch, symbol, shown):
    monkeypatch.setattr(candles, "_angel", lambda *a: frame(["2026-12-24 09:55", "2026-12-24 10:00"]))
    monkeypatch.setattr(candles, "_contract", lambda s: "")
    out = candles.load(symbol, "5m")
    assert len(out["candles"]) == shown and ("auction" in out["note"]) is (shown == 1)


def test_daily_candles_are_never_cut(monkeypatch):
    monkeypatch.setattr(candles, "_angel", lambda *a: frame(["2026-12-24 10:00"]))
    assert len(candles.load("TCS", "1d")["candles"]) == 1


@pytest.mark.parametrize("failures,works", [(1, True), (2, True), (3, False)])
def test_a_reply_without_data_is_asked_for_again(monkeypatch, failures, works):
    class DataException(Exception):
        pass

    login, calls = Login(), []
    good = login.api(True).getCandleData(None)

    def answer(self, request):
        calls.append(1)
        if len(calls) <= failures:
            raise DataException("Too many requests")
        return good

    login._smart_api = type("Api", (), {"getCandleData": answer})()
    use(monkeypatch, login)
    monkeypatch.setattr(angel_candles, "RETRY_WAITS", (0, 0))
    if works:
        assert len(angel_candles.fetch("RELIANCE", Interval.D1, 5)) == 1
    else:
        with pytest.raises(RuntimeError, match="request limit"):
            angel_candles.fetch("RELIANCE", Interval.D1, 5)
    assert len(calls) == min(failures + 1, 3) and login.logins == 0


@pytest.mark.skipif(not shutil.which("node"), reason="Node.js is not installed")
def test_empty_pine_drawings_are_skipped():
    path = json.dumps(str(ROOT / "web/static/js/pine-run.js"))
    script = f"""
const P = require({path});
const all = v => ({{data: [{{value: v}}]}});
const nan = NaN;
const out = P.collect({{
  __boxes__: all([{{left: nan, right: nan, top: nan, bottom: nan}}, {{left: 0, right: 1, top: 2, bottom: 1}}]),
  __lines__: all([{{x1: nan, x2: nan, y1: 1, y2: 1}}, {{x1: undefined, x2: 1, y1: 1, y2: 1}}]),
  __labels__: all([{{x: nan, y: 1, text: "Premium"}}, {{x: nan, y: nan}}]),
}}, [{{time: 1}}, {{time: 2}}]);
console.log(JSON.stringify([out.drawings.boxes.length, out.drawings.lines.length, out.drawings.labels.length]));
"""
    done = subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True)
    assert json.loads(done.stdout) == [1, 0, 0]


@pytest.mark.skipif(not shutil.which("node"), reason="Node.js is not installed")
def test_pine_gets_higher_timeframe_candles_counted_from_the_open():
    path = json.dumps(str(ROOT / "web/static/js/pine-run.js"))
    script = f"""
const P = require({path});
const day = Date.UTC(2026, 11, 24) / 1000, open = day + 9 * 3600 + 15 * 60;
const rows = Array.from({{length: 40}}, (_, i) => ({{time: open + i * 60, open: i, high: i + 2, low: i - 1, close: i + 1, volume: 1}}));
const bars = P.toBars(rows, 60), m = P.aggregate(bars, "15", 33300), d = P.aggregate(bars, "D", 33300);
console.log(JSON.stringify({{first: bars[0].openTime, n: m.length, second: (m[1].openTime - m[0].openTime) / 1000,
  bar: [m[0].open, m[0].high, m[0].low, m[0].close, m[0].volume], day: [d.length, d[0].high, d[0].close]}}));
"""
    done = subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True)
    out = json.loads(done.stdout)
    assert out["first"] == 1798083900000          # 09:15 IST is 03:45 UTC
    assert (out["n"], out["second"]) == (3, 900)
    assert out["bar"] == [0, 16, -1, 15, 15]
    assert out["day"] == [1, 41, 40]


@pytest.mark.skipif(not shutil.which("node"), reason="Node.js is not installed")
def test_pine_source_is_adjusted_for_the_runtime():
    path = json.dumps(str(ROOT / "web/static/js/pine-run.js"))
    script = f"""
const P = require({path});
const src = 'var table t = show ? table.new(position.bottom_left, 2, 3, color.new(#000000, 10)) : na\\r\\n'
  + 'x = a ? b : na\\neod = flat and session.islastbar_regular';
const rows = [{{time: 33300}}, {{time: 55500}}, {{time: 55800}}];
console.log(JSON.stringify({{nse: P.prepare(src, false), mcx: P.prepare(src, true), n: P.session(rows, false).length, m: P.session(rows, true).length}}));
"""
    done = subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True)
    out = json.loads(done.stdout)
    first, second, third = out["nse"].split("\n")
    assert first == "var table t = table.new(position.bottom_left, 2, 3, color.new(#000000, 10))"
    assert second == "x = a ? b : na"
    assert "islastbar_regular" not in third and ">= 1530" in third and ">= 2330" in out["mcx"]
    assert (out["n"], out["m"]) == (2, 3)


def test_hidden_buttons_stay_hidden():
    # .btn sets a display, which would otherwise beat the hidden attribute
    assert ".btn[hidden]{display:none}" in PAGE


def test_no_pine_script_is_kept_in_the_repo():
    assert not list(ROOT.glob("web/**/*.pine")) and "Confluence Pro" not in PAGE


@pytest.mark.skipif(not shutil.which("node"), reason="Node.js is not installed")
def test_indicator_maths():
    path = json.dumps(str(ROOT / "web/static/js/chart-math.js"))
    script = f"""
const M = require({path});
const bar = (close, i) => ({{time: i * 300, close, high: close, low: close, volume: 2}});
const up = Array.from({{length: 20}}, (_, i) => bar(i + 1, i));
const next = [{{time: 86400, close: 50, high: 50, low: 50, volume: 1}}];
console.log(JSON.stringify({{
  ema: M.ema(up, 3).slice(0, 2).map(d => d.value), rsi: M.rsi(up)[0],
  flat: M.rsi(up.map(r => ({{...r, close: 5}})))[0].value,
  vwap: M.vwap(up.slice(0, 2).concat(next)).map(d => d.value),
  none: M.vwap(up.map(r => ({{...r, volume: 0}}))).length, short: M.ema(up.slice(0, 2), 3).length}}));
"""
    done = subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True)
    out = json.loads(done.stdout)
    assert out["ema"] == [2, 3]
    assert out["rsi"] == {"time": 14 * 300, "value": 100}
    assert out["flat"] == 50
    assert out["vwap"] == [1, 1.5, 50]
    assert out["none"] == 0 and out["short"] == 0


@pytest.mark.skipif(not shutil.which("node"), reason="Node.js is not installed")
def test_pine_type_arguments_are_named():
    path = json.dumps(str(ROOT / "web/static/js/pine-run.js"))
    script = f"""
const P = require({path});
const src = 'type Z\\n    float top\\n    box bx\\n    int tests = 0\\n\\nz = Z.new(f(a, b), box.new(1, 2, 3, "a)"))\\ny = Z.new(top = 1, bx = na)\\n';
console.log(JSON.stringify(P.prepare(src, false)));
"""
    out = json.loads(subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True).stdout)
    assert 'z = Z.new(top = f(a, b), bx = box.new(1, 2, 3, "a)"))' in out
    assert "y = Z.new(top = 1, bx = na)" in out


def watcher():
    sent = []
    return watch.Watch("NIFTY50", "5m", lambda key, text: sent.append((key, text))), sent


LONG = {"levels": [["Entry", 100.0], ["SL", 90.0], ["TP1", 110.0], ["TP2", 120.0]],
        "marks": [{"time": 600, "text": "BUY"}]}
NOON = __import__("datetime").datetime(2026, 12, 31, 12, 0)


def test_an_entry_on_the_closed_candle_is_reported_with_its_levels():
    w, sent = watcher()
    w.closed(LONG, 600, 100.0)
    assert len(sent) == 1 and "BUY" in sent[0][1] and "SL 90.00 | TP1 110.00 | TP2 120.00" in sent[0][1]
    assert "Paper only" in sent[0][1]


def test_old_events_are_not_reported():
    w, sent = watcher()
    w.closed(LONG, 900, 100.0)
    assert sent == []


def test_live_price_reaching_a_level_is_reported_once():
    w, sent = watcher()
    w.closed(LONG, 900, 100.0)
    for price in (105, 111, 112, 89, 88):
        w.touched(price, 1200, NOON)
    assert [t.split("<b>")[1].split("</b>")[0] for _, t in sent] == ["TP1", "SL"]


def test_the_close_does_not_repeat_a_live_alert_and_splits_joint_targets():
    w, sent = watcher()
    w.closed(LONG, 900, 100.0)
    w.touched(111, 1200, NOON)
    w.closed({**LONG, "marks": LONG["marks"] + [{"time": 1200, "text": "TP1+2"}]}, 1200, 121.0)
    keys = [k for k, _ in sent]
    # the live alert and the close share a key, so the sender's history lets only one through
    assert [k.rsplit(":", 2)[1:] for k in keys] == [["1200", "TP1"], ["1200", "TP1"], ["1200", "TP2"]]


def test_a_short_trade_is_watched_the_other_way_round():
    w, sent = watcher()
    w.closed({"levels": [["Entry", 100.0], ["SL", 110.0], ["TP1", 90.0]], "marks": []}, 900, 100.0)
    w.touched(95, 1200, NOON)
    w.touched(89, 1200, NOON)
    assert len(sent) == 1 and "TP1" in sent[0][1]


def test_targets_already_hit_are_not_announced_again():
    w, sent = watcher()
    w.closed({**LONG, "marks": LONG["marks"] + [{"time": 900, "text": "TP1"}]}, 1200, 115.0)
    w.touched(111, 1500, NOON)
    assert sent == []


@pytest.mark.parametrize("clock,expected", [("09:17", None), ("09:20", "09:15"), ("12:03", "11:55"),
                                             ("15:30", "15:25"), ("15:45", None)])
def test_which_candle_has_just_closed(clock, expected):
    from datetime import datetime, timezone

    now = datetime.fromisoformat(f"2026-12-31T{clock}:00+05:30").astimezone(watch.IST)
    got = watch.closed_candle("NIFTY50", 5, now)
    assert (got and f"{datetime.fromtimestamp(got, timezone.utc):%H:%M}") == expected


def test_alerts_stay_off_without_a_script():
    assert watch.config() is None and any(".pine" in p for p in watch.problems())


def test_history_download_is_split_and_cut_to_trading_hours():
    from datetime import date

    import web.pine_test as tester

    asked = []

    class Api:
        def getCandleData(self, p):
            asked.append((p["fromdate"][:10], p["todate"][:10]))
            return {"status": True, "data": [[f"{p['fromdate'][:10]}T09:15:00+05:30", 1, 2, 1, 2, 0],
                                             [f"{p['fromdate'][:10]}T15:30:00+05:30", 9, 9, 9, 9, 0]]}

    raw = tester.download(Api(), "NSE", "1", "5m", date(2026, 1, 1), date(2026, 6, 30), pause=0)
    assert asked == [("2026-01-01", "2026-03-21"), ("2026-03-22", "2026-06-09"), ("2026-06-10", "2026-06-30")]
    assert len(tester.chart_rows(raw + raw)) == 3          # auction bars and repeats removed
    assert tester.value("20") == 20 and tester.value("false") is False and tester.value("Off") == "Off"


def test_history_download_waits_out_a_refused_request(monkeypatch):
    from datetime import date

    import web.pine_test as tester

    rested, replies = [], [Exception("Too many requests")] * 3

    class Api:
        def getCandleData(self, p):
            if replies:
                raise replies.pop()
            return {"status": True, "data": [["2026-01-01T09:15:00+05:30", 1, 2, 1, 2, 0]]}

    monkeypatch.setattr(tester.time, "sleep", rested.append)
    assert len(tester.download(Api(), "NSE", "1", "5m", date(2026, 1, 1), date(2026, 1, 2))) == 1
    assert rested == [1, 5, 15, 30]


def two_days(symbol, interval, days):
    if interval == Interval.D1:
        return frame(["2026-12-23 18:30", "2026-12-24 18:30"], close=[11.0, 11.5])
    return frame(["2026-12-24 04:00", "2026-12-25 04:00", "2026-12-25 04:15"])


def test_previous_close_comes_from_the_daily_candle(monkeypatch):
    monkeypatch.setattr(candles, "_angel", two_days)
    assert candles.load("TCS", "5m")["prev_close"] == 11.0
    assert candles.load("TCS", "15m")["prev_close"] == 11.0


def test_gaps_in_the_history_are_counted_and_said(monkeypatch):
    monkeypatch.setattr(candles, "_angel", two_days)
    out = candles.load("TCS", "5m")                      # 09:30 and 09:45 IST with two absent between
    assert "2 candles are missing" in out["note"]
    assert candles.missing("GOLD", "5m", out["candles"]) == 0


def test_chart_check_counts_candles_that_agree():
    import web.chart_check as check

    bar = lambda t, o, h, l, c: {"time": t, "open": o, "high": h, "low": l, "close": c}
    minute = [bar(60 * i, 100 + i, 101 + i, 99 + i, 100.5 + i) for i in range(15)]
    five = [bar(0, 100, 105, 99, 104.5), bar(300, 105, 150, 104, 109.5), bar(600, 110, 115, 109, 114.5)]
    assert check.compare(minute, five, 5) == (2, 1, [300])


def test_no_more_requests_for_a_while_after_the_limit_holds(monkeypatch):
    login, calls = Login(), []

    def refuse(self, request):
        calls.append(1)
        raise type("DataException", (Exception,), {})("Too many requests")

    login._smart_api = type("Api", (), {"getCandleData": refuse})()
    use(monkeypatch, login)
    monkeypatch.setattr(angel_candles, "RETRY_WAITS", (0, 0))
    for _ in range(3):
        with pytest.raises(RuntimeError, match="request limit"):
            angel_candles.fetch("RELIANCE", Interval.D1, 5)
    assert len(calls) == 3


def test_chart_check_uses_broker_candles_only(monkeypatch, capsys):
    import web.chart_check as check
    from src.streaming.angel_one_ticker import angel_one_ticker

    class Api:
        def getCandleData(self, p):
            step = {"ONE_MINUTE": 1, "FIVE_MINUTE": 5, "FIFTEEN_MINUTE": 15}[p["interval"]]
            return {"status": True, "data": [[f"2026-12-31T09:{15 + i:02d}:00+05:30", 10, 11, 9, 10, 0]
                                             for i in range(0, 30, step)]}

    monkeypatch.setattr(angel_one_ticker, "_authenticate", lambda: True)
    monkeypatch.setattr(angel_one_ticker, "_smart_api", Api())
    monkeypatch.setattr(check.pine_test.time, "sleep", lambda s: None)
    monkeypatch.setattr(candles, "_yahoo", lambda *a: pytest.fail("used Yahoo"))
    assert check.main(["NIFTY50"]) == 0
    assert "5 of 5 candles agree" in capsys.readouterr().out


@pytest.mark.skipif(not shutil.which("node"), reason="Node.js is not installed")
def test_stop_and_target_are_still_watched_when_candles_are_refused(monkeypatch):
    from src.streaming.price_store import price_store

    sent, passes = [], []
    w = watch.Watch("NIFTY50", "5m", lambda key, text: sent.append(text))
    w.levels = {"Entry": 100.0, "SL": 90.0, "TP1": 110.0}
    monkeypatch.setattr(watch, "Watch", lambda *a: w)
    monkeypatch.setattr(watch, "config", lambda: {"symbols": ["NIFTY50"], "timeframe": "5m", "cost": 15, "script": None})
    monkeypatch.setattr(watch, "closed_candle", lambda *a: 1200)
    monkeypatch.setattr(watch, "session", lambda s: (0, 24 * 60))
    monkeypatch.setattr(watch, "_candles", lambda *a: None)
    monkeypatch.setattr(price_store, "get", lambda *a, **k: 111.0)
    monkeypatch.setattr(price_store, "age_seconds", lambda s: 1)

    class Stop(BaseException):
        pass

    def sleep(seconds):
        passes.append(1)
        if len(passes) > 3:
            raise Stop

    monkeypatch.setattr(watch.time, "sleep", sleep)
    with pytest.raises(Stop):
        watch._loop()
    assert len(sent) == 1 and "TP1" in sent[0]


def test_a_change_must_work_on_both_halves_to_pass(capsys):
    import web.pine_tune as tune

    rows = [{"time": i} for i in range(100)]
    table = lambda n, net: [[["Trades", str(n)], ["Win (>= +0.1R)", "9  (30%)"],
                             ["Net pts (gross / after cost) / avg SL / pts per trade", f"500 / {net} / 40 / 1"]]]

    def run(source, symbol, frame, part, inputs):
        older = part[0]["time"] == 0
        if inputs.get("Trade direction") == "Long only":
            net = 100 if older else -100          # luck: does not repeat
        elif inputs.get("HTF trend filter") == "Strict":
            net = 50
        else:
            net = -10
        return {"ok": True, "tables": table(40, net)}

    assert tune.compare("", "NIFTY50", "5m", rows, 15, run=run) == ["only with the higher-timeframe trend"]
    assert tune.figures(table(40, -361))["net"] == -361 and not tune.passes(tune.figures(table(10, 500)))
    assert "Trade direction" in tune.unknown_inputs('x = input.string("a", "HTF trend filter")')
