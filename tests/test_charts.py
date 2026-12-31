"""Charts page: symbol coverage, candle cleaning, fallback behaviour and indicator maths. No network."""
import json
import re
import shutil
import subprocess
from pathlib import Path

import pandas as pd
import pytest

import web.candles as candles
from src.data import angel_candles
from src.data.models import Interval

ROOT = Path(__file__).resolve().parent.parent
PAGE = (ROOT / "web/templates/charts.html").read_text(encoding="utf-8")


@pytest.fixture(autouse=True)
def empty_cache():
    candles._cache.clear()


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


@pytest.mark.parametrize("failures,works", [(1, True), (2, False)])
def test_a_reply_without_data_is_asked_for_once_more(monkeypatch, failures, works):
    class DataException(Exception):
        pass

    login, calls = Login(), []
    good = login.api(True).getCandleData(None)

    def answer(self, request):
        calls.append(1)
        if len(calls) <= failures:
            raise DataException("Access denied because of exceeding access rate")
        return good

    login._smart_api = type("Api", (), {"getCandleData": answer})()
    use(monkeypatch, login)
    monkeypatch.setattr(angel_candles, "RETRY_WAIT", 0)
    if works:
        assert len(angel_candles.fetch("RELIANCE", Interval.D1, 5)) == 1
    else:
        with pytest.raises(RuntimeError, match="DataException"):
            angel_candles.fetch("RELIANCE", Interval.D1, 5)
    assert len(calls) == 2 and login.logins == 0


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
