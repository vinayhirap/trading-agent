"""Charts page: symbol coverage, candle cleaning, fallback behaviour and indicator maths. No network."""
import json
import re
import shutil
import subprocess
from pathlib import Path

import pandas as pd
import pytest

import web.candles as candles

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
