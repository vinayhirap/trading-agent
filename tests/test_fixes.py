"""Regression tests: risk top-ups, paper exits, NSP engine and page, trade page."""
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.risk.guard import check_order

ROOT = Path(__file__).resolve().parents[1]
LIMITS = dict(side="BUY", symbol="X", capital=10000, cash=10000, realized_today=0.0,
              max_risk_pct=0.02, max_daily_loss_pct=0.02, max_positions=3)
HELD = {"X": {"quantity": 10, "entry_price": 100.0, "stop_loss": 99.0, "entry_charges": 7.0}}


def add(qty, price, stop):
    return check_order(qty=qty, price=price, stop_loss=stop, positions=HELD, **LIMITS)[0]


def test_topup_cannot_lower_the_stop():
    assert not add(1, 100, 50)


def test_topup_cannot_average_down():
    assert not add(1, 99.5, 99)


def test_topup_risk_covers_the_whole_position():
    assert not add(15, 110, 99)       # about 175 at risk before charges, over 200 with them
    assert add(2, 101, 99.5)


@pytest.fixture
def broker(tmp_path, monkeypatch):
    from src.execution.paper_broker import PaperBroker
    monkeypatch.setattr(PaperBroker, "LOG_PATH", tmp_path / "paper.json")
    monkeypatch.setattr("web.main.live_price", lambda symbol: 100.0)
    return PaperBroker


def buy(cls, symbol="TCS", stop=95.0, target=110.0):
    c = TestClient(__import__("web.main").main.app)
    r = c.post("/api/trade/execute", json=dict(symbol=symbol, side="BUY", quantity=1,
                                               price=100, sl=stop, target=target))
    assert r.json()["ok"], r.text
    return cls(initial_capital=10000)


def test_paper_stop_closes_at_the_gapped_price(broker):
    b = buy(broker)
    assert not b.check_exits({"TCS": 101})
    done = b.check_exits({"TCS": 90})
    assert len(done) == 1 and done[0].fill_price < 90.01
    assert "TCS" not in broker(initial_capital=10000).portfolio.positions


def test_paper_target_fills_at_target(broker):
    done = buy(broker).check_exits({"TCS": 120})
    assert 109.9 < done[0].fill_price <= 110


class Store:
    def __init__(self, price, age):
        self.price, self.age = price, age

    def get(self, symbol, fallback=True):
        return self.price

    def age_seconds(self, symbol):
        return self.age


def test_auto_exit_ignores_stale_and_non_rupee_prices(broker, monkeypatch):
    from web.main import run_paper_exits
    monkeypatch.setattr("web.main.PAPER_SYMBOLS", {"TCS", "GOLD"})  # an older non-equity position
    buy(broker)
    assert not run_paper_exits(Store(90, 600), market_open=True)
    assert not run_paper_exits(Store(90, 5), market_open=False)
    assert len(run_paper_exits(Store(90, 5), market_open=True)) == 1
    buy(broker, symbol="GOLD")        # MCX: other hours and price units
    assert not run_paper_exits(Store(90, 5), market_open=True)


def test_auto_exit_skips_us_dollar_symbols(broker, monkeypatch):
    from web.main import run_paper_exits
    monkeypatch.setattr("web.main.PAPER_SYMBOLS", {"BTC"})
    buy(broker, symbol="BTC")
    assert not run_paper_exits(Store(90, 5), market_open=True)


def candles(last_start, n=100, minutes=5):
    idx = pd.date_range(end=last_start, periods=n, freq=f"{minutes}min")
    return pd.DataFrame(dict(open=1.0, high=1.0, low=1.0, close=1.0, volume=1.0), index=idx)


def test_nsp_drops_the_forming_candle():
    from src.data.models import Interval
    from src.nsp.nsp_signal_engine import NSPSignalEngine
    now = pd.Timestamp.now(tz="Asia/Kolkata")
    forming = now.floor("5min")
    engine = NSPSignalEngine.__new__(NSPSignalEngine)
    engine.adapter = type("A", (), {"fetch_ohlcv": lambda *a: candles(forming)})()
    df = engine._fetch_ohlcv("NIFTY50", Interval.M5, 50)
    assert df.index[-1] == forming - pd.Timedelta(minutes=5)


def test_nsp_cooldown_expires_on_a_fixed_length_window():
    from src.nsp.nsp_signal_engine import NSPSignalEngine, _SymbolState
    n = 200
    def s(v):
        return pd.Series([v] * n)
    ind = dict(high=s(101.0), low=s(99.0), atr14=s(1.0), atr5=s(1.0), buy_sc=s(90.0),
               sell_sc=s(10.0), adx=s(30.0), min_conf=s(70.0), is_choppy=s(False),
               is_flat=s(False), choppy_gate_b=s(True), choppy_gate_s=s(False),
               allow_b=s(True), allow_s=s(False), bb_sq=s(False), open_blk=s(False),
               not_compressed=s(True), in_sess=s(True))
    engine, state, fired = NSPSignalEngine.__new__(NSPSignalEngine), _SymbolState(), []
    for k in range(40):               # price keeps rising, window length never changes
        ind["close"] = s(100.0 + 2 * k)
        fired.append(engine._eval_last_bar(ind, state)[0])
    assert fired[0] and sum(fired) > 1
    assert not fired[1]


def test_angel_candles_with_timezone_are_kept():
    from src.data.adapters.angel_one_adapter import AngelOneAdapter
    from src.data.models import Interval
    rows = [[f"2026-12-24T10:{m:02d}:00+05:30", 1, 2, 0.5, 1.5, 100] for m in (0, 5, 10)]
    a = AngelOneAdapter()
    a._connected = True
    a._smart_api = type("S", (), {"getCandleData": lambda self, p: {"status": True, "data": rows}})()
    a._yf_fallback_ohlcv = lambda *x: pytest.fail("fell back to yfinance")
    now = datetime.now(timezone.utc)
    assert len(a.fetch_ohlcv("RELIANCE", Interval.M5, now - timedelta(days=5), now)) == 3


def test_watchlist_is_shared_between_processes(tmp_path, monkeypatch):
    from src.nsp import nsp_manager as m
    monkeypatch.setattr(m, "WATCHLIST_PATH", tmp_path / "w.json")
    engine, web = m.NSPWatchlistManager(), m.NSPWatchlistManager()
    web.add("TCS")
    assert "TCS" in engine.active_symbols()
    web.set_global(False)
    engine.update_last_signal("TCS", "BUY", {})
    assert engine.active_symbols() == [] and not web.global_enabled


def test_nsp_page_and_api(tmp_path, monkeypatch):
    from src.nsp import nsp_manager as m
    from web.main import app
    monkeypatch.setattr(m, "WATCHLIST_PATH", tmp_path / "w.json")
    monkeypatch.setattr(m, "nsp_manager", m.NSPWatchlistManager())
    c = TestClient(app)
    assert c.get("/nsp").status_code == 200
    assert c.get("/api/nsp/watchlist").json()["ok"]
    assert c.post("/api/nsp/add", json={"symbol": "TCS", "min_conf": "75"}).json()["entry"]["min_conf"] == 75
    assert c.post("/api/nsp/toggle", json={"symbol": "TCS"}).json()["entry"]["enabled"] is False
    assert c.post("/api/nsp/set_conf", json={"symbol": "TCS", "min_conf": None}).json()["ok"]
    assert not c.post("/api/nsp/add", json={"symbol": "NOPE"}).json()["ok"]
    assert c.post("/api/nsp/remove", json={"symbol": "TCS"}).json()["ok"]
    assert c.post("/api/nsp/global", json={"enabled": False}).json()["global_enabled"] is False


def test_trade_page_is_paper_only_with_real_charges():
    from web.main import app
    c = TestClient(app)
    assert "mode-live" not in c.get("/trade").text
    d = c.get("/api/charges?price=1000&qty=10&sl=980").json()
    assert 68 < d["charges"] < 71 and d["risk"] > 200


def test_setup_installs_what_nsp_and_angel_need():
    req = (ROOT / "requirements-core.txt").read_text().lower()
    assert "apscheduler==" in req and "smartapi-python==" in req


def test_telegram_errors_never_contain_the_token(monkeypatch):
    import requests
    from loguru import logger
    from src.alerts.telegram_sender import TelegramSender
    secret = "123456:SECRET-TOKEN"

    def boom(url, **kw):
        raise requests.ConnectionError(f"Max retries exceeded with url: {url}")

    monkeypatch.setattr(requests, "post", boom)
    seen = []
    sink = logger.add(seen.append, level="DEBUG")
    try:
        sender = TelegramSender.__new__(TelegramSender)
        sender.bot_token, sender.chat_id = secret, "1"
        assert sender._send("hello") is False
    finally:
        logger.remove(sink)
    assert seen and secret not in "".join(seen)


@pytest.mark.parametrize("token, raw, symbol, price", [
    ("1", 953275000, "USDINR", 95.3275),   # currency ticks are scaled by 10,000,000
    ("2", 12504600, "GOLD", 125046.0),     # everything else is in paise
])
def test_tick_price_scaling(monkeypatch, token, raw, symbol, price):
    from src.streaming import angel_one_ticker as t
    got = {}
    monkeypatch.setattr(t.price_store, "update", lambda s, p, source: got.update({s: p}))
    ticker = t.AngelOneTicker.__new__(t.AngelOneTicker)
    ticker._token_to_symbol, ticker._tick_count = {(13 if symbol == "USDINR" else 5, token): symbol}, 0
    ticker._on_tick(None, {"token": token, "last_traded_price": raw,
                           "exchange_type": 13 if symbol == "USDINR" else 5})
    assert got[symbol] == pytest.approx(price)


@pytest.mark.parametrize("commodity, lookalike", [("SILVER", "SILVER100"), ("GOLD", "GOLDTEN"),
                                                  ("SILVER", "SILVERM")])
def test_main_contract_is_chosen_over_mini_contracts(commodity, lookalike):
    from src.streaming.mcx_token_manager import COMMODITY_CONFIG, _find_near_month

    def inst(name, token, days):
        expiry = (datetime.now() + timedelta(days=days)).strftime("%d%b%Y").upper()
        return dict(exch_seg="MCX", instrumenttype="FUTCOM", name=name, token=token,
                    symbol=f"{name}{expiry[:5]}{expiry[-2:]}FUT", expiry=expiry)

    rows = [inst(lookalike, "mini", 10), inst(commodity, "main", 60)]
    assert _find_near_month(rows, commodity, COMMODITY_CONFIG[commodity])["token"] == "main"


def test_trade_page_describes_the_real_rules():
    from web.main import app
    page = TestClient(app).get("/trade").text
    for claim in ("SHORT", "Auto (ATR)", "per sector", "Trailing Stop"):
        assert claim not in page, claim
