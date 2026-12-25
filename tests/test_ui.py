"""Regression tests for what the dashboard shows. No network, no real data files."""
import asyncio
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import web.main as main
from src.backtesting.backtest_engine import BacktestEngine
from src.execution import paper_broker
from src.streaming.price_store import price_store

client = TestClient(main.app, base_url="http://127.0.0.1:8010")   # no lifespan: no background jobs


@pytest.fixture(autouse=True)
def clean(monkeypatch, tmp_path):
    monkeypatch.setattr(price_store, "_prices", {})
    monkeypatch.setattr(price_store, "_timestamps", {})
    monkeypatch.setattr(price_store, "_history", {})
    monkeypatch.setattr(price_store, "_yfinance_fallback", lambda s: None)
    monkeypatch.setattr(paper_broker.PaperBroker, "LOG_PATH", tmp_path / "paper.json")


def put(sym, price, age=0):
    price_store.update(sym, price)
    price_store._timestamps[sym] = datetime.now(timezone.utc) - timedelta(seconds=age)


def test_broadcast_reports_real_age_and_stale():
    put("RELIANCE", 100.0, age=900)
    info = asyncio.run(main._get_prices_async())["prices"]["RELIANCE"]
    assert info["stale"] is True and info["age"] >= 900


def test_portfolio_marks_open_positions_to_market():
    broker = paper_broker.PaperBroker(initial_capital=25000)
    broker.portfolio.positions["RELIANCE"] = {
        "quantity": 10, "entry_price": 100.0, "stop_loss": 95.0, "target_price": 120.0,
        "entry_charges": 1.0}
    broker._save()
    put("RELIANCE", 110.0)
    pos = client.get("/api/portfolio").json()["portfolio"]["positions"][0]
    assert pos["current"] == 110.0 and pos["pnl"] == 100.0 and pos["priced"] is True
    risk = client.get("/api/risk").json()
    assert risk["open_positions"] == 1 and risk["open_risk"] >= 50 and risk["unpriced"] == []


def test_backtest_api_returns_numbers(monkeypatch):
    def load(self, symbol, start, end):
        rng = np.random.default_rng(3)
        idx = pd.bdate_range("2023-01-01", "2025-12-31")
        c = 1000 * np.exp(np.cumsum(rng.normal(.0008, .012, len(idx))))
        o = np.r_[c[0], c[:-1]]
        return pd.DataFrame({"open": o, "high": np.maximum(o, c) * 1.006,
                             "low": np.minimum(o, c) * .994, "close": c,
                             "volume": rng.integers(100000, 1000000, len(idx))}, index=idx)
    monkeypatch.setattr(BacktestEngine, "_load_data", load)
    r = client.post("/api/backtest/run", json={
        "symbol": "RELIANCE", "start": "2024-01-01", "end": "2025-12-31",
        "capital": 25000, "risk": 0.01}).json()["result"]
    for key in ("total_return", "win_rate", "avg_win", "avg_loss", "max_drawdown",
                "benchmark_return", "total_charges", "profit_factor"):
        assert r[key] is None or isinstance(r[key], (int, float)), key
    assert r["benchmark_curve"][-1]["value"] != r["benchmark_curve"][0]["value"]
    assert len(r["trades"]) == r["n_trades"]


@pytest.mark.parametrize("year,month,exchange,expected", [
    (2026, 12, "NSE", "2026-12-29"),   # last Tuesday
    (2026, 12, "BSE", "2026-12-31"),   # last Thursday
    (2026, 3, "NSE", "2026-03-30"),    # 31 Mar is a holiday
])
def test_monthly_expiry(year, month, exchange, expected):
    from src.utils.market_hours import monthly_expiry
    assert monthly_expiry(year, month, exchange).isoformat() == expected


def test_portfolio_lists_closed_trades_with_signed_pnl():
    broker = paper_broker.PaperBroker(initial_capital=25000)
    broker.portfolio.positions["TCS"] = {
        "quantity": 5, "entry_price": 100.0, "stop_loss": 90.0, "target_price": 130.0,
        "entry_charges": 1.0}
    broker._save()
    broker.check_exits({"TCS": 89.0})          # stop hit
    p = client.get("/api/portfolio").json()["portfolio"]
    trade = p["closed_trades"][0]
    assert trade["symbol"] == "TCS" and trade["pnl"] < 0 and trade["entry_price"] == 100.0
    assert p["win_rate"] == 0 and p["expectancy"] == trade["pnl"] and p["capital"] == 25000
