"""Dashboard figures and the "may I open a position" answer. No network."""
from datetime import date, datetime, timezone
from types import SimpleNamespace

import pytest

import web.dashboard as dashboard

TODAY = date(2026, 12, 24)
SETTINGS = SimpleNamespace(INITIAL_CAPITAL=10_000, MAX_DAILY_LOSS_PCT=0.02, MAX_OPEN_POSITIONS=3)


def trade(pnl, day="2026-12-01", symbol="A"):
    return {"pnl": pnl, "date": day, "symbol": symbol}


def ledger(positions=None, closed=(), today_pnl=0.0):
    portfolio = SimpleNamespace(
        cash=9_000.0, initial_capital=10_000, positions=positions or {}, closed_trades=list(closed),
        trade_log=[{"timestamp": "2026-11-24T05:00:00+00:00"}] if closed else [], total_charges=40.0, dd_reviewed=0, dd_locked=False)
    return SimpleNamespace(portfolio=portfolio, realized_today=lambda: today_pnl)


HELD = {"SBIN": {"quantity": 2, "entry_price": 800.0, "stop_loss": 780.0, "target_price": 850.0,
                 "entry_charges": 5.0, "opened_at": datetime(2026, 12, 21, 5, tzinfo=timezone.utc).isoformat()}}


def test_open_losses_count_against_the_daily_limit():
    state = dashboard.risk_state(ledger(HELD, today_pnl=-50), {"SBIN": 725.0}, TODAY, SETTINGS)
    assert state["daily_loss_used"] == 205.0 and state["daily_loss_room"] == 0
    assert state["entries_blocked"] and "Daily loss" in state["blocked_reason"]


def test_a_missing_price_is_unknown_not_used_up():
    state = dashboard.risk_state(ledger(HELD), {}, TODAY, SETTINGS)
    assert state["daily_loss_used"] is None and state["entries_blocked"]
    assert "SBIN" in state["blocked_reason"]


def test_loss_streak_block_is_reported():
    closed = [trade(-10, "2026-12-23", s) for s in "ABC"]
    state = dashboard.risk_state(ledger(closed=closed), {}, TODAY, SETTINGS)
    assert "losses in a row" in state["blocked_reason"]


def test_view_figures():
    out = dashboard.view(ledger(HELD, closed=[trade(100), trade(-40), trade(20)]),
                         {"SBIN": 810.0}, {"SBIN": 810.0}, TODAY, SETTINGS)
    assert out["record"]["profit_factor"] == 3.0 and out["record"]["win_rate"] == 66.7
    assert out["record"]["equity"] == [10_000, 10_100, 10_060, 10_080]
    assert out["record"]["days"] == 30 and not out["record"]["ready"]
    assert out["positions"][0]["days_held"] == 3 and out["positions"][0]["price"] == 810.0
    assert not out["risk"]["entries_blocked"]


def test_no_angel_login_means_no_previous_close(monkeypatch):
    from src.streaming.angel_one_ticker import angel_one_ticker
    monkeypatch.setattr(dashboard, "_quotes", {"at": -1e9, "data": {}})
    monkeypatch.setattr(angel_one_ticker, "_smart_api", None, raising=False)
    assert dashboard.previous_closes() == {}


def test_previous_close_is_read_from_the_angel_reply(monkeypatch):
    from src.data.adapters.angel_one_adapter import ANGEL_TOKENS
    from src.streaming.angel_one_ticker import angel_one_ticker
    exchange, token = ANGEL_TOKENS["SBIN"]
    api = SimpleNamespace(getMarketData=lambda mode, tokens: {"data": {"fetched": [
        {"exchange": exchange, "symbolToken": token, "close": 800, "high": 812, "low": 795}]}})
    monkeypatch.setattr(dashboard, "_quotes", {"at": -1e9, "data": {}})
    monkeypatch.setattr(angel_one_ticker, "_smart_api", api, raising=False)
    monkeypatch.setattr(angel_one_ticker, "_auth_token", "x", raising=False)
    assert dashboard.previous_closes()["SBIN"]["prev_close"] == 800
