"""Tests for the faults that could cost money."""
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from src.features.model_features import build_model_features
from src.research.validation import judge, trade_table, walk_forward
from src.risk.costs import leg_charges
from src.risk.guard import check_order, max_quantity


def walk(n=600, seed=1):
    r = np.random.default_rng(seed)
    c = 100 * np.exp(np.cumsum(r.normal(0, 0.015, n)))
    o = np.r_[c[0], c[:-1]] * np.exp(r.normal(0, 0.003, n))
    h = np.maximum(o, c) * np.exp(np.abs(r.normal(0, 0.007, n)))
    low = np.minimum(o, c) * np.exp(-np.abs(r.normal(0, 0.007, n)))
    return pd.DataFrame(dict(open=o, high=h, low=low, close=c, volume=r.lognormal(12, 0.4, n)),
                        index=pd.date_range("2022-01-01", periods=n, freq="B", tz="UTC"))


def test_features_never_use_the_future():
    df = walk()
    full = build_model_features(df)
    for t in range(250, 600, 3):
        part = build_model_features(df.iloc[: t + 1]).iloc[-1]
        assert np.allclose(part.astype(float), full.iloc[t].astype(float), equal_nan=True), t


def test_features_do_not_depend_on_share_price():
    df, big = walk(), walk()
    big[["open", "high", "low", "close"]] *= 10
    assert np.allclose(build_model_features(df).iloc[250:], build_model_features(big).iloc[250:], equal_nan=True)


def test_validation_finds_no_edge_in_random_data():
    import lightgbm as lgb
    frames = []
    for seed in range(8):
        df = walk(900, seed + 20)
        f = build_model_features(df)
        atr = (df["high"] - df["low"]).rolling(14).mean()
        frames.append(trade_table(df, atr).join(f.iloc[200:], on="date", how="inner"))
    data = pd.concat(frames, ignore_index=True)
    oos = walk_forward(data, list(f.columns), lambda: lgb.LGBMClassifier(n_estimators=50, verbosity=-1))
    assert not judge(oos)["passed"]


LIMITS = dict(cash=25000, capital=25000, positions={}, realized_today=0.0,
              max_risk_pct=0.02, max_daily_loss_pct=0.02, max_positions=3, symbol="X")


def test_guard():
    ok = lambda **kw: check_order(**{**LIMITS, **dict(side="BUY", qty=10, price=250, stop_loss=240), **kw})[0]
    assert ok()
    assert not ok(stop_loss=0)
    assert not ok(qty=60)
    assert not ok(realized_today=-600)
    assert not ok(side="SELL")
    assert ok(side="SELL", positions={"X": {"quantity": 10}}, realized_today=-600)


def test_sizing_and_costs():
    assert max_quantity(120, 90, 25000, 25000, 0.02, lot=65, product="options") == 0
    assert leg_charges(100, 10, "SELL", "delivery")["total"] > 23.6


def test_paper_trade_through_web_and_web_guards(tmp_path, monkeypatch):
    from src.execution.paper_broker import PaperBroker
    from src.alerts.daily_summary import NotificationPrefs
    from web.main import app
    monkeypatch.setattr(PaperBroker, "LOG_PATH", tmp_path / "trades.json")
    monkeypatch.setattr("web.main.live_price", lambda symbol: 250.0)
    monkeypatch.setattr(NotificationPrefs, "load", classmethod(lambda cls: type("P", (), {"is_enabled": lambda s, k: False})()))
    monkeypatch.setattr("config.settings.settings.DASHBOARD_API_KEY", None)
    monkeypatch.setattr("config.settings.settings.INITIAL_CAPITAL", 25000.0)
    c = TestClient(app)
    order = {"symbol": "SUNPHARMA", "side": "BUY", "quantity": 5, "price": 250, "sl": 240}
    assert c.post("/api/trade/execute", json=order).json()["ok"]
    assert c.post("/api/trade/execute", json={**order, "side": "SELL", "sl": 0}).json()["ok"]
    assert not c.post("/api/trade/execute", json={**order, "mode": "live"}).json()["ok"]
    assert c.post("/api/trade/execute", json=order, headers={"origin": "http://evil.example"}).status_code == 403
    assert c.post("/api/trade/execute", json=order, headers={"host": "evil.example"}).status_code == 403


def test_signal_engine_runs(monkeypatch):
    """The committed engine crashed on every symbol; keep it from happening again."""
    import src.analysis.learning_engine_v2 as le
    from src.analysis.realtime_advisor import realtime_advisor as advisor
    monkeypatch.setattr(le, "LearningEngineV2", lambda: type("L", (), {"record": lambda s, **k: None,
                        "check_and_resolve_all": lambda s: None})())
    monkeypatch.setattr(advisor, "_get_live_candles", lambda s: (walk(400, 4), "test"))
    monkeypatch.setattr(advisor, "_models", {})
    for symbol in ("RELIANCE", "NIFTY50", "BTC"):
        a = advisor._compute_advice(symbol)
        assert a.action in ("BUY", "SELL", "HOLD")
        assert any("Unvalidated" in w for w in a.warnings)


def test_validated_model_signal(monkeypatch):
    import src.analysis.learning_engine_v2 as le
    from src.analysis.realtime_advisor import realtime_advisor as advisor
    from src.features.model_features import FEATURE_SCHEMA

    class Always:
        def predict_proba(self, X):
            return np.tile([0.55, 0.45], (len(X), 1))

    monkeypatch.setattr(le, "LearningEngineV2", lambda: type("L", (), {"record": lambda s, **k: None,
                        "check_and_resolve_all": lambda s: None})())
    monkeypatch.setattr(advisor, "_get_live_candles", lambda s: (walk(400, 4), "test"))
    cols = list(build_model_features(walk(), market_df=walk(seed=2)).columns)
    monkeypatch.setattr(advisor, "_models", {"equity": {
        "buy_model": Always(), "threshold": 0.4, "feature_cols": cols, "feature_schema": FEATURE_SCHEMA}})
    a = advisor._compute_advice("RELIANCE")
    assert a.action == "BUY" and a.source == "ml_equity" and abs(a.confidence - 0.45) < 0.01


def test_backtest_runs_long_only():
    from src.backtesting.backtest_engine import BacktestEngine
    df = walk(700, 9)
    r = BacktestEngine(initial_capital=25000).run("X", df.index[0].date(), df.index[-1].date(),
                                                  df=df, verbose=False)
    assert all(t.side == "BUY" and t.quantity >= 1 for t in r.trades)
    realised = 25000 + sum(t.net_pnl for t in r.trades)
    assert not r.trades or abs(realised - r.equity_curve.iloc[-1]) < 0.02 * 25000
