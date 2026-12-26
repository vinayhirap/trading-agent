import json
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from src.execution.paper_broker import PaperBroker
from src.features.model_features import build_model_features
from src.research import today as view
from src.research.data import from_store
from src.research.portfolio import evaluate, simulate
from src.research.rules import GRID, features, pick
from src.research.validation import judge, trade_table
from src.risk.models import OrderSide, OrderStatus, TradeOrder
from src.risk.protections import entry_block


def walk(n=700, seed=1, start="2019-01-01", drift=0.0005):
    r = np.random.default_rng(seed)
    idx = pd.date_range(start, periods=n, freq="B")
    c = 500 * np.exp(np.cumsum(r.normal(drift, 0.015, n)))
    o = np.r_[c[0], c[:-1]]
    return pd.DataFrame({"open": o, "high": np.maximum(o, c) * 1.008, "low": np.minimum(o, c) * 0.992,
                         "close": c, "volume": r.integers(100_000, 900_000, n).astype(float)}, index=idx)


@pytest.fixture
def broker(tmp_path, monkeypatch):
    monkeypatch.setattr(PaperBroker, "LOG_PATH", tmp_path / "paper.json")
    return PaperBroker(initial_capital=25000)


def order(side, price, symbol="AAA", qty=5, stop=None, target=0.0):
    return TradeOrder(order_id="t", symbol=symbol, created_at=datetime.now(timezone.utc), side=side,
                      quantity=qty, entry_price=price, stop_loss=stop or price * 0.95,
                      target_price=target, status=OrderStatus.APPROVED, confidence=0.0)


def closed(pnl, symbol="AAA", day="2026-12-21"):
    return {"symbol": symbol, "pnl": pnl, "date": day}


def test_drawdown_lock_latches_until_reviewed():
    trades = [closed(-2600, "X", "2026-01-05"), closed(2600, "Y", "2026-01-06")]
    assert "Drawdown" in entry_block(trades, 25000, "Z", date(2026, 12, 21))
    assert entry_block(trades, 25000, "Z", date(2026, 12, 21), reviewed=2) is None


def test_cooldown_and_loss_streak():
    one = [closed(-10, "AAA", "2026-12-21")]
    assert "Cooldown" in entry_block(one, 25000, "AAA", date(2026, 12, 23))
    assert entry_block(one, 25000, "BBB", date(2026, 12, 23)) is None
    assert entry_block(one, 25000, "AAA", date(2026, 12, 30)) is None
    three = [closed(-10, s, "2026-12-21") for s in "ABC"]
    assert "losses in a row" in entry_block(three, 25000, "D", date(2026, 12, 23))


def test_broker_refuses_reentry_after_a_loss_but_never_blocks_exits(broker):
    broker.execute(order(OrderSide.BUY, 100), 100)
    broker.execute(order(OrderSide.SELL, 90), 90)
    with pytest.raises(ValueError, match="Cooldown"):
        broker.execute(order(OrderSide.BUY, 100), 100)


def test_failed_save_keeps_the_old_ledger(broker, monkeypatch):
    broker.execute(order(OrderSide.BUY, 100), 100)
    ledger = broker.LOG_PATH

    def boom(obj, f, **kw):
        f.write('{"cash":')
        raise OSError("disk full")

    monkeypatch.setattr(json, "dump", boom)
    with pytest.raises(OSError):
        broker.execute(order(OrderSide.SELL, 110), 110)
    monkeypatch.undo()
    assert json.loads(ledger.read_text())["positions"]["AAA"]["quantity"] == 5


def test_missed_stop_is_reported_then_applied_on_its_own_day(broker):
    broker.execute(order(OrderSide.BUY, 100), 100)
    broker.portfolio.positions["AAA"]["opened_at"] = "2026-12-01T05:00:00+00:00"
    bars = {"AAA": pd.DataFrame({"open": [100, 93], "high": [101, 96], "low": [90, 92], "close": [99, 95]},
                                index=pd.to_datetime(["2026-12-01", "2026-12-02"]))}
    found = broker.missed_exits(bars)
    assert found[0]["date"] == "2026-12-02" and found[0]["price"] == 93      # entry day ignored, gap fill
    assert "AAA" in broker.portfolio.positions
    broker.missed_exits(bars, apply=True)
    assert not broker.portfolio.positions
    assert broker.portfolio.closed_trades[-1]["date"] == "2026-12-02"


def test_a_split_sized_gap_is_not_auto_closed(broker):
    broker.execute(order(OrderSide.BUY, 100), 100)
    broker.portfolio.positions["AAA"]["opened_at"] = "2026-12-01T05:00:00+00:00"
    bars = {"AAA": pd.DataFrame({"open": [50], "high": [51], "low": [49], "close": [50]},
                                index=pd.to_datetime(["2026-12-02"]))}
    assert broker.missed_exits(bars, apply=True)[0]["price"] is None
    assert "AAA" in broker.portfolio.positions


@pytest.mark.parametrize("rule", list(GRID))
def test_rules_do_not_look_ahead(rule):
    df, market = walk(600, 3), walk(600, 4)["close"]
    full = features(df, market, rule, GRID[rule][0])
    for cut in (300, 450, 599):
        part = features(df.iloc[:cut], market.iloc[:cut], rule, GRID[rule][0])
        pd.testing.assert_frame_equal(part, full.iloc[:cut], check_dtype=False)


def test_model_features_do_not_look_ahead():
    df, market = walk(600, 5), walk(600, 6)
    df.index = market.index = df.index.tz_localize("UTC")
    full = build_model_features(df, market_df=market)
    part = build_model_features(df.iloc[:450], market_df=market.iloc[:450])
    pd.testing.assert_frame_equal(part, full.iloc[:450], check_dtype=False)


def test_pick_respects_holdings_and_universe():
    rows = {k: {"entry": True, "score": s} for k, s in (("a", 1.0), ("b", 3.0), ("c", 2.0))}
    assert pick(rows, {"c"}, {"a", "b", "c"}) == ["b", "a"]
    assert pick(rows, set(), {"a"}) == ["a"]


def test_simulation_accounts_for_every_rupee_and_the_universe():
    prices = {f"S{i}": walk(700, i, drift=0.001) for i in range(5)}
    market = walk(700, 99, drift=0.001)["close"]
    equity, trades, _ = simulate(prices, market, "momentum", GRID["momentum"][0])
    assert trades and equity.iloc[0] == 25000
    _, only, _ = simulate(prices, market, "momentum", GRID["momentum"][0], eligible=lambda d: {"S1"})
    assert {t["symbol"] for t in only} <= {"S1"}
    _, none, _ = simulate(prices, market, "momentum", GRID["momentum"][0], eligible=lambda d: set())
    assert not none


def test_survivor_only_data_can_never_pass():
    prices = {f"S{i}": walk(700, i, drift=0.002) for i in range(4)}
    market = walk(700, 99, drift=0.001)["close"]
    res = evaluate(prices, market, market * 0 + 1, "momentum")
    assert not res["passed"] and len(res["neighbours"]) == len(GRID["momentum"]) - 1


def test_store_loader_is_point_in_time(tmp_path):
    days = pd.date_range("2024-01-01", periods=80, freq="B")
    rows = [dict(sid=s, symbol=n, date=d, open=10, high=11, low=9, close=10, volume=1, adj_factor=1.0)
            for s, n in ((1, "OLD"), (2, "NEW")) for d in days]
    pd.DataFrame(rows).to_parquet(tmp_path / "prices.parquet")
    pd.DataFrame({"as_of": ["2024-01-31", "2024-02-29"], "sid": [1, 2], "symbol": ["OLD", "NEW"]}).to_csv(tmp_path / "universe.csv", index=False)
    d = from_store(pd.Series(1.0, index=days), tmp_path)
    assert d["eligible"](pd.Timestamp("2024-01-31")) == set()
    assert d["eligible"](pd.Timestamp("2024-02-29")) == {1}
    assert d["eligible"](pd.Timestamp("2024-03-01")) == {2}
    pd.DataFrame({"as_of": ["2024-03-29"], "sid": [1], "symbol": ["NEW"]}).to_csv(tmp_path / "universe.csv", index=False)
    with pytest.raises(SystemExit, match="does not match"):
        from_store(pd.Series(1.0, index=days), tmp_path)


def test_model_gate_needs_to_beat_nifty_with_the_live_rule():
    days = pd.date_range("2022-01-03", periods=300, freq="B")
    oos = pd.DataFrame([{"date": d, "p": p, "threshold": 0.5, "net": net, "nifty": 0.02}
                        for d in days for p, net in ((0.9, 0.01), (0.1, -0.01))])
    res = judge(oos)
    assert res["picks"] == 300
    assert not res["passed"]                                   # NIFTY did better on the same days
    assert not judge(oos.assign(threshold=0.95))["passed"]     # the live rule would buy nothing


def test_trade_table_measures_nifty_over_the_holding_days():
    df = walk(60, 2)
    atr = (df["high"] - df["low"]).rolling(14).mean()
    t = trade_table(df, atr, market=df)
    assert "nifty" in t and t["nifty"].notna().all()


def test_today_candidates_are_limited_sized_and_journalled(broker):
    days = 400
    prices = {f"S{i}": walk(days, i, drift=0.003) for i in range(8)}
    data = {"prices": prices, "market": walk(days, 99, drift=0.003)["close"], "eligible": None,
            "names": {k: k for k in prices}}
    found = view.candidates(data, "momentum", broker.portfolio, 25000, date(2026, 12, 26), 0.01, 3, 0.06)
    assert 0 < len(found) <= 3
    assert all(c["loss_at_stop_rs"] <= 250 and c["stop"] < c["close"] for c in found)
    j = view.journal(broker.portfolio, date(2026, 12, 26), rule_passed=True)
    assert not j["ready"] and j["closed"] == 0


def test_audit_reconciles_and_names_a_false_price_jump():
    prices = {f"S{i}": walk(700, i, drift=0.002) for i in range(3)}
    market = walk(700, 99, drift=0.002)["close"]
    _, trades, _ = simulate(prices, market, "momentum", GRID["momentum"][0])
    held_from = next(t for t in trades if t["entry_date"] > str(market.index[300].date()) and t["date"] > t["entry_date"])
    df = prices[held_from["symbol"]]
    after = df.index > pd.Timestamp(held_from["entry_date"])
    df.loc[after, ["open", "high", "low", "close"]] *= 10          # an unadjusted consolidation
    audit = {}
    equity, trades, _ = simulate(prices, market, "momentum", GRID["momentum"][0], audit=audit)
    assert audit["closed_pnl"] + audit["open_pnl"] == pytest.approx(equity.iloc[-1] - 25000, abs=0.05)
    assert any(s["symbol"] == held_from["symbol"] for j in audit["jumps"] for s in j["shares"])


def test_training_download_retries(monkeypatch):
    from scripts import train_validated as tv
    monkeypatch.setattr(tv.time, "sleep", lambda s: None)
    answers = [pd.DataFrame(), walk(5)]
    dm = type("DM", (), {"get_ohlcv": lambda self, *a, **k: answers.pop(0)})()
    assert len(tv.fetch(dm, "NIFTY50", 10)) == 5
