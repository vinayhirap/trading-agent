import pandas as pd

from src.ml import engine, strategy

DAYS = pd.bdate_range("2026-01-01", periods=30)


def data():
    closes = {"A": pd.Series(110.0, index=DAYS)}
    opens = {"A": pd.Series(100.0, index=DAYS)}
    now = pd.DataFrame({"symbol": ["A"], "score": [1.0], "vol": [0.1], "breadth": [0.9]})
    return closes, opens, now


def test_live_holding_is_measured_from_the_next_open(tmp_path):
    closes, opens, now = data()
    book = tmp_path / "rules.csv"
    strategy.live_update(book, now, "swing", 10, 0.0, closes, DAYS[:10], opens=opens)
    out = strategy.live_update(book, now, "swing", 10, 0.0, closes, DAYS[:11], opens=opens)
    assert out["top3"]["holdings"][0]["move_pct"] == 10.0


def test_ledger_is_measured_from_the_next_open(tmp_path):
    closes, opens, _ = data()
    new = pd.DataFrame([{"asof": DAYS[0], "horizon": "swing", "symbol": "A"}])
    live = engine.update_ledger(new, closes, DAYS, 0.0, tmp_path / "l.csv", opens=opens)
    assert live["swing"]["avg_pct"] == 10.0
