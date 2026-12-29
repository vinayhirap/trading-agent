import json
from pathlib import Path

import pandas as pd
import pytest

from scripts.build_ml_page import OUT, render
from src.ml import engine, strategy


def test_saved_page_matches_template():
    assert OUT.read_text(encoding="utf-8") == render()


def test_failed_write_keeps_old_record(tmp_path, monkeypatch):
    path = tmp_path / "ledger.csv"
    path.write_text("old")

    def boom(*a):
        raise OSError("disk full")

    monkeypatch.setattr(engine.os, "replace", boom)
    with pytest.raises(OSError):
        engine.write_atomic(path, "new")
    assert path.read_text() == "old"


def test_live_cost_uses_position_size(tmp_path):
    days = pd.bdate_range("2026-01-01", periods=30)
    closes = {"A": pd.Series(100.0, index=days)}
    now = pd.DataFrame({"symbol": ["A"], "score": [1.0], "vol": [0.1], "breadth": [0.9]})
    cost_of = lambda size: 24 / size          # a flat fee weighs more on a small position
    book = tmp_path / "rules.csv"
    strategy.live_update(book, now, "swing", 5, 0.003, closes, days[:10], cost_of=cost_of, capital=24000)
    out = strategy.live_update(book, now, "swing", 20, 0.003, closes, days, cost_of=cost_of, capital=24000)
    assert out["safe"]["total_pct"] == round(-(24 / 4800) * 0.2 * 100, 1)
