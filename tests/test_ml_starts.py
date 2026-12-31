import numpy as np
import pandas as pd

from src.ml import engine
from tests.test_ml import frame


def test_a_new_day_does_not_move_past_sample_dates():
    items = [(f"S{i}", "listed", frame(600, seed=i)) for i in range(3)]
    cal = pd.DatetimeIndex(items[0][2]["date"])
    before = set(engine.build_panel(items, cal[:-1])["date"]) - {cal[-2]}
    after = set(engine.build_panel(items, cal)["date"])
    assert before <= after and cal[-1] in after


def test_whole_run_covers_every_start_day(tmp_path, monkeypatch):
    # the engine needs 100 shares on a day, and about 1,400 days for every horizon
    items = [(f"S{i}", "listed", frame(1400, seed=i, start="2013-01-01")) for i in range(105)]
    days = items[0][2]["date"]
    monkeypatch.setattr(engine.mldata, "stocks", lambda *a: iter(items))
    monkeypatch.setattr(engine.mldata, "nifty_total_return",
                        lambda *a: pd.Series(range(1000, 1000 + len(days)), index=pd.DatetimeIndex(days), dtype=float))
    class Quick:                                # the model itself is not under test
        def fit(self, X, y):
            return self

        def predict(self, X):
            return np.nan_to_num(X.iloc[:, 0].to_numpy(float))

    monkeypatch.setattr(engine, "make_model", Quick)
    rep = engine.run(out=tmp_path, ledger=tmp_path / "ledger.csv", log=lambda *a: None)
    top = rep["horizons"]["medium"]["top"]["3"]
    assert top["starts"] == 65                  # 5 grids x 13 offsets
    assert rep["horizons"]["medium"]["rules"]["variants"]["top3"]["all"]["cagr_pct"] is not None
    assert top["worst_start_cagr_pct"] <= top["model_cagr_pct"] <= top["best_start_cagr_pct"]
    assert top["daily_min_dd_pct"] <= top["daily_max_dd_pct"]
