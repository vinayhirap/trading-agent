import numpy as np
import pandas as pd
import pytest

from src.analytics import report


@pytest.fixture
def store(tmp_path):
    rng = np.random.default_rng(1)
    days = pd.bdate_range("2023-01-02", periods=900)
    rows = []
    for sid, (symbol, isin) in enumerate([("NIFTYBEES", "INF1"), ("LIQUIDCASE", "INF2"), ("AAA", "INE1"),
                                          ("NEW", "INE2")]):
        close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(days))))
        for i, (d, c) in enumerate(zip(days, close)):
            name = "OLD" if symbol == "NEW" and i < 400 else symbol       # renamed part way
            rows.append((d, name, sid, "EQ", isin, 1e9 - sid, 1.0, c, c * 1.01, c * 0.99, c))
    pd.DataFrame(rows, columns=report.COLS).to_parquet(tmp_path / "prices.parquet", index=False)
    return tmp_path


def test_share_keeps_history_across_a_rename(store):
    out = report.share("new", store)
    assert [p["years"] for p in out["periods"]] == [1, 3] and out["periods"][1]["beta"] is not None
    assert len(out["cones"]) == 4
    assert out["series"][-1]["date"] == out["asof"] and out["series"][0]["nifty"] > 0


def test_rotation_leaves_out_funds(store):
    names = {r["symbol"] for r in report.relative_rotation(store)["rows"]}
    assert names == {"AAA", "NEW"}
    rows = report.relative_rotation(store)["rows"]
    assert all(len(r["tail"]) == 8 and r["tail"][-1][0] == round(r["strength"], 2) for r in rows)


def test_correlation_reports_unknown_symbols(store):
    out = report.correlation(["AAA", "NEW", "ZZZ"], store)
    assert out["matrix"][0][0] == 1.0 and out["missing"] == ["ZZZ"]


def test_paper_with_nothing_yet(store, tmp_path):
    out = report.paper(tmp_path / "none.json", store)
    assert out["risk"] is None and not out["scorecard"]["passed"]


def test_missing_store_says_what_to_do(tmp_path):
    with pytest.raises(report.NoData, match="nse_sync"):
        report.share("SBIN", tmp_path)


def test_heatmap_leaves_out_funds_and_gives_changes(store):
    rows = report.heatmap(store)["rows"]
    assert {r["symbol"] for r in rows} == {"AAA", "NEW"}
    assert all(r["change"]["1D"] is not None and r["turnover"] > 0 for r in rows)


def test_screener_gives_no_yearly_figures_without_a_year_of_prices(store):
    out = report.screener(store)
    assert out["age_days"] >= 0
    for row in out["rows"]:
        assert row["price"] > 0
        assert (row["below_high"] is None) == (row["above_200"] is None)
