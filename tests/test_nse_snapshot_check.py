import pandas as pd

from src.data import nse_snapshot_check as sc

DAYS = pd.to_datetime(["2025-01-08", "2025-01-09", "2025-01-10", "2025-01-13"])


def _frame(raw, adj):
    return pd.DataFrame({"raw": raw, "adj": adj}, index=DAYS)


def test_finds_wrong_price_and_missed_split():
    prices = pd.DataFrame({"sid": 0, "symbol": "ABC", "date": DAYS, "close": [1000.0, 1000.0, 200.0, 200.0],
                           "adj_factor": [0.2, 0.2, 1.0, 1.0]})
    store = sc.store_frames(prices)
    # snapshot missed the split, and has one wrong quoted price
    theirs = {"ABC": _frame([1000.0, 1000.0, 200.0, 250.0], [1000.0, 1000.0, 200.0, 200.0])}
    summary, found = sc.compare(theirs, store, pd.DataFrame({"symbol": ["ABC", "GONE"]}))
    assert summary["quoted_price_differs"] == 1
    assert summary["adjusted_move_differs_in_universe"] == 1
    assert summary["universe_stocks_not_in_snapshot"] == 1
    assert list(found[found.issue == "adjusted_move"].date) == [DAYS[2]]


def test_identical_data_is_clean():
    f = _frame([10.0, 11.0, 12.0, 13.0], [10.0, 11.0, 12.0, 13.0])
    summary, found = sc.compare({"A": f}, {"A": f})
    assert found.empty and summary["days_compared"] == 4


def test_reads_snapshot_layout_and_skips_sme(tmp_path):
    (tmp_path / "store").mkdir()
    pd.DataFrame({"key": ["K1", "K2"], "symbol": ["AAA", "SMEX"], "status": "active",
                  "is_sme": [False, True]}).to_parquet(tmp_path / "symbol_master.parquet")
    for key in ("K1", "K2"):
        pd.DataFrame({"date": DAYS, "close": 100.0, "adj_factor": 4.0}).to_parquet(tmp_path / "store" / f"{key}.parquet")
    got = dict(sc.snapshot_frames(tmp_path))
    assert list(got) == ["AAA"] and got["AAA"]["adj"].iat[0] == 25.0
