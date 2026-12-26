import pandas as pd
import pytest

from src.data import nse_crosscheck as xc
from src.data import nse_store as ns

DAYS = pd.to_datetime(["2025-01-08", "2025-01-09", "2025-01-10", "2025-01-13"])


def test_missed_split_is_found_and_its_line_is_readable():
    store = pd.Series([2900.0, 2810.0, 532.0, 540.0], index=DAYS)
    angel = pd.Series([580.0, 562.0, 532.0, 540.0], index=DAYS)
    diff = xc.differences(store, angel)
    assert list(diff["date"]) == [DAYS[2]]
    row = next(diff.itertuples())
    kind, factor = xc.classify("X", row, set())
    assert (kind, factor) == ("missed_in_store", 0.2)
    line = xc.as_action("X", row.date, factor)
    assert ns.price_factor(line["PURPOSE"]) == pytest.approx(0.2)
    assert ns._date(line["EX-DATE"]) == DAYS[2]
    assert xc.classify("X", row, {("X", DAYS[2])}) == ("demerger_estimate", None)


def test_unadjusted_angel_and_real_crash_are_not_suggested():
    flat = pd.Series([100.0, 100.0, 100.0, 100.0], index=DAYS)
    halved = pd.Series([200.0, 200.0, 100.0, 100.0], index=DAYS)
    row = next(xc.differences(flat, halved).itertuples())
    assert xc.classify("X", row, set()) == ("angel_not_adjusted", None)
    crash = pd.Series([100.0, 100.0, 44.0, 44.0], index=DAYS)
    assert xc.differences(crash, crash).empty


def test_most_traded_uses_latest_symbol():
    p = pd.DataFrame({"sid": [0, 0, 1], "symbol": ["OLD", "NEW", "SMALL"],
                      "date": DAYS[:3], "turnover": [100, 100, 1]})
    assert xc.liquid_securities(p, 1) == [(0, "NEW")]
