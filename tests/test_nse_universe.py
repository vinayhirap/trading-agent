import pandas as pd

from src.data import nse_universe as u

DAYS = pd.bdate_range("2020-01-01", "2020-06-30")


def _stock(sid, symbol, turnover, days=DAYS, isin="INE1", series="EQ", close=100.0):
    return pd.DataFrame({"sid": sid, "symbol": symbol, "date": days, "turnover": turnover,
                         "isin": isin, "series": series, "close": close})


def _prices():
    return pd.concat([
        _stock(1, "BIG", 100e7),
        _stock(2, "DIES", 90e7, DAYS[DAYS < "2020-04-01"]),        # delisted later
        _stock(3, "SMALL", 1e7),
        _stock(4, "ETF", 500e7, isin="INF1"),
        _stock(5, "PENNY", 400e7, close=5.0),
        _stock(6, "T2T", 300e7, series="BE"),
        _stock(7, "NEWIPO", 200e7, DAYS[DAYS >= "2020-06-01"]),
    ])


def _build(p):
    return u.build(p, top=2, window=40)


def test_filters_and_keeps_later_delisted():
    got = _build(_prices())
    feb = got[got["as_of"].dt.month == 2]
    assert list(feb["symbol"]) == ["BIG", "DIES"]
    june = got[got["as_of"].dt.month == 6]
    assert list(june["symbol"]) == ["BIG", "SMALL"]
    assert u.survivors(got, _prices()).loc[2020, "gone"] == 1


def test_later_data_cannot_change_earlier_months():
    full = _build(_prices())
    cut = _build(_prices().query("date <= '2020-03-31'"))
    pd.testing.assert_frame_equal(full[full["as_of"] <= "2020-03-31"].reset_index(drop=True), cut)


def test_membership_starts_the_day_after_it_is_decided():
    got = _build(_prices())
    end_mar = got[got["as_of"].dt.month == 3]["as_of"].iat[0]
    assert u.members(got, end_mar)["as_of"].max() < end_mar
    assert u.members(got, end_mar + pd.Timedelta(days=1))["as_of"].max() == end_mar


def test_unfinished_month_is_left_out():
    got = _build(_prices().query("date <= '2020-05-15'"))
    assert got["as_of"].max().month == 4
