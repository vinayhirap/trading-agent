"""
Which stocks were the most traded at each month end, using only what was known then.

Membership is decided on the last trading day of a month and applies from the next trading day.
Stocks that were later delisted stay in the months where they qualified.
"""
import sys

import pandas as pd

from src.data import nse_store


def build(prices: pd.DataFrame, top: int = 200, window: int = 126, min_traded: float = 0.8,
          min_price: float = 20.0) -> pd.DataFrame:
    """
    prices: the UNADJUSTED store (adjusted prices depend on later splits).
    A stock qualifies with: a company share (ISIN INE..., so no ETFs), series EQ, price of at least
    `min_price`, and trades on `min_traded` of the last `window` sessions. Ranked by median turnover.
    """
    p = prices[prices["isin"].str.startswith("INE")].sort_values("date")
    sessions = pd.DatetimeIndex(sorted(prices["date"].unique()))
    month_ends = pd.Series(sessions, index=sessions).groupby(sessions.to_period("M")).max()
    last_session = sessions[-1]
    rows = []
    for period, day in month_ends.items():
        pos = sessions.get_loc(day)
        if pos + 1 < window:
            continue
        # the newest month counts only once it is over
        if day == last_session and day + pd.offsets.BDay(1) <= period.end_time:
            continue
        recent = p[(p["date"] >= sessions[pos - window + 1]) & (p["date"] <= day)]
        stats = recent.groupby("sid").agg(sessions=("date", "nunique"), turnover=("turnover", "median"))
        today = recent[(recent["date"] == day) & (recent["series"] == "EQ") & (recent["close"] >= min_price)]
        today = today.drop_duplicates("sid").set_index("sid")
        ok = stats[(stats["sessions"] >= min_traded * window) & stats.index.isin(today.index)]
        for rank, (sid, s) in enumerate(ok.nlargest(top, "turnover").iterrows(), 1):
            rows.append((day, rank, int(sid), today.at[sid, "symbol"], round(s["turnover"] / 1e7, 2)))
    return pd.DataFrame(rows, columns=["as_of", "rank", "sid", "symbol", "turnover_cr"])


def check_matches(universe: pd.DataFrame, table: pd.DataFrame) -> None:
    """
    Stop if universe.csv was made from another build of the store. Company ids are numbered
    again on every rebuild, so an old file silently points at other companies.
    """
    stored = set(zip(table["sid"], table["symbol"]))
    if not set(zip(universe["sid"], universe["symbol"])) <= stored:
        sys.exit("universe.csv does not match the price store. Run win\\nse_universe.ps1, then run this again.")
    if universe["as_of"].max() < table["date"].max() - pd.Timedelta(days=70):
        sys.exit("universe.csv is out of date. Run win\\nse_universe.ps1, then run this again.")


def members(universe: pd.DataFrame, day) -> pd.DataFrame:
    """The universe in force on `day`: the latest one decided BEFORE that day."""
    before = universe[universe["as_of"] < pd.Timestamp(day)]
    return before[before["as_of"] == before["as_of"].max()]


def survivors(universe: pd.DataFrame, prices: pd.DataFrame) -> pd.DataFrame:
    """Per year: how many members stopped trading later. This is what a today-only list hides."""
    last_seen = prices.groupby("sid")["date"].max()
    gone = last_seen[last_seen < prices["date"].max() - pd.Timedelta(days=30)].index
    u = universe.assign(year=universe["as_of"].dt.year, gone=universe["sid"].isin(gone))
    return u.drop_duplicates(["year", "sid"]).groupby("year").agg(members=("sid", "size"), gone=("gone", "sum"))


def load(data_dir=nse_store.DATA_DIR) -> pd.DataFrame:
    return pd.read_csv(data_dir / "universe.csv", parse_dates=["as_of"])
