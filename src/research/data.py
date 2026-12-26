"""Inputs for the baseline tests and the Today page."""
import sys

import pandas as pd

from src.data import nse_store, nse_universe
from src.ml.data import SNAPSHOT, nifty_total_return

DIVIDEND_YIELD = 0.0125      # used only when the published yield is not on disk
DAYS = 3800


def load(source: str = "nse", data_dir=nse_store.DATA_DIR) -> dict:
    """prices {symbol: frame}, market (NIFTY 50 close), eligible(day), names {key: symbol}."""
    from scripts._data import daily, quiet
    quiet()
    market = daily("NIFTY50", DAYS)
    if len(market) < 600:
        sys.exit("Could not get enough NIFTY 50 history. Check your connection.")

    if source == "yahoo":
        from run_pipeline_v3 import ASSET_CONFIG
        prices = {s: df for s in ASSET_CONFIG["equity"]["symbols"] if len(df := daily(s, DAYS)) > 260}
        if not prices:
            sys.exit("No share data from Yahoo.")
        return {"prices": prices, "market": market["close"], "eligible": None,
                "names": {s: s for s in prices}}

    if not (data_dir / "prices.parquet").exists() or not (data_dir / "universe.csv").exists():
        sys.exit("No NSE store. Run win\\nse_sync.ps1 and win\\nse_universe.ps1 first, or use --source yahoo.")
    return from_store(market["close"], data_dir)


def from_store(market: pd.Series, data_dir) -> dict:
    """Point-in-time: a share can be picked only while it was in that month's universe."""
    universe = nse_universe.load(data_dir)
    table = nse_store.load_prices(data_dir=data_dir)
    # ids are reassigned on each store rebuild, so an old universe.csv could point at other companies
    stored = set(zip(table["sid"], table["symbol"]))
    if not set(zip(universe["sid"], universe["symbol"])) <= stored:
        sys.exit("universe.csv does not match the price store. Run win\\nse_universe.ps1 again.")
    if universe["as_of"].max() < table["date"].max() - pd.Timedelta(days=70):
        sys.exit("universe.csv is out of date. Run win\\nse_universe.ps1 again.")
    table = table[table["sid"].isin(universe["sid"])]
    prices, names = {}, {}
    for sid, g in table.sort_values("date").groupby("sid"):
        g = g.drop_duplicates("date", keep="first").set_index("date")
        prices[int(sid)] = g[["open", "high", "low", "close", "volume"]]
        names[int(sid)] = g["symbol"].iloc[-1]
    by_month = {d: set(g["sid"]) for d, g in universe.groupby("as_of")}
    decided = pd.DatetimeIndex(sorted(by_month))

    def eligible(day):
        i = decided.searchsorted(day, side="left") - 1       # decided strictly before `day`
        return by_month[decided[i]] if i >= 0 else set()

    end = min(market.index[-1], table["date"].max())
    market = market[(market.index >= table["date"].min()) & (market.index <= end)]
    return {"prices": prices, "market": market, "eligible": eligible, "names": names}


def benchmark(market: pd.Series) -> tuple[pd.Series, str]:
    """NIFTY 50 with dividends over the market's dates."""
    if (SNAPSHOT / "indices" / "nifty_50.parquet").exists():
        tr = nifty_total_return()
        if tr.index[-1] >= market.index[-1] - pd.Timedelta(days=10):
            return tr.reindex(market.index).ffill().bfill(), "NIFTY 50 price plus its published dividend yield"
    daily = market.pct_change().fillna(0) + DIVIDEND_YIELD / 250
    return (1 + daily).cumprod(), f"NIFTY 50 price plus an assumed {DIVIDEND_YIELD:.2%} dividend yield"
