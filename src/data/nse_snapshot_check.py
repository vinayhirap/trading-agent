"""
Check the third-party history snapshot used by src/ml (data/nse_full) against the local NSE store.

Two questions, on the days both have:
  1. is the quoted close the same? (both claim to come from NSE files)
  2. is the adjusted daily move the same? (a difference means a split, bonus or demerger handled differently)
"""
from pathlib import Path

import pandas as pd

from src.data import nse_crosscheck

ROOT = Path(__file__).resolve().parents[2]
SNAPSHOT = ROOT / "data" / "nse_full"
PRICE_TOLERANCE = 0.005


def snapshot_frames(snapshot: Path = SNAPSHOT):
    """Yield (symbol, frame indexed by date with `raw` and `adj` close)."""
    master = pd.read_parquet(snapshot / "symbol_master.parquet")
    files = {p.stem.lower(): p for p in (snapshot / "store").glob("*.parquet")}
    for row in master[~master["is_sme"].astype(bool)].itertuples():
        path = files.get(str(row.key).lower())
        if path is None:
            continue
        df = pd.read_parquet(path, columns=["date", "close", "adj_factor"]).sort_values("date")
        df = df.drop_duplicates("date").set_index("date")
        yield row.symbol, pd.DataFrame({"raw": df["close"], "adj": df["close"] / df["adj_factor"]})


def store_frames(prices: pd.DataFrame) -> dict:
    """The same shape from the unadjusted store, keyed by each security's latest symbol."""
    prices = prices.sort_values("date")
    latest = prices.groupby("sid")["symbol"].last()
    last_day = prices.groupby("sid")["date"].max()
    out = {}
    for sid, g in prices.groupby("sid"):
        symbol = latest[sid]
        if symbol in out and out[symbol][0] >= last_day[sid]:        # reused symbol: keep the newer company
            continue
        g = g.drop_duplicates("date").set_index("date")
        out[symbol] = (last_day[sid], pd.DataFrame({"raw": g["close"], "adj": g["close"] * g["adj_factor"]}))
    return {s: frame for s, (_, frame) in out.items()}


def compare(snapshot: dict, store: dict, universe: pd.DataFrame | None = None) -> tuple[dict, pd.DataFrame]:
    """(summary, one row per disagreement)."""
    liquid = set(universe["symbol"]) if universe is not None else set()
    days = wrong_price = matched = 0
    rows = []
    for symbol, ours in store.items():
        theirs = snapshot.get(symbol)
        if theirs is None:
            continue
        both = ours.index.intersection(theirs.index)
        if both.empty:
            continue
        matched += 1
        days += len(both)
        off = (theirs.loc[both, "raw"] / ours.loc[both, "raw"] - 1).abs() > PRICE_TOLERANCE
        wrong_price += int(off.sum())
        rows += [(symbol, d, "quoted_price", theirs.at[d, "raw"], ours.at[d, "raw"]) for d in off[off].index]
        for r in nse_crosscheck.differences(ours["adj"], theirs["adj"]).itertuples():
            rows.append((symbol, r.date, "adjusted_move", r.angel_move, r.store_move))
    found = pd.DataFrame(rows, columns=["symbol", "date", "issue", "snapshot", "store"])
    found["in_universe"] = found["symbol"].isin(liquid)
    moves = found[found["issue"] == "adjusted_move"]
    summary = {
        "stocks_compared": matched,
        "store_stocks_not_in_snapshot": len(set(store) - set(snapshot)),
        "universe_stocks_not_in_snapshot": len(liquid - set(snapshot)),
        "days_compared": days,
        "quoted_price_differs": wrong_price,
        "quoted_price_differs_pct": round(100 * wrong_price / days, 4) if days else None,
        "adjusted_move_differs": len(moves),
        "adjusted_move_differs_in_universe": int(moves["in_universe"].sum()),
    }
    return summary, found
