"""
Why do so few swing trades win? Reads the NSE store, changes nothing but data/nse/swing_audit.csv.

    python scripts/swing_audit.py

Runs the same test as swing_nse.py, then reports (1) trades that sit on a large price jump or an
unconfirmed corporate action, which may be an unadjusted split, and (2) the same run without charges.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config.settings import settings
from scripts._data import daily, quiet
from scripts.swing_nse import prepare
from src.data import nse_store, nse_universe
from src.strategy import swing

JUMP_DOWN, JUMP_UP = 0.75, 1.35      # a 1:2 bonus left unadjusted shows as 0.67
LOOKBACK = 200                       # sessions the entry rule looks back over


def jump_days(df: pd.DataFrame) -> pd.DatetimeIndex:
    """Days whose open or close moved more than a normal day can, against the last close."""
    df = df.dropna(subset=["close"])
    before = df["close"].shift()
    odd = pd.Series(False, index=df.index)
    for column in ("open", "close"):
        ratio = df[column] / before
        odd |= (ratio < JUMP_DOWN) | (ratio > JUMP_UP)
    return df.index[odd]


def flag(trades: list, prices: dict, names: dict, doubtful: set) -> pd.DataFrame:
    rows, jumps = [], {}
    for t in trades:
        sid = t["symbol"]
        df = prices[sid].dropna(subset=["close"])
        if sid not in jumps:
            jumps[sid] = jump_days(df)
        start = df.index[max(df.index.searchsorted(t["entry_date"]) - LOOKBACK, 0)]
        held = jumps[sid][(jumps[sid] >= t["entry_date"]) & (jumps[sid] <= t["exit_date"])]
        earlier = jumps[sid][(jumps[sid] >= start) & (jumps[sid] < t["entry_date"])]
        rows.append({"symbol": names[sid], "entry": t["entry_date"].date(), "exit": t["exit_date"].date(),
                     "sessions": int(((df.index >= t["entry_date"]) & (df.index <= t["exit_date"])).sum()),
                     "pnl": round(t["pnl"], 2), "reason": t["reason"],
                     "jump_while_held": " ".join(str(d.date()) for d in held),
                     "jump_before_entry": " ".join(str(d.date()) for d in earlier),
                     "unconfirmed_action": sid in doubtful})
    return pd.DataFrame(rows)


def line(title: str, pnl: pd.Series) -> str:
    if not len(pnl):
        return f"{title:<38} 0 trades"
    return (f"{title:<38} {len(pnl):>4} trades, {(pnl > 0).mean() * 100:5.1f}% won, "
            f"average Rs {pnl.mean():8.2f}, total Rs {pnl.sum():9.0f}")


def without_charges(prices, index_close, capital, allowed) -> list:
    real = swing.leg_charges
    swing.leg_charges = lambda *a, **k: {"total": 0.0}
    try:
        return swing.backtest(prices, index_close, capital, allowed=allowed)[1]
    finally:
        swing.leg_charges = real


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--capital", type=float, default=settings.INITIAL_CAPITAL)
    args = ap.parse_args()
    quiet()
    if not (nse_store.DATA_DIR / "universe.csv").exists():
        sys.exit("No universe yet. Run win\\nse_sync.ps1 and then win\\nse_universe.ps1.")
    print("Loading the NSE store...")
    store = nse_store.load_prices(adjusted=True)
    universe = nse_universe.load()
    nse_universe.check_matches(universe, store)
    market = daily("NIFTY50", (pd.Timestamp.now() - store["date"].min()).days + 5)
    if market.empty:
        sys.exit("Could not download NIFTY 50. Try again in a few minutes.")
    close = market["close"][(market.index >= store["date"].min()) & (market.index <= store["date"].max())]
    prices, allowed, names = prepare(store, universe, close.index)

    actions = pd.read_csv(nse_store.DATA_DIR / "actions.csv")
    bad = set(actions.loc[actions["status"].isin(["unconfirmed", "unreadable"]), "symbol"])
    doubtful = set(store.loc[store["symbol"].isin(bad), "sid"])

    print("Running the test twice (with and without charges). This takes several minutes.")
    trades = swing.backtest(prices, close, args.capital, allowed=allowed)[1]
    if not trades:
        sys.exit("The test made no trades.")
    table = flag(trades, prices, names, doubtful)
    out = nse_store.DATA_DIR / "swing_audit.csv"
    table.to_csv(out, index=False)

    held = table["jump_while_held"] != ""
    print("\n" + line("All trades", table["pnl"]))
    print(line("Price jump while held", table.loc[held, "pnl"]))
    print(line("Without those", table.loc[~held, "pnl"]))
    print(line("Price jump in the 200 days before", table.loc[table["jump_before_entry"] != "", "pnl"]))
    print(line("Shares with an unconfirmed action", table.loc[table["unconfirmed_action"], "pnl"]))
    free = pd.Series([t["pnl"] for t in without_charges(prices, close, args.capital, allowed)], dtype=float)
    print(line("Same test with NO charges", free))
    print("\nHow trades ended:", table["reason"].value_counts().to_dict())
    print("Sessions held, median:", int(table["sessions"].median()))
    if held.any():
        print("\nTrades with a jump while held (check these against NSE announcements):")
        print(table.loc[held, ["symbol", "entry", "exit", "pnl", "jump_while_held"]].to_string(index=False))
    print(f"\nEvery trade: {out}")


if __name__ == "__main__":
    main()
