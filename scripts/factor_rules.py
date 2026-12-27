"""
Run the three quarterly rules of src/research/factors.py, and the monthly momentum rule fixed earlier.

It uses the NSE history snapshot that the ML code downloads.
    python scripts/factor_rules.py            # downloads it first if missing (about 400 MB)
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts._data import quiet
from scripts.swing_nse import prepare
from src.data import nse_universe
from src.ml import data as mldata
from src.research import factors
from src.strategy import momentum, swing

OUT = ROOT / "data" / "research" / "factor_rules.json"


def load():
    """One long table of adjusted prices, the month-end universe, and NIFTY 50 (price and with dividends)."""
    if not (mldata.SNAPSHOT / "symbol_master.parquet").exists():
        mldata.fetch()
    master = pd.read_parquet(mldata.SNAPSHOT / "symbol_master.parquet")
    company = set(master.loc[master["isin"].astype(str).str.startswith("INE"), "symbol"])
    frames = []
    for sid, (symbol, _, df) in enumerate(mldata.stocks()):
        if symbol in company:
            frames.append(df[["date", "series", "open", "high", "low", "close", "volume", "turnover",
                              "raw_close"]].assign(sid=sid, symbol=symbol, isin="INE"))
    table = pd.concat(frames, ignore_index=True)
    # membership is decided on the price actually quoted that day
    universe = nse_universe.build(table.assign(close=table["raw_close"].fillna(table["close"])))
    index = pd.read_parquet(mldata.SNAPSHOT / "indices" / "nifty_50.parquet").sort_values("date")
    price = index.set_index("date")["close"].astype(float)
    return table, universe, price, mldata.nifty_total_return()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--capital", type=float, default=25000)
    args = ap.parse_args()
    quiet()
    table, universe, price, total = load()
    days = price.index.intersection(pd.DatetimeIndex(table["date"].unique())).sort_values()
    days = days[days >= table["date"].min()]
    wanted = table[table["sid"].isin(universe["sid"])]
    bars = {k: wanted.pivot_table(index="date", columns="sid", values=k).reindex(days)
            for k in ("open", "low", "close")}
    decide = factors.quarter_ends(days)
    members = {d: list(g["sid"]) for d, g in universe.groupby("as_of") if d in decide}
    print(f"{len(bars['close'].columns)} shares, {days[0].date()} to {days[-1].date()}", flush=True)
    m = factors.measures(bars["close"])

    out = {"data_to": str(days[-1].date()), "capital": args.capital, "rules": {}}
    for rule in factors.RULES:
        for sizing in factors.SIZING:
            equity, trades, invested = factors.backtest(rule, sizing, bars, m, members, args.capital)
            r = factors.judge(equity, total.reindex(days).ffill(), trades)
            r["invested_pct"] = round(invested * 100)
            out["rules"][f"{rule}/{sizing}"] = r
            show(f"{rule} / {sizing}", r)

    prices, _, _ = prepare(table, universe, days)
    monthly = {d: list(g["sid"]) for d, g in universe.groupby("as_of")}
    index_close = price.reindex(days)
    for sizing in ("rules", "full"):
        equity, trades = momentum.backtest(prices, index_close, args.capital, monthly, sizing)
        r = out["rules"][f"monthly_momentum/{sizing}"] = swing.judge(equity, index_close, trades)
        print(f"\nmonthly_momentum / {sizing} (NIFTY without dividends): {'PASSED' if r['passed'] else 'FAILED'}")
        for half in ("first_half", "second_half"):
            print(f"  {half}: rule {r[half]['rule']}  NIFTY {r[half]['nifty']}")
        for reason in r["reasons"]:
            print(f"  - {reason}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2))


def show(name: str, r: dict) -> None:
    print(f"\n{name}: {'PASSED' if r['passed'] else 'FAILED'}  ({r['trades']} trades, {r['invested_pct']}% invested)")
    for part in ("first_half", "second_half", "whole"):
        a, b = r[part]["rule"], r[part]["nifty"]
        print(f"  {part:<12} {a['cagr_pct']:>7}% a year, fall {a['worst_fall_pct']}%   "
              f"NIFTY+div {b['cagr_pct']:>6}%, fall {b['worst_fall_pct']}%")
    for reason in r["reasons"]:
        print(f"  - {reason}")


if __name__ == "__main__":
    main()
