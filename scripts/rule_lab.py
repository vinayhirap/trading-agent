"""Test the intraday rules on NIFTY 5-minute candles.    python scripts/rule_lab.py [--days 730] [--csv file]"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd

from src.backtesting.intraday_rules import RULES, first_candles_stat
from src.backtesting.nsp_backtest import prepare, simulate

NEEDED = 100


def verdict(r: dict, first: dict, second: dict) -> str:
    reasons = []
    if r["trades"] < NEEDED:
        reasons.append(f"only {r['trades']} trades")
    if not (first["expectancy_rs"] > 0 and second["expectancy_rs"] > 0):
        reasons.append("not positive in both halves")
    if not r["return_pct"] > r["buy_and_hold_pct"]:
        reasons.append("did not beat holding")
    return "PASS (paper test next)" if not reasons else "FAIL: " + ", ".join(reasons)


def test(df: pd.DataFrame, capital: float = 25_000, scale: float = 0.01) -> dict:
    half = sorted(set(df.index.date))[len(set(df.index.date)) // 2]
    parts = (df, df[df.index.date < half], df[df.index.date >= half])
    out = {}
    for name, rule in RULES.items():
        full, first, second = (simulate(p, sigs, capital, scale, exits) for p in parts
                               for sigs, exits in [rule(p)])
        keep = ("trades", "expectancy_rs", "return_pct", "buy_and_hold_pct", "max_drawdown_pct", "win_rate_pct")
        out[name] = {**{k: full[k] for k in keep}, "first_half_rs": first["expectancy_rs"],
                     "second_half_rs": second["expectancy_rs"], "verdict": verdict(full, first, second)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=730)
    ap.add_argument("--csv")
    args = ap.parse_args()
    if args.csv:
        raw = pd.read_csv(args.csv, index_col=0, parse_dates=True)
    else:
        from scripts.nsp_backtest import download
        raw = download("NIFTY50", args.days)
    df = prepare(raw)
    results = test(df)
    stat = first_candles_stat(df)
    print(f"NIFTY 5-minute, {df.index[0].date()} to {df.index[-1].date()}, traded as an ETF, Rs 25,000")
    for name, r in results.items():
        print(f"{name}: trades {r['trades']:>4}  per trade Rs {r['expectancy_rs']:>8}  return {r['return_pct']:>7}%  "
              f"hold {r['buy_and_hold_pct']}%  {r['verdict']}")
    print(f"Item 22: {stat['same_way_pct']}% of {stat['days']} days kept going after 09:30")
    print(f"{len(results)} rules tried at once: one passing by luck would not be surprising.")
    (ROOT / "data" / "rule_lab.json").write_text(json.dumps(
        {"from": str(df.index[0].date()), "to": str(df.index[-1].date()), "rules": results, "first_candles": stat},
        indent=1, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
