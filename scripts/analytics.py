"""
Read-only reports. Needs the NSE store (win\\nse_sync.ps1) except for `score`, which only uses it for NIFTY.

    python scripts/analytics.py score              # closed paper trades against the success rules
    python scripts/analytics.py risk               # 1-day value at risk of open paper positions
    python scripts/analytics.py vol SBIN RELIANCE  # volatility cones
    python scripts/analytics.py rotation           # relative rotation of the most traded shares
    python scripts/analytics.py rotation --test    # did each quadrant beat NIFTY afterwards?
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd

from config.settings import settings
from src.analytics import rotation, stats, volatility
from src.analytics.report import is_etf
from src.data import nse_store
from src.risk.protections import whole_trades

LEDGER = ROOT / "data" / "paper_trades.json"
BENCH = "NIFTYBEES"                      # ETF: tracks the NIFTY 50 price, dividends reinvested by the fund


def store() -> pd.DataFrame:
    try:
        df = nse_store.load_prices()
    except FileNotFoundError:
        sys.exit("No NSE store. Run win\\nse_sync.ps1 first.")
    print(f"NSE store to {pd.Timestamp(df['date'].max()).date()}")
    return df


def wide(df: pd.DataFrame, symbols) -> pd.DataFrame:
    d = df[df["symbol"].isin(symbols)].drop_duplicates(["date", "symbol"], keep="last")
    out = d.pivot(index="date", columns="symbol", values="close")
    out.index = pd.to_datetime(out.index)
    return out.sort_index()


def ledger() -> dict:
    if not LEDGER.exists():
        sys.exit("No paper ledger yet (data\\paper_trades.json).")
    return json.loads(LEDGER.read_text(encoding="utf-8"))


def score(args):
    data = ledger()
    trades = whole_trades(data.get("closed_trades", []), data.get("positions", {}))
    bench = None
    if (nse_store.DATA_DIR / "prices.parquet").exists():
        bench = wide(store(), [BENCH]).get(BENCH)
    card = stats.scorecard(trades, data.get("initial_capital", settings.INITIAL_CAPITAL), bench)
    for k, v in card.items():
        if k not in ("checks", "passed"):
            print(f"{k:<18}{v}")
    print()
    for k, ok in card["checks"].items():
        print(f"{'PASS' if ok else 'FAIL'}  {k}")
    print("\nVERDICT:", "PASSED" if card["passed"] else "NOT READY for real money")


def risk(args):
    data = ledger()
    positions = data.get("positions", {})
    if not positions:
        return print("No open paper positions.")
    closes = wide(store(), list(positions))
    values = {}
    for s, p in positions.items():
        price = closes[s].dropna().iloc[-1] if s in closes else p["entry_price"]
        values[s] = p["quantity"] * price
    out = stats.portfolio_risk(values, closes)
    print(f"Open value Rs {sum(values.values()):,.0f}")
    if out["var95_rs"] is None:
        print("Not enough history for value at risk.")
    else:
        limit = data.get("initial_capital", settings.INITIAL_CAPITAL) * settings.MAX_DAILY_LOSS_PCT
        print(f"1-day VaR 95%: Rs {out['var95_rs']:,.0f}; average loss beyond it: Rs {out['es95_rs']:,.0f} "
              f"({out['days']} days). Daily loss limit: Rs {limit:,.0f}.")
        print("Gaps can be larger than both, and a stop does not protect against a gap.")
    if out["missing"]:
        print("Not in the NSE store, left out:", ", ".join(out["missing"]))


def vol(args):
    df = store()
    for s in args.symbols:
        d = df[df["symbol"] == s.upper()].sort_values("date")
        table = volatility.cones(d.reset_index(drop=True))
        print(f"\n{s.upper()} (Yang-Zhang, annualised)")
        print(table.round(3).to_string(index=False) if len(table) else "not enough history")


def rotate(args):
    df = store()
    if args.test:                        # shares are chosen date by date, from what was known then
        d = df[(df["series"] == "EQ") & ~is_etf(df["isin"])]
        d = d.drop_duplicates(["date", "sid"], keep="last")
        closes, turnover = (d.pivot(index="date", columns="sid", values=c) for c in ("close", "turnover"))
        closes.index = turnover.index = pd.to_datetime(closes.index)
        bench = wide(df, [BENCH])[BENCH].reindex(closes.index)
        table = rotation.forward_test(closes, bench, eligible=rotation.liquid_mask(turnover, args.top))
        print(table.round(3).to_string(index=False))
        print("\nBefore charges; a round trip costs about 0.7 to 1% at this capital. Compare each row with `all`.")
        return
    recent = df[(df["date"] > sorted(df["date"].unique())[-63]) & (df["series"] == "EQ")]
    liquid = recent[~is_etf(recent["isin"])].groupby("symbol")["turnover"].median()
    names = [s.upper() for s in args.symbols] or liquid.nlargest(args.top).index.tolist()
    closes = wide(df, names + [BENCH])
    bench = closes.pop(BENCH)
    print(rotation.latest(closes, bench).round(1).to_string(index=False))
    print("\nDescription of the past, not a buy list.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("score").set_defaults(run=score)
    sub.add_parser("risk").set_defaults(run=risk)
    p = sub.add_parser("vol")
    p.add_argument("symbols", nargs="+")
    p.set_defaults(run=vol)
    p = sub.add_parser("rotation")
    p.add_argument("symbols", nargs="*")
    p.add_argument("--top", type=int, default=200)
    p.add_argument("--test", action="store_true")
    p.set_defaults(run=rotate)
    args = ap.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
