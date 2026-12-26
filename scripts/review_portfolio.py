"""
Review the shares you hold.

    python scripts/review_portfolio.py                              # reads your Groww holdings
    python scripts/review_portfolio.py --saved                      # no Groww call
    python scripts/review_portfolio.py --import-csv holdings.csv    # without the Groww API

Groww keys go in .env: GROWW_TOTP_TOKEN and GROWW_TOTP_SECRET.
CSV columns: Symbol (NSE), Quantity, Average Buy Price.
"""
import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts._data import daily, quiet
from scripts.screener import RULES, fetch, score
from src.portfolio.groww_api import GrowwError, credentials, fetch_holdings
from src.portfolio.groww_connector import GrowwConnector
from src.portfolio.review import review

ORDER = ["EXIT REVIEW", "TRIM REVIEW", "HOLD, DO NOT ADD", "ADD CANDIDATE", "HOLD", "NO DATA"]


def import_csv(connector: GrowwConnector, path: Path) -> None:
    if not path.is_file():
        sys.exit(f"File not found: {path}\nCreate it with the first line: Symbol,Quantity,Average Buy Price")
    text = path.read_text(encoding="utf-8-sig", errors="replace")
    old = list(connector._holdings)
    connector._holdings = []
    count = connector.load_from_csv(text)
    if not count:
        connector._holdings = old
        connector._save()
        sys.exit("No holdings read. The first line must be: Symbol,Quantity,Average Buy Price")
    rows = sum(1 for _ in csv.DictReader(text.splitlines()))
    print(f"Imported {count} of {rows} rows." + ("  Check the skipped rows." if count < rows else ""))


def sync_groww(connector: GrowwConnector) -> None:
    """Replace the saved holdings with Groww's. A failed or empty reply changes nothing."""
    try:
        holdings = fetch_holdings()
    except GrowwError as e:
        sys.exit(f"{e}\nSaved holdings are unchanged. Use --saved to review them anyway.")
    if not holdings:
        sys.exit("Groww returned no holdings. Saved holdings are unchanged.")
    connector._holdings = holdings
    connector._save()
    print(f"Read {len(holdings)} holdings from Groww.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--import-csv")
    ap.add_argument("--saved", action="store_true", help="do not call Groww")
    args = ap.parse_args()
    quiet()
    connector = GrowwConnector()
    if args.import_csv:
        import_csv(connector, Path(args.import_csv))
    elif not args.saved:
        if credentials():
            sync_groww(connector)
        else:
            print("Groww keys not found in .env: using saved holdings.")
    holdings = connector._holdings
    if not holdings:
        sys.exit("No holdings saved. Add the Groww keys to .env, or use --import-csv.")

    market = daily("NIFTY50", 800)
    if market.empty:
        sys.exit("Could not get NIFTY 50 data. Check your connection.")

    data = []
    for h in holdings:
        df = daily(h["symbol"], 800)
        try:
            points, known = score(fetch(h["symbol"]))
        except Exception:
            points, known = 0, 0
        close = df["close"] if not df.empty else market["close"].iloc[:0]
        data.append((h, close, points if known >= len(RULES) - 2 else None))

    value = lambda h, close: h["quantity"] * (close.iloc[-1] if len(close) else h["avg_buy_price"])
    total = sum(value(h, c) for h, c, _ in data)
    rows = [review(h["symbol"], c, market["close"], h["avg_buy_price"], value(h, c) / total, s)
            for h, c, s in data]
    rows.sort(key=lambda r: (ORDER.index(r["action"]), -r["weight_pct"]))

    print(f"\nPrices to {market.index[-1].date()}. Rules of thumb, not backtested and not advice.")
    for r in rows:
        print(f"\n{r['symbol']:<12} {r['action']:<18} {r['weight_pct']}% of portfolio"
              + (f", {r['pnl_pct']:+}% on cost" if "pnl_pct" in r else ""))
        print(f"    {r['why']}")
    out = ROOT / "data" / "portfolio_review.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        fields = ["symbol", "action", "weight_pct", "pnl_pct", "price", "score", "why"]
        writer = csv.DictWriter(f, fieldnames=fields, restval="")
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved {out} (private: it is not committed).\n"
          "Banks and NBFCs score low on debt and margin rules; judge them separately.\n"
          "Before selling, check the tax on the gain and read the company's latest results.")


if __name__ == "__main__":
    main()
