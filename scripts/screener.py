"""
Long-term research shortlist (growth + quality + trend). NOT a buy list and NOT a
multibagger predictor: it narrows the universe so you can read annual reports.

    python scripts/screener.py                      # built-in large caps
    python scripts/screener.py --file stocks.txt    # one NSE symbol per line
"""
import argparse
import csv
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# field -> (test, points). Missing data scores nothing and is reported.
RULES = {
    "revenueGrowth":   (lambda v: v >= 0.12, 2),
    "earningsGrowth":  (lambda v: v >= 0.15, 2),
    "returnOnEquity":  (lambda v: v >= 0.15, 2),
    "operatingMargins": (lambda v: v >= 0.12, 1),
    "debtToEquity":    (lambda v: v <= 60, 1),     # Yahoo reports this as a percentage
    "trailingPE":      (lambda v: 0 < v <= 45, 1),
    "above_200dma":    (bool, 1),
    "return_12m":      (lambda v: v >= 0.10, 1),
}


def usable(value):
    """The value as a finite number (or yes/no); None when Yahoo sent nothing usable."""
    if value is None or isinstance(value, bool):
        return value
    try:
        value = float(value)          # Yahoo sometimes sends the text "Infinity"
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def score(info: dict) -> tuple[int, int]:
    """Returns (points, number of fields that had data)."""
    points = known = 0
    for field, (test, weight) in RULES.items():
        value = usable(info.get(field))
        if value is None:
            continue
        known += 1
        points += weight if test(value) else 0
    return points, known


# Lenders borrow to lend, so debt and operating-margin rules say nothing about them
LENDERS = {"HDFCBANK", "ICICIBANK", "SBIN", "AXISBANK", "KOTAKBANK", "BAJFINANCE", "BAJAJFINSV"}
LABELS = {"revenueGrowth": "Sales growth", "earningsGrowth": "Profit growth", "returnOnEquity": "Return on equity",
          "operatingMargins": "Margin", "debtToEquity": "Debt/equity", "trailingPE": "P/E",
          "above_200dma": "Above 200-day", "return_12m": "12 months"}
PERCENT = {"revenueGrowth", "earningsGrowth", "returnOnEquity", "operatingMargins", "return_12m"}


def detail(symbol: str, info: dict) -> dict:
    """Each rule's value and result, scored only on the rules that apply to this company."""
    checks, points, best = [], 0, 0
    for field, (test, weight) in RULES.items():
        value = usable(info.get(field))
        missing = value is None
        unused = symbol in LENDERS and field in ("debtToEquity", "operatingMargins")
        state = "na" if unused else "missing" if missing else "pass" if test(value) else "fail"
        if not unused:
            best += weight
            points += weight if state == "pass" else 0
        text = ("" if missing else "yes" if value is True else "no" if value is False
                else f"{value * 100:.0f}%" if field in PERCENT else f"{value:.0f}")
        checks.append({"label": LABELS[field], "value": text, "state": state})
    return {"symbol": symbol, "points": points, "max": best, "checks": checks}


def fetch(symbol: str) -> dict:
    import yfinance as yf
    t = yf.Ticker(f"{symbol}.NS")
    info = dict(t.info or {})
    close = t.history(period="2y", auto_adjust=True)["Close"].dropna()
    close = close[close.index.date < datetime.now(ZoneInfo("Asia/Kolkata")).date()]   # closed days only
    if len(close) > 252:
        info["above_200dma"] = bool(close.iloc[-1] > close.tail(200).mean())
        info["return_12m"] = float(close.iloc[-1] / close.iloc[-253] - 1)
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file")
    args = ap.parse_args()
    if args.file:
        symbols = [s.strip().upper() for s in Path(args.file).read_text().splitlines() if s.strip()]
    else:
        from run_pipeline_v3 import ASSET_CONFIG
        symbols = ASSET_CONFIG["equity"]["symbols"]

    rows, details, failed = [], [], []
    for s in symbols:
        try:
            info = fetch(s)
            pts, known = score(info)
            if not known:
                raise ValueError("no data")
            details.append(detail(s, info))
            rows.append((s, pts, known))
            print(f"  {s:<14} score {pts:>2}/11   data {known}/{len(RULES)}")
        except Exception as e:
            failed.append(s)
            print(f"  {s:<14} failed: {e}")
    if len(details) * 2 < len(symbols) or not details:
        sys.exit(f"Only {len(details)} of {len(symbols)} shares returned data. "
                 "The last saved report was kept. Check your connection and run again.")
    rows.sort(key=lambda r: (-r[1], -r[2]))
    out = ROOT / "data" / "screener_results.csv"
    with out.open("w", newline="") as f:
        csv.writer(f).writerows([("symbol", "score", "fields_with_data"), *rows])
    details.sort(key=lambda d: -d["points"] / d["max"])
    (ROOT / "data" / "screener_detail.json").write_text(json.dumps({"rows": details, "failed": failed, "asked": len(symbols)}), encoding="utf-8")
    print(f"\nSaved {out}. Banks and NBFCs score badly on debt and margin rules: judge them separately.")


if __name__ == "__main__":
    main()
