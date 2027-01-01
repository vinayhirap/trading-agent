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


PLEDGE_FILE = ROOT / "data" / "pledge.csv"      # typed by the owner: symbol,pledge_pct,as_of


def pledges() -> dict:
    if not PLEDGE_FILE.exists():
        return {}
    with PLEDGE_FILE.open(newline="", encoding="utf-8-sig") as f:
        return {r["symbol"].strip().upper(): f"{r['pledge_pct']}% ({r['as_of']})"
                for r in csv.DictReader(f) if r.get("symbol") and r.get("pledge_pct")}


def growth_3y(statement, row: str) -> float | None:
    """Yearly growth over the last three financial years; needs four of them."""
    try:
        new, old = float(statement.loc[row].iloc[0]), float(statement.loc[row].iloc[3])
    except (KeyError, IndexError, TypeError, ValueError, AttributeError):
        return None
    return (new / old) ** (1 / 3) - 1 if new > 0 and old > 0 else None


def extras(symbol: str, info: dict, pledged: dict | None = None) -> list:
    """Shown beside the score, never added to it. A missing number stays blank."""
    cap, ocf = usable(info.get("marketCap")), usable(info.get("operatingCashflow"))
    cover = usable(info.get("interest_cover"))
    lender = symbol in LENDERS
    return [
        {"label": "Price / cash flow", "value": "" if lender or not cap or not ocf or ocf <= 0 else f"{cap / ocf:.0f}x"},
        {"label": "Interest cover", "value": "" if lender or cover is None else f"{cover:.1f}x"},
        *[{"label": label, "value": "" if usable(info.get(k)) is None else f"{info[k] * 100:.0f}%"}
          for label, k in (("Sales 3y a year", "sales_3y"), ("Profit 3y a year", "profit_3y"))],
        {"label": "Promoter pledge", "value": (pledged or {}).get(symbol, "")},
    ]


def interest_cover(statement) -> float | None:
    """EBIT / interest expense from the latest annual statement."""
    try:
        latest = statement.iloc[:, 0]
        ebit, interest = float(latest["EBIT"]), abs(float(latest["Interest Expense"]))
        return ebit / interest if interest else None
    except (KeyError, IndexError, TypeError, ValueError, AttributeError):
        return None


def fetch(symbol: str) -> dict:
    import yfinance as yf
    t = yf.Ticker(f"{symbol}.NS")
    info = dict(t.info or {})
    close = t.history(period="2y", auto_adjust=True)["Close"].dropna()
    close = close[close.index.date < datetime.now(ZoneInfo("Asia/Kolkata")).date()]   # closed days only
    if len(close) > 252:
        info["above_200dma"] = bool(close.iloc[-1] > close.tail(200).mean())
        info["return_12m"] = float(close.iloc[-1] / close.iloc[-253] - 1)
    try:
        statement = t.income_stmt
        info["interest_cover"] = interest_cover(statement)
        info["sales_3y"] = growth_3y(statement, "Total Revenue")
        info["profit_3y"] = growth_3y(statement, "Net Income")
    except Exception:
        info["interest_cover"] = None
    if len(close):
        info["last_close"] = float(close.iloc[-1])
        info["closes"] = close
    return info


RECORD_AFTER_DAYS, TOP = 30, 5


def track_record(folder: Path, closes: dict, today) -> list:
    """
    What each saved shortlist did since: the average move of its TOP best-scored shares against
    all of them. Both prices come from today's adjusted series, so splits and dividends line up.
    """
    out = []
    for path in sorted(folder.glob("*.csv")):
        try:
            day = datetime.strptime(path.stem, "%Y-%m-%d").date()
            with path.open(newline="") as f:
                ranked = [row["symbol"] for row in csv.DictReader(f)]
        except (ValueError, KeyError, OSError):
            continue
        age = (today - day).days
        if age < RECORD_AFTER_DAYS:
            continue
        moves = {}
        for symbol in ranked:
            series = closes.get(symbol)
            if series is None or not len(series):
                continue
            before = series[series.index.date < day]          # what was known on the day
            if len(before):
                moves[symbol] = (float(series.iloc[-1]) / float(before.iloc[-1]) - 1) * 100
        top = [moves[s] for s in ranked[:TOP] if s in moves]
        if top and len(moves) > TOP:
            out.append({"date": str(day), "days": age, "shares": len(moves),
                        "top_pct": round(sum(top) / len(top), 1),
                        "all_pct": round(sum(moves.values()) / len(moves), 1)})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file")
    args = ap.parse_args()
    if args.file:
        symbols = [s.strip().upper() for s in Path(args.file).read_text().splitlines() if s.strip()]
    else:
        from run_pipeline_v3 import ASSET_CONFIG
        symbols = ASSET_CONFIG["equity"]["symbols"]

    rows, details, failed, closes = [], [], [], {}
    for s in symbols:
        try:
            info = fetch(s)
            pts, known = score(info)
            if not known:
                raise ValueError("no data")
            closes[s] = info.get("closes")
            details.append({**detail(s, info), "extra": extras(s, info, pledges()), "close": info.get("last_close")})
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
    past = ROOT / "data" / "screener_history"
    record = track_record(past, closes, datetime.now(ZoneInfo("Asia/Kolkata")).date())
    (ROOT / "data" / "screener_detail.json").write_text(json.dumps(
        {"rows": details, "failed": failed, "asked": len(symbols), "record": record}), encoding="utf-8")
    past.mkdir(exist_ok=True)
    with (past / f"{datetime.now(ZoneInfo('Asia/Kolkata')):%Y-%m-%d}.csv").open("w", newline="") as f:
        csv.writer(f).writerows([("symbol", "points", "max", "close"),
                                 *[(d["symbol"], d["points"], d["max"], d["close"]) for d in details]])
    print(f"\nSaved {out}. Banks and NBFCs score badly on debt and margin rules: judge them separately.")


if __name__ == "__main__":
    main()
