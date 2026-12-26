"""
Refresh the Today page: missed stops, market trend, candidates from a PASSED rule, paper journal.

    python scripts/today.py                  # reports missed stops, changes nothing
    python scripts/today.py --apply-missed   # also closes those paper positions
Then open http://127.0.0.1:8010/static/today/index.html
"""
import argparse
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
import yfinance as yf

from config.settings import settings
from scripts._data import daily, quiet
from src.execution.paper_broker import PaperBroker
from src.research import today as view
from src.risk.protections import entry_block

IST = ZoneInfo("Asia/Kolkata")
OUT = ROOT / "web" / "static" / "today" / "today.json"
REPORT = ROOT / "data" / "research" / "baselines.json"


def quoted_bars(symbol: str) -> pd.DataFrame:
    """Daily candles as quoted (no dividend adjustment), finished days only."""
    try:
        df = yf.Ticker(f"{symbol}.NS").history(period="6mo", interval="1d", auto_adjust=False)
    except Exception as e:
        print(f"  {symbol}: {type(e).__name__}")
        return pd.DataFrame()
    if df.empty:
        return df
    df.columns = [c.lower() for c in df.columns]
    return df[df.index.date < datetime.now(IST).date()][["open", "high", "low", "close"]].dropna()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply-missed", action="store_true")
    args = ap.parse_args()
    quiet()
    today = datetime.now(IST).date()
    capital = settings.INITIAL_CAPITAL
    notes = []

    bars = {s: quoted_bars(s) for s in PaperBroker(initial_capital=capital).portfolio.positions}
    broker = PaperBroker(initial_capital=capital)     # reload: the download is slow and the dashboard may trade
    notes += [f"No daily prices for {s}: its stop was not checked." for s, df in bars.items() if df.empty]
    missed = broker.missed_exits(bars, apply=args.apply_missed)
    for m in missed:
        price = f"at Rs {m['price']}" if m["price"] else ""
        state = "closed in the paper ledger" if args.apply_missed and m["price"] else "STILL OPEN in the ledger"
        notes.append(f"{m['symbol']}: {m['note']} on {m['date']} {price} ({state}).")

    market = daily("NIFTY50", 800)
    report = json.loads(REPORT.read_text()) if REPORT.exists() else None
    passed = [r for r in report["results"] if r["passed"]] if report and report["source"] == "nse" else []
    found, rule = [], None
    if passed:
        rule = max(passed, key=lambda r: r["default"]["cagr_pct"])["rule"]
        from src.research import data as rdata
        data = rdata.load("nse")
        data_to = data["market"].index[-1]
        if market.empty or data_to < market.index[-1]:
            notes.append(f"NSE store ends {data_to.date()}. Run win\\nse_sync.ps1; no candidates until then.")
        else:
            found = view.candidates(data, rule, broker.portfolio, capital, today,
                                    settings.MAX_RISK_PER_TRADE, settings.MAX_OPEN_POSITIONS,
                                    settings.MAX_PORTFOLIO_RISK)

    stale = market.empty or (today - market.index[-1].date()) > timedelta(days=5)
    if stale:
        notes.append("Market data is missing or more than 5 days old.")
        found = []
    p = broker.portfolio
    block = entry_block(p.closed_trades, p.initial_capital, "", today, p.dd_reviewed)
    out = {
        "made": datetime.now(IST).strftime("%d %b %Y %H:%M IST"),
        "market": None if market.empty else view.regime(market["close"]),
        "rule": rule,
        "tested": None if not report else {
            "when": report["run_at"], "source": report["source"], "data_to": report["data_to"],
            "settings_ever_tried": report["settings_ever_tried"],
            "rules": [{"rule": r["rule"], "passed": r["passed"], "reasons": r["reasons"],
                       "cagr": r["default"]["cagr_pct"], "nifty": r["default"]["nifty"]["cagr_pct"],
                       "drawdown": r["default"]["max_drawdown_pct"], "trades": r["default"]["trades"]}
                      for r in report["results"]]},
        "blocked": block,
        "candidates": found,
        "positions": [{"symbol": s, "quantity": x["quantity"], "entry": x["entry_price"],
                       "stop": x.get("stop_loss")} for s, x in p.positions.items()],
        "journal": view.journal(p, today, bool(passed)),
        "notes": notes,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2))
    print("\n".join(notes) or "No warnings.")
    print(f"Candidates: {len(found)}. Page: http://127.0.0.1:8010/static/today/index.html")


if __name__ == "__main__":
    main()
