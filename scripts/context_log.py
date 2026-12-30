"""Save the morning breadth and VIX reading, to test later whether breadth says anything about the day.

    python scripts/context_log.py            save today's reading (only 09:30 to 09:45, once a day)
    python scripts/context_log.py --check    fetch and print, save nothing
"""
from __future__ import annotations

import argparse
import csv
import sys
from datetime import datetime, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.analysis.fii_dii_tracker import IST, is_trading_day
from src.research import market_context

OUT = ROOT / "data" / "context"
HEAD = ["date", "time", "nifty", "vix", "advances_50", "declines_50", "advances_500", "declines_500"]


def run(out: Path = OUT, now: datetime | None = None, fetch=market_context.fetch) -> int:
    now = now or datetime.now(IST)
    if not (is_trading_day(now.date()) and time(9, 30) <= now.time() <= time(9, 45)):
        print("Outside 09:30-09:45 on a trading day: nothing saved.")
        return 0
    path = out / "breadth.csv"
    if path.exists() and f"\n{now.date()}," in path.read_text(encoding="utf-8"):
        print("Already saved today.")
        return 0
    out.mkdir(parents=True, exist_ok=True)
    try:
        data = fetch()
    except Exception as e:
        with (out / "failures.log").open("a", encoding="utf-8") as f:
            f.write(f"{now:%Y-%m-%d %H:%M} {type(e).__name__}: {e}\n")
        print(f"FAILED: {e}")
        return 1
    b50, b500 = data["breadth"].get("NIFTY 50", {}), data["breadth"].get("NIFTY 500", {})
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if new:
            writer.writerow(HEAD)
        writer.writerow([now.date(), f"{now:%H:%M}", data["nifty"]["last"], data["vix"]["last"],
                         b50.get("advances"), b50.get("declines"), b500.get("advances"), b500.get("declines")])
    print("Saved.")
    return 0


def check() -> int:
    try:
        d = market_context.fetch()
    except Exception as e:
        print(f"FAILED: {type(e).__name__}: {e}")
        return 1
    ok = d["vix"]["last"] is not None and d["breadth"] and d["sectors"]
    print(f"{'OK' if ok else 'INCOMPLETE'}: NIFTY {d['nifty']['last']}, VIX {d['vix']['last']}, "
          f"breadth {d['breadth']}, {len(d['sectors'])} sectors, NSE time {d['time']}")
    return 0 if ok else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    sys.exit(check() if parser.parse_args().check else run())
