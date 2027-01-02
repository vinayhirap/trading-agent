"""
Show or lift the drawdown lock.

    python scripts/protections.py              # show the state
    python scripts/protections.py --reviewed   # after reviewing the trades, lift the lock
"""
import argparse
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config.settings import settings
from scripts._data import quiet
from src.execution.paper_broker import PaperBroker
from src.risk.protections import entry_block, max_drawdown


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reviewed", action="store_true")
    args = ap.parse_args()
    quiet()
    broker = PaperBroker(initial_capital=settings.INITIAL_CAPITAL)
    if args.reviewed:
        broker.mark_reviewed()
    p = broker.portfolio
    worst = max_drawdown(p.closed_trades, p.initial_capital, p.dd_reviewed)
    block = entry_block(p.closed_trades, p.initial_capital, "",
                        datetime.now(ZoneInfo("Asia/Kolkata")).date(), p.dd_reviewed,
                        locked=p.dd_locked)
    print(f"Closed trades: {len(p.closed_trades)} | worst fall since last review: {worst:.1%}")
    print(block or "No portfolio-wide block on new entries.")


if __name__ == "__main__":
    main()
