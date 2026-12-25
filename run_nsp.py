#!/usr/bin/env python3
"""
run_nsp.py — NSP v40 Nifty Signal Pro · standalone runner
==========================================================
Usage:
    python run_nsp.py           # continuous scheduler (Mon-Fri 09:15-15:00 IST)
    python run_nsp.py --once    # single tick right now (testing)

Environment variables required in .env:
    TELEGRAM_BOT_TOKEN=...
    TELEGRAM_CHAT_ID=...

Optional (Angel One live data — falls back to yfinance if absent):
    ANGEL_API_KEY=...
    ANGEL_CLIENT_ID=...
    ANGEL_PASSWORD=...
    ANGEL_TOTP_SECRET=...
"""
import sys
import os
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

from loguru import logger
from src.nsp.nsp_signal_engine import NSPSignalEngine, _run_scheduler

# ── Logging ──────────────────────────────────────────────────────────────
_test_mode = "--once" in sys.argv
logger.remove()
logger.add(sys.stderr, level="DEBUG" if _test_mode else "INFO", colorize=True,
           format="<green>{time:HH:mm:ss}</green> | <level>{level: <5}</level> | {message}")
logger.add(ROOT / "logs" / "nsp_engine.log",
           rotation="10 MB", retention="14 days", level="DEBUG")


def main():
    if "--once" in sys.argv:
        # Single tick for testing — bypasses the session-hours gate
        from src.nsp import nsp_signal_engine as _eng_mod
        _eng_mod._is_session_active = lambda: True   # force-open session
        engine = NSPSignalEngine()
        engine.allow_stale = True
        logger.info("NSP v40 · single tick mode (session gate bypassed)")
        engine.tick()
        logger.info("Done.")
    else:
        _run_scheduler()


if __name__ == "__main__":
    main()