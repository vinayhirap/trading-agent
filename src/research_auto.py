"""
Runs the Research page's reports by itself while the app is running: one at a time, only when due.
Set RESEARCH_AUTO=0 in .env to turn it off.
"""
import os
import threading
import time
from datetime import datetime, timedelta
from datetime import time as clock

from loguru import logger

from src import research_ui
from src.utils.market_hours import IST, NSE_HOLIDAYS

# days a report stays current; None = run only when there is no report (its data does not change)
EVERY_DAYS = {"compare": 7, "screener": 7, "swing_nse": 30, "momentum": 30, "swing": 30, "nsp": 30,
              "factors": None}
NEEDS_ANGEL = {"compare", "nsp"}      # a second Angel One login: kept away from market hours
RETRY = timedelta(hours=6)            # after a run that did not produce a current report
FIRST_CHECK, CHECK_EVERY = 120, 300   # seconds


def enabled() -> bool:
    return os.getenv("RESEARCH_AUTO", "1").strip() != "0"


def market_busy(now: datetime) -> bool:
    now = now.astimezone(IST)
    return (now.weekday() < 5 and now.date() not in NSE_HOLIDAYS
            and clock(8, 45) <= now.time() <= clock(16, 0))


def _stale(name: str, every: int | None, now: datetime) -> bool:
    path = research_ui.DATA / research_ui.JOBS[name][1]
    report = research_ui._report(path)
    if report is None or report.get("error"):
        return True
    if name in ("swing_nse", "momentum"):       # made without the company-list check: not valid
        first = report["data"].get("all" if name == "swing_nse" else "rules", {})
        if not first.get("universe_checked"):
            return True
    return every is not None and now.timestamp() - path.stat().st_mtime >= every * 86400


def due(now: datetime, tries: dict) -> str | None:
    """The first report that should run now, or None."""
    for name, every in EVERY_DAYS.items():
        if name in NEEDS_ANGEL and market_busy(now):
            continue
        try:
            if now - datetime.fromisoformat(tries[name]["at"]).astimezone(IST) < RETRY:
                continue
        except (KeyError, TypeError, ValueError):
            pass
        if _stale(name, every, now):
            return name
    return None


def _loop() -> None:
    time.sleep(FIRST_CHECK)
    while True:
        try:
            name = due(datetime.now(IST), research_ui.tries())
            if name and research_ui.start(name) is None:
                logger.info(f"Research: running '{name}' automatically")
        except Exception as e:                    # one bad file must not end the scheduler
            logger.warning(f"Research auto-run: {type(e).__name__}: {e}")
        time.sleep(CHECK_EVERY)


def start() -> None:
    from dotenv import load_dotenv
    load_dotenv(research_ui.ROOT / ".env")
    if enabled():
        threading.Thread(target=_loop, daemon=True, name="ResearchAuto").start()
        logger.info("Research: reports run by themselves when due (RESEARCH_AUTO=0 turns this off)")
