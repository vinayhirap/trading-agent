"""API for the Today page: the paper ledger as it is now, and a button to rescan the market."""
import json
import subprocess
import sys
import threading
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from fastapi import APIRouter, Request
from loguru import logger

from config.settings import settings
from src.analysis.fii_dii_tracker import previous_trading_day
from src.execution.paper_broker import PaperBroker
from src.research import journal_notes, market_context
from src.research import today as view
from web.safety import SafeJSONResponse

IST = ZoneInfo("Asia/Kolkata")
ROOT = Path(__file__).resolve().parents[2]
SCAN_FILE = ROOT / "web" / "static" / "today" / "today.json"
SCAN_TIMEOUT = 900

router = APIRouter(prefix="/api/today", default_response_class=SafeJSONResponse)
_scan = {"running": False, "error": ""}
_scan_lock = threading.Lock()


def read_scan() -> dict | None:
    try:
        return json.loads(SCAN_FILE.read_text())
    except (OSError, ValueError):
        return None


def run_scan() -> None:
    """In its own process: the script downloads data and changes the logging setup."""
    try:
        done = subprocess.run([sys.executable, str(ROOT / "scripts" / "today.py")], cwd=ROOT,
                              capture_output=True, text=True, errors="replace", timeout=SCAN_TIMEOUT)
        lines = (done.stderr or done.stdout).strip().splitlines()
        _scan["error"] = "" if done.returncode == 0 else (lines[-1][:200] if lines else "Scan failed")
    except Exception as e:
        _scan["error"] = f"{type(e).__name__}: {e}"[:200]
    finally:
        _scan["running"] = False
        if _scan["error"]:
            logger.warning(f"Today scan: {_scan['error']}")


@router.post("/scan")
def scan():
    with _scan_lock:
        if not _scan["running"]:
            _scan.update(running=True, error="")
            threading.Thread(target=run_scan, daemon=True).start()
    return {"ok": True, **_scan}


@router.get("/context")
def market_today():
    return {"ok": True, "data": market_context.context()}


@router.get("/journal")
def journal_get():
    broker = PaperBroker(initial_capital=settings.INITIAL_CAPITAL)
    return {"ok": True, "data": journal_notes.view(broker.portfolio)}


@router.post("/journal")
async def journal_post(request: Request):
    try:
        journal_notes.save(await request.json())
    except (ValueError, TypeError, AttributeError) as e:
        return {"ok": False, "error": str(e)[:200]}
    return {"ok": True}


@router.get("")
def today():
    try:
        from web.main import paper_snapshot
        snapshot = paper_snapshot()
        broker = PaperBroker(initial_capital=settings.INITIAL_CAPITAL)
        held = broker.portfolio.positions
        priced = [p for p in snapshot["positions"] if p["symbol"] in held]
        now = datetime.now(IST).date()
        data = view.live(
            read_scan(), broker.portfolio, priced, now, previous_trading_day(now), broker.realized_today(),
            capital=settings.INITIAL_CAPITAL, risk_pct=settings.MAX_RISK_PER_TRADE,
            max_positions=settings.MAX_OPEN_POSITIONS, max_portfolio_risk=settings.MAX_PORTFOLIO_RISK,
            max_daily_loss_pct=settings.MAX_DAILY_LOSS_PCT)
        return {"ok": True, "data": data, "scanning": _scan["running"], "scan_error": _scan["error"]}
    except Exception as e:
        logger.error(f"Today page: {type(e).__name__}: {e}")
        return {"ok": False, "error": "The paper ledger could not be read. See the server window."}
