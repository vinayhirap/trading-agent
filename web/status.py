"""System status: what this process can actually check, and what to do about each problem.

Read-only. No network calls, no imports that start services, and no key or trade detail in the reply.
"""
import json
import math
import shutil
import sqlite3
import sys
import threading
import time
from contextlib import closing
from datetime import date, datetime
from pathlib import Path

from fastapi import APIRouter

from web.safety import SafeJSONResponse

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MODELS = ROOT / "models"

MODEL_OLD_DAYS = 90        # a reminder to re-check, not a measured limit
BEAT_LATE_SECONDS = 60     # the paper exit watcher runs every 15 s
TICK_LATE_SECONDS = 120
LOW_DISK_GB = 2
STARTUP_SECONDS = 90       # background services are still starting

router = APIRouter(prefix="/api", tags=["API"], default_response_class=SafeJSONResponse)

_started = time.time()
_beats: dict[str, tuple[float, str | None]] = {}


def beat(name: str, error: str | None = None) -> None:
    """A background loop reports that it ran, with the error type if that run failed."""
    _beats[name] = (time.time(), error)


def _row(area: str, name: str, level: str, detail: str, fix: str = "") -> dict:
    """level: ok, warn (look at it), bad (do not rely on the app), off (optional or not due)."""
    return {"area": area, "name": name, "level": level, "detail": detail, "fix": fix}


def _starting() -> bool:
    return time.time() - _started < STARTUP_SECONDS


def _market() -> tuple[bool, bool]:
    from src.utils.market_hours import market_hours
    return market_hours.is_nse_tradeable(), market_hours.is_mcx_tradeable()


# ── Price feed ────────────────────────────────────────────────────────────────
ANGEL_KEYS = ("ANGEL_API_KEY", "ANGEL_CLIENT_ID", "ANGEL_PASSWORD", "ANGEL_TOTP_SECRET")


def feed_rows(settings, nse_open: bool, mcx_open: bool) -> list[dict]:
    area = "Price feed"
    rows = []
    missing = [k for k in ANGEL_KEYS if not getattr(settings, k, None)]
    module = sys.modules.get("src.streaming.angel_one_ticker")
    ticker = module.angel_one_ticker if module else None
    state = ticker.get_status() if ticker else {}
    ago = state.get("last_tick_ago")
    market_open = nse_open or mcx_open

    if missing:
        rows.append(_row(area, "Angel One feed", "bad", "Not started. Missing in .env: " + ", ".join(missing),
                         "Add them and restart. Until then prices are delayed and paper buys are refused."))
    elif not ticker or not getattr(ticker, "_running", False):
        if _starting():
            rows.append(_row(area, "Angel One feed", "off", "Still starting."))
        else:
            rows.append(_row(area, "Angel One feed", "bad", "Not running.",
                             "Restart the app. The server log has the reason."))
    elif ago is not None and ago <= TICK_LATE_SECONDS:
        rows.append(_row(area, "Angel One feed", "ok",
                         f"Last tick {round(ago)} s ago, {state.get('symbols_covered', 0)} symbols subscribed."))
    elif not market_open:
        rows.append(_row(area, "Angel One feed", "off", "No ticks expected: NSE and MCX are closed."))
    else:
        last = "no tick yet" if ago is None else f"last tick {round(ago)} s ago"
        rows.append(_row(area, "Angel One feed", "bad",
                         f"A market is open but {last}. Reconnects: {state.get('reconnect_count', 0)}.",
                         "Check the internet connection and the Angel One login, then restart."))

    rows.append(_thread_row(area, "Yahoo backup poller", "PricePoller",
                            "Restart the app."))
    rows.append(contract_row())
    return rows


def _thread_row(area: str, label: str, thread_name: str, fix: str) -> dict:
    if any(t.name == thread_name and t.is_alive() for t in threading.enumerate()):
        return _row(area, label, "ok", "Running.")
    if _starting():
        return _row(area, label, "off", "Still starting.")
    return _row(area, label, "bad", "Not running.", fix)


def contract_row() -> dict:
    area, name = "Price feed", "MCX and currency contracts"
    module = sys.modules.get("src.streaming.mcx_token_manager")
    tokens = module.mcx_token_manager.get_status()["tokens"] if module else {}
    if not tokens:
        return _row(area, name, "off" if _starting() else "warn", "No contracts loaded yet.",
                    "" if _starting() else "Restart with an internet connection.")
    guessed = sorted(s for s, t in tokens.items() if str(t["symbol"]).endswith("_FALLBACK"))
    if guessed:
        return _row(area, name, "bad",
                    "Built-in old contract numbers in use for " + ", ".join(guessed) + ".",
                    "Their prices may be for expired contracts. Restart once the download works.")
    near = sorted(f"{s} ({t['days_left']} d)" for s, t in tokens.items() if t["days_left"] <= 2)
    if near:
        return _row(area, name, "warn", "Close to expiry: " + ", ".join(near) + ".",
                    "Rollover is automatic. Check the price moves to the next contract.")
    return _row(area, name, "ok", f"{len(tokens)} current contracts.")


# ── Background jobs ───────────────────────────────────────────────────────────
SERVICES = (
    ("Signal advisor", "src.analysis.realtime_advisor", "realtime_advisor"),
    ("Price alerts", "src.alerts.price_alert_manager", "alert_manager"),
    ("Daily summary", "src.alerts.daily_summary", "summary_scheduler"),
)


def paper_exit_row(nse_open: bool) -> dict:
    area, name = "Background jobs", "Paper stop-loss and target watcher"
    last = _beats.get("paper_exits")
    if not last:
        if _starting():
            return _row(area, name, "off", "Still starting.")
        return _row(area, name, "bad", "Has not run since the app started.",
                    "Stops are not being checked. Restart the app.")
    at, error = last
    age = time.time() - at
    if error:
        return _row(area, name, "bad", f"Last run failed ({error}).",
                    "Stops are not being checked. The server log has the reason.")
    if age > BEAT_LATE_SECONDS:
        return _row(area, name, "bad", f"Last ran {round(age)} s ago.",
                    "Stops are not being checked. Restart the app.")
    return _row(area, name, "ok", f"Ran {round(age)} s ago." + ("" if nse_open else " NSE is closed."))


def job_rows(nse_open: bool) -> list[dict]:
    area = "Background jobs"
    rows = [paper_exit_row(nse_open)]
    for label, module_name, attr in SERVICES:
        service = getattr(sys.modules.get(module_name), attr, None)
        thread = getattr(service, "_thread", None)
        if thread is not None and thread.is_alive():
            rows.append(_row(area, label, "ok", "Running."))
        elif _starting():
            rows.append(_row(area, label, "off", "Still starting."))
        else:
            rows.append(_row(area, label, "bad", "Not running.", "Restart the app. The server log has the reason."))

    from src.nsp import nsp_status
    from src.nsp.nsp_manager import nsp_manager
    if not nsp_manager.global_enabled:
        rows.append(_row(area, "NSP engine", "off", "Switched off."))
    elif nsp_status.read()["running"]:
        rows.append(_row(area, "NSP engine", "ok", "Running (paper only, failed its backtest)."))
    else:
        rows.append(_row(area, "NSP engine", "off" if _starting() else "warn", "No recent heartbeat.",
                         "" if _starting() else "Restart the app if you want NSP alerts."))
    return rows


# ── Records and safety ────────────────────────────────────────────────────────
def ledger_row(path: Path) -> dict:
    area, name = "Records and safety", "Paper ledger"
    if not path.exists():
        return _row(area, name, "off", "No paper trades yet.")
    try:
        data = json.loads(path.read_bytes())
        cash, positions = float(data["cash"]), data.get("positions", {})
        if not math.isfinite(cash) or cash < 0:
            return _row(area, name, "bad", "Cash is negative or not a number.",
                        "Stop paper trading and restore a backup from the data folder.")
        unprotected = sum(1 for p in positions.values() if not (p.get("stop_loss") or 0) > 0)
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return _row(area, name, "bad", "The file cannot be read.",
                    "Restore the latest paper_trades backup from the data folder.")
    if unprotected:
        return _row(area, name, "bad", f"{unprotected} open position(s) without a stop-loss.",
                    "Set a stop on the Paper portfolio page.")
    backups = sorted(path.parent.glob(f"{path.stem}.backup-*.json"))
    copy = f" Latest backup {backups[-1].stem.split('backup-')[1]}." if backups else " No backup yet."
    return _row(area, name, "ok", f"Readable, {len(positions)} open.{copy}")


def database_row(path: Path) -> dict:
    area, name = "Records and safety", "Alert database"
    if not path.exists():
        return _row(area, name, "off", "Created when the first alert is sent.")
    try:
        with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True, timeout=2)) as db:
            healthy = db.execute("PRAGMA quick_check").fetchone()[0] == "ok"
            count = db.execute("SELECT COUNT(*) FROM sent").fetchone()[0]
    except sqlite3.Error:
        healthy, count = False, 0
    if not healthy:
        return _row(area, name, "bad", "Damaged or locked.",
                    "Close the app and delete data/alerts/sent.db. It is rebuilt; some alerts may repeat.")
    return _row(area, name, "ok", f"Passed SQLite quick check, {count} recent sends.")


SAVED_FILES = ("price_alerts.json", "alert_history.json", "notification_prefs.json",
               "nsp_watchlist.json", "learning_v2.json", "journal_notes.json")


def saved_files_row(folder: Path) -> dict:
    area, name = "Records and safety", "Saved settings and history"
    broken, found = [], 0
    for file in SAVED_FILES:
        path = folder / file
        if not path.exists():
            continue
        found += 1
        try:
            json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            broken.append(file)
    if broken:
        return _row(area, name, "bad", "Unreadable: " + ", ".join(broken), "Fix or restore before using them.")
    return _row(area, name, "ok" if found else "off", f"{found} files readable." if found else "Nothing saved yet.")


def risk_row(settings) -> dict:
    area, name = "Records and safety", "Risk limits"
    text = (f"{settings.MAX_RISK_PER_TRADE:.0%} a trade, {settings.MAX_DAILY_LOSS_PCT:.0%} a day, "
            f"{settings.MAX_OPEN_POSITIONS} positions.")
    if settings.ENV == "live":
        return _row(area, name, "bad", "ENV is set to live. " + text, "Set ENV=paper in .env.")
    if settings.MAX_RISK_PER_TRADE > 0.02 or settings.MAX_DAILY_LOSS_PCT > 0.02 or settings.MAX_OPEN_POSITIONS > 3:
        return _row(area, name, "bad", "Looser than your rules: " + text, "Check the values in .env.")
    return _row(area, name, "ok", text)


def disk_row(folder: Path) -> dict:
    area, name = "Records and safety", "Disk space"
    free = shutil.disk_usage(folder).free / 1e9
    if free < LOW_DISK_GB:
        return _row(area, name, "warn", f"{free:.1f} GB free.", "Free some space: a full disk can lose records.")
    return _row(area, name, "ok", f"{free:.0f} GB free.")


# ── Keys and models ───────────────────────────────────────────────────────────
OPTIONAL_KEYS = (
    ("Telegram", ("TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID")),
    ("NewsAPI", ("NEWS_API_KEY",)),
    ("GNews", ("GNEWS_API_KEY",)),
    ("CoinSwitch", ("COINSWITCH_API_KEY", "COINSWITCH_API_SECRET")),
)


def key_rows(settings) -> list[dict]:
    rows = []
    for label, names in (("Angel One", ANGEL_KEYS), *OPTIONAL_KEYS):
        missing = [n for n in names if not getattr(settings, n, None)]
        if not missing:
            rows.append(_row("Keys in .env", label, "ok", "Saved."))
        elif len(missing) < len(names):
            rows.append(_row("Keys in .env", label, "warn", "Incomplete. Missing " + ", ".join(missing),
                             "Add the missing value and restart."))
        else:
            rows.append(_row("Keys in .env", label, "off", "Not set."))
    return rows


def model_rows(folder: Path, today: date | None = None) -> list[dict]:
    today = today or date.today()
    rows, old = [], []
    for label, file in (("Index", "ensemble_index.pkl"), ("Equity", "ensemble_equity.pkl"),
                        ("Futures", "ensemble_futures.pkl"), ("Crypto", "ensemble_crypto.pkl"),
                        ("Market regime", "regime_hmm.pkl")):
        path = folder / file
        if not path.exists():
            rows.append(_row("Model files", label, "warn", "No file.", "Train it before using its signals."))
            continue
        saved = date.fromtimestamp(path.stat().st_mtime)
        age = (today - saved).days
        if age > MODEL_OLD_DAYS:
            old.append((label, age))
        else:
            rows.append(_row("Model files", label, "ok", f"File date {saved.isoformat()}, {age} days old."))
    if old:      # one row, not one per model: the action is the same
        listed = ", ".join(f"{label} ({age} d)" for label, age in old)
        rows.append(_row("Model files", "Old model files", "warn", f"Over {MODEL_OLD_DAYS} days old: {listed}.",
                         "Retrain and compare before trusting their signals."))
    return rows


# ── Report ────────────────────────────────────────────────────────────────────
def _safely(area: str, build) -> list[dict]:
    """One broken check must not blank the page."""
    try:
        result = build()
        return result if isinstance(result, list) else [result]
    except Exception as e:
        return [_row(area, area, "warn", f"This check failed ({type(e).__name__}).", "See the server log.")]


def report() -> dict:
    from config.settings import settings
    nse_open, mcx_open = _market()
    checks = [
        *_safely("Price feed", lambda: feed_rows(settings, nse_open, mcx_open)),
        *_safely("Background jobs", lambda: job_rows(nse_open)),
        *_safely("Records and safety", lambda: ledger_row(DATA / "paper_trades.json")),
        *_safely("Records and safety", lambda: database_row(DATA / "alerts" / "sent.db")),
        *_safely("Records and safety", lambda: saved_files_row(DATA)),
        *_safely("Records and safety", lambda: risk_row(settings)),
        *_safely("Records and safety", lambda: disk_row(ROOT)),
        *_safely("Keys in .env", lambda: key_rows(settings)),
        *_safely("Model files", lambda: model_rows(MODELS)),
    ]
    module = sys.modules.get("src.streaming.angel_one_ticker")
    expected = sorted(module.NSE_TOKENS) if module else []
    telegram = bool(settings.TELEGRAM_BOT_TOKEN and settings.TELEGRAM_CHAT_ID)
    return {"ok": True, "checked_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "uptime_seconds": int(time.time() - _started), "checks": checks,
            "expected_symbols": expected, "telegram_ready": telegram}


@router.get("/status-report")
def api_status_report():      # not async: file reads run off the event loop, so prices keep moving
    return report()
