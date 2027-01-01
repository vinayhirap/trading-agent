"""API for the Research page: run the research scripts and show their saved reports."""
import json
import os
import subprocess
import sys
import threading
from datetime import datetime
from pathlib import Path

from fastapi import APIRouter

from web.safety import SafeJSONResponse

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

# Fixed commands only: nothing from the browser reaches the command line.
JOBS = {
    "screener": (["scripts/screener.py"], "screener_detail.json"),
    "swing":    (["scripts/swing.py"], "swing_report.json"),
    "nsp":      (["scripts/nsp_backtest.py", "--symbol", "NIFTY50", "--days", "365",
                  "--capital", "25000", "--scale", "0.01"], "nsp_backtest.json"),
    "compare":  (["scripts/compare_data.py"], "angel/comparison.json"),
    "swing_nse": (["scripts/swing_nse.py"], "swing_nse_report.json"),
    "momentum": (["scripts/momentum_nse.py"], "momentum_nse_report.json"),
    "factors":  (["scripts/factor_rules.py"], "research/factor_rules.json"),
}
TIMEOUT = 3600          # the factor test downloads about 400 MB the first time
# Run before the NSE-store tests. A failed download is tolerated (the old store is still whole);
# a failed company list is not.
PREPARE = {name: (["scripts/nse_sync.py"], ["scripts/nse_universe.py"]) for name in ("swing_nse", "momentum")}

router = APIRouter(prefix="/api/research", default_response_class=SafeJSONResponse)
_lock = threading.Lock()
_job = {"name": None, "running": False, "ok": None, "output": "", "started": None, "finished": None}


def _remember() -> None:
    """Keep the last run across restarts. Losing it is harmless, so a write error is ignored."""
    try:
        DATA.mkdir(exist_ok=True)
        (DATA / "research_job.json").write_text(json.dumps(_job), encoding="utf-8")
    except OSError:
        pass


def _recall() -> dict:
    try:
        saved = json.loads((DATA / "research_job.json").read_text(encoding="utf-8"))
        saved = {key: saved[key] for key in _job}
    except (OSError, ValueError, KeyError, TypeError):
        return {}
    if saved["running"]:        # the server stopped while it ran
        saved.update(running=False, ok=False, output="The server restarted before this run finished. Run it again.")
    return saved


def tries() -> dict:
    """Last run of each report: when, whether it worked, and its last lines."""
    try:
        saved = json.loads((DATA / "research_auto.json").read_text(encoding="utf-8"))
        return saved if isinstance(saved, dict) else {}
    except (OSError, ValueError):
        return {}


def _note(name: str, ok, output: str = "") -> None:
    try:
        DATA.mkdir(exist_ok=True)
        saved = {**tries(), name: {"at": datetime.now().astimezone().isoformat(timespec="seconds"),
                                   "ok": ok, "output": output}}
        (DATA / "research_auto.json").write_text(json.dumps(saved), encoding="utf-8")
    except OSError:
        pass


def state() -> dict:
    return dict(_job)


def _report(path: Path):
    """None when never run; {"error": True} when the file is there but cannot be read."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        saved = datetime.fromtimestamp(path.stat().st_mtime)
    except FileNotFoundError:
        return None
    except (OSError, ValueError):
        return {"error": True}
    return {"saved": saved.strftime("%d %b %Y %H:%M"),
            "age_days": (datetime.now() - saved).days, "data": data}


def _step(argv: list[str]) -> tuple[bool, str]:
    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONPATH": str(ROOT)}
    try:
        done = subprocess.run([sys.executable, *argv], cwd=ROOT, env=env, capture_output=True,
                              text=True, encoding="utf-8", errors="replace", timeout=TIMEOUT)
    except Exception as e:
        return False, f"Could not finish ({type(e).__name__})."
    text = done.stdout if done.returncode == 0 else done.stdout + done.stderr
    return done.returncode == 0, "\n".join(text.strip().splitlines()[-12:])


def _run(name: str) -> None:
    ok, output, warning = True, "", ""
    try:
        for argv in PREPARE.get(name, ()):
            ok, output = _step(argv)
            if not ok and argv[0].endswith("nse_sync.py"):
                warning, ok = "NSE download failed: this used the prices already stored.\n", True
            if not ok:
                break
        if ok:
            ok, output = _step(JOBS[name][0])
    finally:
        _job.update(running=False, ok=ok, output=warning + output,
                    finished=datetime.now().strftime("%H:%M:%S"))
        _note(name, ok, warning + output)
        _remember()


def start(name: str) -> str | None:
    """Start a report in the background. Returns why not, or None when it started."""
    if name not in JOBS:
        return "Unknown job"
    with _lock:
        if _job["running"]:
            return f"'{_job['name']}' is still running."
        _job.update(name=name, running=True, ok=None, output="",
                    started=datetime.now().strftime("%H:%M:%S"), finished=None)
        _remember()
        _note(name, None)
    threading.Thread(target=_run, args=(name,), daemon=True).start()
    return None


_job.update(_recall())


@router.get("")
async def reports():
    from src import research_auto           # imports this module, so not at the top
    return {"ok": True, "job": state(), "last": tries(),
            "auto": {"on": research_auto.enabled(), "every": research_auto.EVERY_DAYS},
            "reports": {name: _report(DATA / out) for name, (_, out) in JOBS.items()}}


@router.post("/run/{name}")
async def run(name: str):
    why = start(name)
    return {"ok": False, "error": why} if why else {"ok": True}
