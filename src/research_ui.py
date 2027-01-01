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


def _run(argv: list[str]) -> None:
    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONPATH": str(ROOT)}
    try:
        done = subprocess.run([sys.executable, *argv], cwd=ROOT, env=env, capture_output=True,
                              text=True, encoding="utf-8", errors="replace", timeout=TIMEOUT)
        text = done.stdout if done.returncode == 0 else done.stdout + done.stderr
        _job.update(ok=done.returncode == 0, output="\n".join(text.strip().splitlines()[-12:]))
    except Exception as e:
        _job.update(ok=False, output=f"Could not finish ({type(e).__name__}).")
    finally:
        _job.update(running=False, finished=datetime.now().strftime("%H:%M:%S"))
        _remember()


_job.update(_recall())


@router.get("")
async def reports():
    return {"ok": True, "job": state(),
            "reports": {name: _report(DATA / out) for name, (_, out) in JOBS.items()}}


@router.post("/run/{name}")
async def run(name: str):
    if name not in JOBS:
        return {"ok": False, "error": "Unknown job"}
    with _lock:
        if _job["running"]:
            return {"ok": False, "error": f"'{_job['name']}' is still running."}
        _job.update(name=name, running=True, ok=None, output="",
                    started=datetime.now().strftime("%H:%M:%S"), finished=None)
        _remember()
    threading.Thread(target=_run, args=(JOBS[name][0],), daemon=True).start()
    return {"ok": True}
