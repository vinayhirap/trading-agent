"""
Unattended daily update: newest NSE files, then the models. Started by Windows Task Scheduler.
The result goes to web/static/ml/status.json, so a failure shows on the dashboard.
"""
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATUS = ROOT / "web" / "static" / "ml" / "status.json"
LOG = ROOT / "data" / "ml" / "auto.log"
STEPS = (("NSE download", ["scripts/nse_sync.py"], 3600),
         ("ML models", ["scripts/ml.py"], 7200))


def run(steps=STEPS, status: Path = STATUS, log: Path = LOG) -> dict:
    log.parent.mkdir(parents=True, exist_ok=True)
    status.parent.mkdir(parents=True, exist_ok=True)
    failed = []
    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONPATH": str(ROOT)}
    with open(log, "w", encoding="utf-8") as out:          # one run per log, so it cannot grow forever
        for name, args, limit in steps:
            out.write(f"\n== {name} {datetime.now():%Y-%m-%d %H:%M}\n")
            out.flush()
            try:
                code = subprocess.run([sys.executable, *args], cwd=ROOT, env=env, stdout=out,
                                      stderr=subprocess.STDOUT, timeout=limit).returncode
            except subprocess.TimeoutExpired:
                code = -1
            if code != 0:
                failed.append(name)                        # carry on: models can still use older files
    result = {"ran_at": datetime.now().isoformat(timespec="seconds"), "failed": failed}
    status.write_text(json.dumps(result), encoding="utf-8")
    return result


if __name__ == "__main__":
    sys.exit(1 if run()["failed"] else 0)
