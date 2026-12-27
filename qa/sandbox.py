"""A throwaway copy of the project, so tests can click Buy, Delete and Tune without touching yours."""
import json
import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx

PROJECT = Path(__file__).resolve().parents[1]
PASSWORD = "qa-sandbox-password"
SKIP = shutil.ignore_patterns("__pycache__", "*.pyc", ".env*", "predictions.json", "status.json", "today.json")
HOLDINGS = [{"symbol": "SBIN", "name": "State Bank", "quantity": 5, "avg_buy_price": 700.0},
            {"symbol": "ITC", "name": "ITC", "quantity": 10, "avg_buy_price": 450.0}]


def build(target: Path, offline: bool) -> Path:
    for name in ("src", "web", "config", "scripts", "models"):
        if (PROJECT / name).exists():
            shutil.copytree(PROJECT / name, target / name, ignore=SKIP)
    for script in PROJECT.glob("*.py"):
        shutil.copy(script, target / script.name)
    (target / "data").mkdir(exist_ok=True)
    (target / "data" / "groww_portfolio.json").write_text(
        json.dumps({"holdings": HOLDINGS, "source": "qa"}), encoding="utf-8")
    if offline:
        shutil.copy(PROJECT / "qa" / "fakes" / "yfinance.py", target / "yfinance.py")
    return target


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Server:
    def __init__(self, folder: Path, mode: str):
        self.folder, self.mode, self.port = folder, mode, free_port()
        self.url = f"http://127.0.0.1:{self.port}"
        self.log_path = folder / "server.log"

    def start(self) -> None:
        env = {**os.environ, "PYTHONUTF8": "1", "PYTHONPATH": str(self.folder)}
        env_file = PROJECT / ".env"
        if self.mode == "live" and env_file.exists():
            env["QA_ENV_FILE"] = str(env_file)
        self.log = open(self.log_path, "w", encoding="utf-8")
        self.proc = subprocess.Popen(
            [sys.executable, str(PROJECT / "qa" / "server.py"), str(self.port), self.mode],
            cwd=self.folder, env=env, stdout=self.log, stderr=subprocess.STDOUT)
        deadline = time.time() + 180
        while time.time() < deadline:
            if self.proc.poll() is not None:
                break
            try:
                httpx.get(self.url + "/login", timeout=2)
                return
            except httpx.HTTPError:
                time.sleep(0.5)
        self.stop()
        raise RuntimeError("Server did not start:\n" + self.log_text()[-3000:])

    def stop(self) -> None:
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.log.close()

    def log_text(self) -> str:
        return self.log_path.read_text(encoding="utf-8", errors="replace")

    def client(self) -> httpx.Client:
        """A logged-in client."""
        client = httpx.Client(base_url=self.url, timeout=120)
        client.post("/login", data={"password": PASSWORD, "confirm": PASSWORD})
        return client
