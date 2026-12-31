"""What the NSP engine last did, shared with the dashboard through data/nsp_status.json."""
import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path

from loguru import logger

STATUS_PATH = Path(__file__).resolve().parents[2] / "data" / "nsp_status.json"
ALIVE_SECONDS = 180      # the engine beats every minute


_lock = threading.Lock()   # the heartbeat and the tick run in different threads


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _load() -> dict:
    try:
        return json.loads(STATUS_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _save(data: dict) -> None:
    try:
        STATUS_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp = STATUS_PATH.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(data), encoding="utf-8")
        tmp.replace(STATUS_PATH)
    except OSError as ex:
        logger.warning(f"NSP status not saved: {type(ex).__name__}")


def beat() -> None:
    with _lock:
        _save({**_load(), "heartbeat": _now()})


def note(symbol: str, text: str, **extra) -> None:
    with _lock:
        data = _load()
        data.setdefault("symbols", {})[symbol] = {"checked": _now(), "text": text, **extra}
        _save(data)


def read() -> dict:
    data = _load()
    try:
        age = (datetime.now(timezone.utc) - datetime.fromisoformat(data["heartbeat"])).total_seconds()
    except (KeyError, ValueError, TypeError):
        age = None
    return {"running": age is not None and age < ALIVE_SECONDS, "symbols": data.get("symbols", {})}
