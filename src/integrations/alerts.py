"""
TradingView alert -> validated record. Also the folder where alerts are kept.
The shared secret is checked and then dropped; it is never stored or logged.
"""
import hashlib
import hmac
import json
import os
import re
import secrets
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

IST = ZoneInfo("Asia/Kolkata")
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "integrations"
MAX_AGE = timedelta(minutes=10)
NAME_RE = re.compile(r"[A-Za-z0-9 _.\-]{1,40}")
SYMBOL_RE = re.compile(r"[A-Z0-9&_\-]{1,20}")


class Rejected(ValueError):
    def __init__(self, reason: str, status: int = 400):
        super().__init__(reason)
        self.status = status


def ensure_dir(data_dir: Path = DATA_DIR) -> Path:
    data_dir.mkdir(parents=True, exist_ok=True)
    ignore = data_dir / ".gitignore"
    if not ignore.exists():
        ignore.write_text("*\n")          # trade records and the secret stay out of git
    return data_dir


def load_secret(data_dir: Path = DATA_DIR) -> str:
    path = ensure_dir(data_dir) / "secret.txt"
    if not path.exists():
        path.write_text(secrets.token_urlsafe(32))
    value = path.read_text().strip()
    if len(value) < 20:
        raise RuntimeError(f"{path} is too short. Delete it to create a new one.")
    return value


def _number(data: dict, key: str, required: bool) -> float | None:
    raw = data.get(key)
    if raw in (None, "", "null", "NaN"):
        if required:
            raise Rejected(f"'{key}' is required")
        return None
    try:
        value = float(raw)
    except (TypeError, ValueError):
        raise Rejected(f"'{key}' is not a number")
    if not 0 < value < 1e7:
        raise Rejected(f"'{key}' is out of range")
    return value


def parse(body: bytes, secret: str, now: datetime | None = None) -> dict:
    now = now or datetime.now(timezone.utc)
    try:
        data = json.loads(body.decode("utf-8"))
        assert isinstance(data, dict)
    except (UnicodeDecodeError, ValueError, AssertionError):
        raise Rejected("body must be a JSON object")
    given = str(data.get("secret", ""))
    if not hmac.compare_digest(given.encode(), secret.encode()):
        raise Rejected("wrong secret", 401)

    action = str(data.get("action", "")).strip().lower()
    action = {"buy": "buy", "long": "buy", "sell": "exit", "exit": "exit", "close": "exit"}.get(action)
    if not action:
        raise Rejected("'action' must be buy or exit (short selling is not supported)")
    symbol = str(data.get("symbol", "")).strip().upper()
    if not SYMBOL_RE.fullmatch(symbol):
        raise Rejected("bad 'symbol'")
    strategy = str(data.get("strategy", "")).strip()
    if not NAME_RE.fullmatch(strategy):
        raise Rejected("'strategy' needs 1-40 letters, digits, spaces, . _ or -")

    try:
        sent = datetime.fromisoformat(str(data.get("sent", "")).replace("Z", "+00:00"))
        assert sent.tzinfo
    except (ValueError, AssertionError):
        raise Rejected("'sent' must be a time with zone, for example {{timenow}}")
    if abs(now - sent) > MAX_AGE:
        raise Rejected("alert is stale or from the future (check the PC clock)", 409)

    product = str(data.get("product", "") or "delivery").strip().lower()
    if product not in ("delivery", "intraday"):
        raise Rejected("'product' must be delivery or intraday")
    buy = action == "buy"
    price = _number(data, "price", required=buy)
    stop = _number(data, "stop", required=False) if buy else None
    target = _number(data, "target", required=False) if buy else None
    if buy and target is not None and target <= price:
        raise Rejected("'target' must be above 'price'")

    tf = str(data.get("tf", ""))[:8]
    bar = str(data.get("bar_time", "") or sent.isoformat())[:32]
    key = "|".join((strategy, symbol, action, tf, bar, *(["intraday"] if product == "intraday" else [])))
    return {"id": hashlib.sha256(key.encode()).hexdigest()[:16],
            "strategy": strategy, "symbol": symbol,
            "exchange": str(data.get("exchange", "NSE")).upper()[:10],
            "action": action, "product": product, "price": price, "stop": stop, "target": target, "tf": tf,
            "received": now.isoformat(),
            "day": sent.astimezone(IST).date().isoformat()}


def read_alerts(data_dir: Path = DATA_DIR) -> list[dict]:
    path = data_dir / "alerts.jsonl"
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue                      # a line cut short by a crash
        if isinstance(row, dict) and NEEDED <= row.keys():
            out.append(row)
    return out


NEEDED = {"id", "strategy", "symbol", "exchange", "action", "price", "stop", "target", "received", "day"}
KEEP_REFUSED = 50


def write_atomic(path: Path, text: str) -> None:
    """Readers see the old file or the new one, never half of one."""
    temp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    temp.write_text(text, encoding="utf-8")
    os.replace(temp, path)


def read_refused(data_dir: Path = DATA_DIR) -> list[dict]:
    try:
        rows = json.loads((data_dir / "refused.json").read_text(encoding="utf-8"))
        return [r for r in rows if isinstance(r, dict)]
    except (OSError, ValueError, TypeError):
        return []


def log_refused(reason: str, data_dir: Path = DATA_DIR, now: datetime | None = None) -> None:
    """Why an alert did not arrive. Only our own fixed wording is kept, never the request."""
    when = (now or datetime.now(IST)).isoformat(timespec="seconds")
    rows = read_refused(data_dir) + [{"when": when, "reason": reason}]
    write_atomic(ensure_dir(data_dir) / "refused.json", json.dumps(rows[-KEEP_REFUSED:]))


def save_alert(alert: dict, data_dir: Path = DATA_DIR) -> bool:
    """False if this alert was already stored."""
    if any(a["id"] == alert["id"] for a in read_alerts(data_dir)):
        return False
    path = ensure_dir(data_dir) / "alerts.jsonl"
    # start on a fresh line even if the last write was cut short
    lead = "\n" if path.exists() and path.stat().st_size and not path.read_bytes().endswith(b"\n") else ""
    with path.open("a", encoding="utf-8") as f:
        f.write(lead + json.dumps(alert) + "\n")
    return True
