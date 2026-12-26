"""
One record of what has already been sent, shared by every thread and process (dashboard, NSP runner,
command line) and kept across restarts.

A key is claimed BEFORE sending, so two senders cannot both send it. It is released only when
Telegram certainly did not receive the message.
"""
import sqlite3
import time
from contextlib import closing
from pathlib import Path

from loguru import logger

DB_PATH = Path(__file__).resolve().parents[2] / "data" / "alerts" / "sent.db"
KEEP_DAYS = 45


def _connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(DB_PATH, timeout=10)
    db.execute("CREATE TABLE IF NOT EXISTS sent (key TEXT PRIMARY KEY, at REAL, expires REAL)")
    return db


def claim(key: str, ttl: float) -> bool:
    """True if nothing with this key was sent in the last `ttl` seconds."""
    now = time.time()
    try:
        with closing(_connect()) as db, db:
            db.execute("DELETE FROM sent WHERE expires <= ? OR at < ?", (now, now - KEEP_DAYS * 86400))
            return db.execute("INSERT OR IGNORE INTO sent VALUES (?, ?, ?)",
                              (key, now, now + ttl)).rowcount == 1
    except sqlite3.Error as e:
        logger.error(f"Alert history unavailable, message not sent: {e}")
        return False          # silence is safer than a message every loop


def claimed(key: str) -> bool:
    try:
        with closing(_connect()) as db:
            return db.execute("SELECT 1 FROM sent WHERE key = ? AND expires > ?",
                              (key, time.time())).fetchone() is not None
    except sqlite3.Error:
        return False


def release(key: str) -> None:
    try:
        with closing(_connect()) as db, db:
            db.execute("DELETE FROM sent WHERE key = ?", (key,))
    except sqlite3.Error as e:
        logger.warning(f"Alert history: could not release a key: {e}")
