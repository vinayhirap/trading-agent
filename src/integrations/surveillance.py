"""
NSE surveillance lists (ASM, GSM) and upcoming results dates, as warnings on an alert.

The addresses are the JSON feeds behind NSE's own web pages, not a published API, so they can
change or refuse. Anything not loaded or out of date is reported as NOT CHECKED, never as clean.
Manual CSVs in data/integrations/nse_manual/ (asm*.csv, gsm*.csv, events*.csv) also work.
"""
import json
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd
import requests
from loguru import logger

from src.integrations.alerts import DATA_DIR, IST, ensure_dir
from src.integrations.forward import candidates

BASE = "https://www.nseindia.com"
FEEDS = {"asm": "/api/reportASM?index=equities", "gsm": "/api/reportGSM?index=equities",
         "events": "/api/event-calendar?index=equities"}
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                         "(KHTML, like Gecko) Chrome/130.0 Safari/537.36",
           "Accept": "application/json, text/plain, */*", "Referer": BASE + "/"}
MAX_AGE_DAYS = 3
RESULTS_WINDOW = 10          # days; a swing trade is usually still open across this
LABELS = {"asm": "ASM list", "gsm": "GSM list", "events": "results dates"}


def _rows(payload) -> list[dict]:
    """Every record with a symbol, however the feed nests them."""
    if isinstance(payload, list):
        return [r for item in payload for r in _rows(item)]
    if isinstance(payload, dict):
        if payload.get("symbol"):
            return [payload]
        return [r for item in payload.values() for r in _rows(item)]
    return []


def _day(text) -> str | None:
    for pattern in ("%d-%b-%Y", "%Y-%m-%d", "%d-%m-%Y", "%d %b %Y"):
        try:
            return datetime.strptime(str(text).strip(), pattern).date().isoformat()
        except ValueError:
            continue
    return None


def reduce_rows(name: str, rows: list[dict]):
    rows = [{str(k).strip().lower(): v for k, v in r.items()} for r in rows]
    if name != "events":
        return sorted({str(r["symbol"]).strip().upper() for r in rows if r.get("symbol")})
    out = []
    for r in rows:
        day = _day(r.get("date") or r.get("eventdate") or r.get("event date"))
        purpose = f"{r.get('purpose', '')} {r.get('bm_desc', '')}".lower()
        if r.get("symbol") and day and "result" in purpose:
            out.append([str(r["symbol"]).strip().upper(), day])
    return out


def _readable(row: dict) -> bool:
    r = {str(k).strip().lower(): v for k, v in row.items()}
    return bool(_day(r.get("date") or r.get("eventdate") or r.get("event date")) and (r.get("purpose") or r.get("bm_desc")))


def load(data_dir: Path = DATA_DIR) -> dict:
    try:
        saved = json.loads((data_dir / "surveillance.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        saved = {}
    # a newer hand-downloaded file wins
    for name in FEEDS:
        for path in sorted((data_dir / "nse_manual").glob(f"{name}*.csv"), key=lambda p: p.stat().st_mtime):
            day = datetime.fromtimestamp(path.stat().st_mtime, IST).date().isoformat()
            if day < saved.get(name, {}).get("day", ""):
                continue
            try:
                df = pd.read_csv(path, dtype=str, encoding="utf-8-sig")
                df.columns = [c.strip().lower() for c in df.columns]
                items = reduce_rows(name, df.to_dict("records"))
            except Exception as e:
                logger.warning(f"{path.name} not read ({type(e).__name__})")
                continue
            if items:
                saved[name] = {"day": day, "items": items}
    return saved


def refresh(data_dir: Path = DATA_DIR, session=None, today: date | None = None) -> dict:
    """{feed: "ok" or why not}. A failed feed keeps its older copy."""
    today = today or datetime.now(IST).date()
    session = session or requests.Session()
    session.headers.update(HEADERS)
    try:
        session.get(BASE, timeout=20)                 # sets the cookies the feeds expect
    except requests.RequestException:
        pass
    path = ensure_dir(data_dir) / "surveillance.json"
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        saved = {}
    status = {}
    for name, url in FEEDS.items():
        try:
            r = session.get(BASE + url, timeout=30)
            if r.status_code != 200:
                raise ValueError(f"HTTP {r.status_code}")
            rows = _rows(r.json())
            if not rows:                              # these lists are never empty in practice
                raise ValueError("no records in the reply")
            if name == "events" and not any(_readable(r) for r in rows):
                raise ValueError("fields not recognised, results dates were not read")
            saved[name] = {"day": today.isoformat(), "items": reduce_rows(name, rows)}
            status[name] = "ok"
        except Exception as e:
            status[name] = str(e) if isinstance(e, ValueError) else type(e).__name__
    path.write_text(json.dumps(saved), encoding="utf-8")
    return status


def check(symbol: str, day: str, data_dir: Path = DATA_DIR) -> dict:
    """{"reject": [...], "warn": [...]} as known on `day` (ISO date)."""
    saved, today = load(data_dir), date.fromisoformat(day)
    names = set(candidates(symbol))
    reject, warn, missing = [], [], []
    for name, label in LABELS.items():
        feed = saved.get(name)
        if not feed or (today - date.fromisoformat(feed["day"])).days > MAX_AGE_DAYS:
            missing.append(label)
            continue
        if name == "events":
            soon = sorted(d for s, d in feed["items"]
                          if s in names and today <= date.fromisoformat(d) <= today + timedelta(RESULTS_WINDOW))
            if soon:
                warn.append(f"Results due {date.fromisoformat(soon[0]):%d %b}: the price can gap past the stop.")
        elif names & set(feed["items"]):
            reject.append(f"On NSE's {name.upper()} surveillance list.")
    if missing:
        warn.append("NOT CHECKED: " + ", ".join(missing) + ".")
    return {"reject": reject, "warn": warn}
