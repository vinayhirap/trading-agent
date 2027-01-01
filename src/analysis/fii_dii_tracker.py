"""
FII/FPI and DII cash-market flows. Context only: nothing here predicts the market.

Source: NSE's fiidiiTradeReact, the provisional figures for NSE, BSE and MSEI combined, published in the
evening. It returns only the latest day, so history builds up from the day you start, or is imported
(scripts/fii_dii_import.py). One file, data/fii_dii/history.json, is the only record.
"""
from __future__ import annotations

import json
import math
import os
import threading
import time
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Optional
from zoneinfo import ZoneInfo

import requests
from loguru import logger

from src.utils.market_hours import NSE_HOLIDAYS

IST = ZoneInfo("Asia/Kolkata")
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "fii_dii"
OLD_HISTORY = ROOT / "data" / "cache" / "fii_dii" / "fii_dii_history.json"

# Weekend sessions held for the 2026 Budget and Muhurat trading
SPECIAL_SESSIONS = {date(2026, 2, 1), date(2026, 11, 8)}
FETCH_FROM_HOUR = 17      # start asking NSE for today's figures
EXPECTED_HOUR = 19        # after this, missing figures count as late
RETRY_SECONDS = 600
RANK = {"nse": 3, "manual": 2, "import": 1}
SOURCE_NAMES = {"nse": "NSE", "manual": "Typed by you", "import": "Imported, third party"}

URL = "https://www.nseindia.com/api/fiidiiTradeReact"
PAGE = "https://www.nseindia.com/reports/fii-dii"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/129.0 Safari/537.36",
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "Accept-Encoding": "gzip, deflate",      # not br: without the brotli package it cannot be read
    "Referer": PAGE,
}

_lock = threading.RLock()
_state = {"tried": 0.0, "error": ""}


def is_trading_day(day: date) -> bool:
    return day in SPECIAL_SESSIONS or (day.weekday() < 5 and day not in NSE_HOLIDAYS)


def previous_trading_day(day: date) -> date:
    day -= timedelta(days=1)
    while not is_trading_day(day):
        day -= timedelta(days=1)
    return day


def latest_due(now: datetime, hour: int) -> date:
    """The newest trading day whose figures should exist at `now`, if publication is at `hour`."""
    today = now.date()
    return today if is_trading_day(today) and now.hour >= hour else previous_trading_day(today)


def _number(value) -> Optional[float]:
    try:
        number = float(str(value).replace(",", "").strip())
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def parse_date(text) -> Optional[date]:
    for fmt in ("%d-%b-%Y", "%Y-%m-%d"):
        try:
            return datetime.strptime(str(text).strip(), fmt).date()
        except ValueError:
            continue
    return None


@dataclass
class FIIDIIData:
    date: str
    fii_buy_cr: Optional[float]
    fii_sell_cr: Optional[float]
    fii_net_cr: float                 # Rs crore, positive = bought more than sold
    dii_buy_cr: Optional[float]
    dii_sell_cr: Optional[float]
    dii_net_cr: float
    source: str
    fetched_at: str = ""
    extra: dict = field(default_factory=dict, compare=False)

    def to_dict(self) -> dict:
        d = asdict(self)
        d.pop("extra")
        for side in ("fii", "dii"):
            for part in ("buy", "sell", "net"):
                d[f"{side}_{part}"] = d[f"{side}_{part}_cr"]
        d["source_name"] = SOURCE_NAMES.get(self.source, self.source)
        return {**d, **self.extra}


def make_row(day, fii_buy, fii_sell, fii_net, dii_buy, dii_sell, dii_net, source,
             now: datetime | None = None) -> FIIDIIData:
    """A checked row, or ValueError saying what is wrong with it."""
    now = now or datetime.now(IST)
    parsed = day if isinstance(day, date) else parse_date(day)
    if parsed is None:
        raise ValueError(f"unreadable date: {day!r}")
    if parsed > now.date():
        raise ValueError("The date cannot be in the future.")
    if not is_trading_day(parsed):
        raise ValueError(f"{parsed} was not a trading day.")
    values = {}
    for side, buy, sell, net in (("fii", fii_buy, fii_sell, fii_net), ("dii", dii_buy, dii_sell, dii_net)):
        buy, sell, net = _number(buy), _number(sell), _number(net)
        if (buy is None) != (sell is None):
            raise ValueError(f"{side.upper()}: give both buy and sell")
        if buy is not None:
            if buy <= 0 or sell <= 0:
                raise ValueError(f"{side.upper()} buy and sell must both be above zero.")
            if net is None:
                net = round(buy - sell, 2)
            elif abs(buy - sell - net) > 1:
                raise ValueError(f"{side.upper()}: net is not buy minus sell")
        if net is None:
            raise ValueError(f"{side.upper()} figures are missing")
        values.update({f"{side}_buy_cr": buy, f"{side}_sell_cr": sell, f"{side}_net_cr": net})
    return FIIDIIData(date=str(parsed), source=source, fetched_at=now.isoformat(), **values)


def parse_nse(payload, now: datetime | None = None) -> FIIDIIData:
    """Both categories, for the same day, or nothing: half a day is never saved."""
    rows = {}
    for item in payload if isinstance(payload, list) else []:
        category = str(item.get("category", "")).upper()
        if "FII" in category or "FPI" in category:
            rows["fii"] = item
        elif "DII" in category:
            rows["dii"] = item
    if set(rows) != {"fii", "dii"}:
        raise ValueError("NSE reply lacks the FII or the DII row")
    fii, dii = rows["fii"], rows["dii"]
    if fii.get("date") != dii.get("date"):
        raise ValueError("NSE reply mixes two dates")
    amounts = [r.get(k) for r in (fii, dii) for k in ("buyValue", "sellValue", "netValue")]
    if any(_number(a) is None for a in amounts):
        raise ValueError("NSE reply has a missing amount")
    return make_row(fii.get("date"), *amounts, "nse", now)


class FIIDIITracker:

    # ── Storage ───────────────────────────────────────────────────────────────

    def _file(self) -> Path:
        return DATA_DIR / "history.json"

    def _load(self) -> dict[str, FIIDIIData]:
        path = self._file()
        source = path if path.exists() else OLD_HISTORY
        if not source.exists():
            return {}
        try:
            raw = json.loads(source.read_text(encoding="utf-8"))
            if not isinstance(raw, list):
                raise ValueError("not a list of days")
        except (OSError, ValueError) as e:
            logger.error(f"FII/DII history unreadable, set aside as .bad: {e}")
            os.replace(source, source.with_name(source.name + ".bad"))
            return {}
        rows = {}
        for d in raw:
            if not isinstance(d, dict):
                continue
            kind = {"nse_api": "nse", "cached_stale": "nse"}.get(d.get("source"), d.get("source"))
            if kind not in RANK:             # unknown origin (old fallbacks): drop
                continue
            try:
                row = make_row(d["date"], *(d.get(f"{s}_{p}_cr") for s in ("fii", "dii")
                                            for p in ("buy", "sell", "net")), kind)
            except (KeyError, ValueError):
                continue                     # e.g. a weekend date written by the old code
            row.fetched_at = d.get("fetched_at", "")
            rows[row.date] = row
        return rows

    def _write(self, rows: dict[str, FIIDIIData]) -> None:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        ignore = DATA_DIR / ".gitignore"
        if not ignore.exists():
            ignore.write_text("*\n")
        out = []
        for key in sorted(rows):
            d = asdict(rows[key])
            d.pop("extra")
            out.append(d)
        part = DATA_DIR / "history.json.part"
        part.write_text(json.dumps(out, indent=1), encoding="utf-8")
        os.replace(part, self._file())

    def save(self, new: list[FIIDIIData]) -> int:
        """Store rows. A weaker source never replaces a stronger one. Returns how many were stored."""
        with _lock:
            rows = self._load()
            stored = 0
            for row in new:
                old = rows.get(row.date)
                if old and RANK[old.source] > RANK[row.source]:
                    continue
                rows[row.date] = row
                stored += 1
            if stored:
                self._write(rows)
            return stored

    def rows(self) -> list[FIIDIIData]:
        """Newest first."""
        with _lock:
            stored = self._load()
        return [stored[k] for k in sorted(stored, reverse=True)]

    # ── Fetch ─────────────────────────────────────────────────────────────────

    def fetch(self) -> Optional[FIIDIIData]:
        try:
            session = requests.Session()
            session.headers.update(HEADERS)
            session.get(PAGE, timeout=8)                 # sets the cookies the API expects
            reply = session.get(URL, timeout=10)
            if reply.status_code != 200:
                raise ValueError(f"NSE answered {reply.status_code}")
            row = parse_nse(reply.json())
        except Exception as e:
            _state["error"] = f"{type(e).__name__}: {e}"[:160]
            logger.warning(f"FII/DII fetch failed: {_state['error']}")
            return None
        _state["error"] = ""
        self.save([row])
        logger.info(f"FII/DII {row.date}: FII {row.fii_net_cr:+,.0f} Cr, DII {row.dii_net_cr:+,.0f} Cr")
        if max(abs(row.fii_net_cr), abs(row.dii_net_cr)) > 2000:
            try:
                from src.alerts.market_alerts import send_fii_dii_extreme_alert
                send_fii_dii_extreme_alert(row.fii_net_cr, row.dii_net_cr, row.date)
            except Exception as e:
                logger.debug(f"FII extreme alert: {type(e).__name__}")
        return row

    def get_latest(self, force_refresh: bool = False, now: datetime | None = None) -> Optional[FIIDIIData]:
        """Newest stored day. Asks NSE only when a newer day should be out, at most every 10 minutes."""
        now = now or datetime.now(IST)
        with _lock:
            stored = self.rows()
            have = stored[0] if stored else None
            wanted = str(latest_due(now, FETCH_FROM_HOUR))
            missing = not have or have.date < wanted or have.source != "nse" and have.date == wanted
            due = missing and time.time() - _state["tried"] >= RETRY_SECONDS
            if force_refresh or due:
                _state["tried"] = time.time()     # claimed here, so only one caller asks
        if force_refresh or due:
            self.fetch()
            stored = self.rows()
        if not stored:
            return None
        latest = stored[0]
        expected = str(latest_due(now, EXPECTED_HOUR))
        latest.extra = {
            "expected_date": expected,
            "behind": latest.date < expected,
            "fetch_error": _state["error"],
            "stats": summarise(stored),
        }
        return latest

    def get_history(self, days: int = 30) -> list[FIIDIIData]:
        cutoff = str(datetime.now(IST).date() - timedelta(days=days))
        return [r for r in self.rows() if r.date >= cutoff]

    def delete_manual(self, day: str) -> None:
        """Only a typed day can be removed. NSE and imported figures stay."""
        with _lock:
            rows = self._load()
            if day not in rows or rows[day].source != "manual":
                raise ValueError("Only a day you typed in can be deleted.")
            del rows[day]
            self._write(rows)

    def add_manual_entry(self, fii_buy: float, fii_sell: float, dii_buy: float, dii_sell: float,
                         date_str: Optional[str] = None) -> FIIDIIData:
        day = date_str or str(latest_due(datetime.now(IST), FETCH_FROM_HOUR))
        row = make_row(day, fii_buy, fii_sell, None, dii_buy, dii_sell, None, "manual")
        if not self.save([row]):
            raise ValueError(f"NSE figures for {row.date} are already stored; they were not replaced.")
        return row


def summarise(rows: list[FIIDIIData]) -> dict:
    """
    `rows` newest first. A total is given only when no trading day is missing inside it, so a gap in the
    history can never pass for "the last 5 days".
    """
    if not rows:
        return {}
    by_day = {r.date: r for r in rows}
    run, day = [], date.fromisoformat(rows[0].date)
    while str(day) in by_day:
        run.append(by_day[str(day)])
        day = previous_trading_day(day)

    out: dict = {"unbroken_days": len(run), "windows": {}, "streak": {}}
    for n in (5, 20):
        full = len(run) >= n
        out["windows"][str(n)] = {
            side: round(sum(getattr(r, f"{side}_net_cr") for r in run[:n]), 2) if full else None
            for side in ("fii", "dii")}
    for side in ("fii", "dii"):
        buying = getattr(run[0], f"{side}_net_cr") >= 0
        count = 0
        while count < len(run) and (getattr(run[count], f"{side}_net_cr") >= 0) == buying:
            count += 1
        out["streak"][side] = {"buying": buying, "days": count,
                               "at_least": count == len(run)}     # history ends before the streak does
        out.setdefault("streak_total", {})[side] = round(sum(getattr(r, f"{side}_net_cr") for r in run[:count]), 2)

    # how unusual the newest day is: share of earlier held days with a smaller flow in either direction
    earlier = rows[1:251]
    out["rank"] = {side: None if len(earlier) < 20 else round(100 * sum(
        abs(getattr(r, f"{side}_net_cr")) < abs(getattr(rows[0], f"{side}_net_cr")) for r in earlier) / len(earlier))
        for side in ("fii", "dii")}
    out["rank_days"] = len(earlier)

    # oldest first, for the chart: [date, fii net, dii net, trading days missing just before it]
    series = []
    for i in range(min(len(rows), 750) - 1, -1, -1):
        gap, d = 0, date.fromisoformat(rows[i].date)
        if i + 1 < len(rows):
            d = previous_trading_day(d)
            while str(d) > rows[i + 1].date:
                gap, d = gap + 1, previous_trading_day(d)
        series.append([rows[i].date, rows[i].fii_net_cr, rows[i].dii_net_cr, gap])
    out["series"] = series

    months: dict[str, dict] = {}
    for r in rows:
        m = months.setdefault(r.date[:7], {"month": r.date[:7], "fii": 0.0, "dii": 0.0, "days": 0})
        m["fii"] += r.fii_net_cr
        m["dii"] += r.dii_net_cr
        m["days"] += 1
    for key, m in months.items():
        d, total = date.fromisoformat(key + "-01"), 0
        last = min(date.fromisoformat(rows[0].date), (d + timedelta(days=32)).replace(day=1) - timedelta(days=1))
        while d <= last:
            total += is_trading_day(d)
            d += timedelta(days=1)
        m.update(trading_days=total, fii=round(m["fii"], 2), dii=round(m["dii"], 2))
    out["months"] = [months[k] for k in sorted(months, reverse=True)[:12]]
    return out
