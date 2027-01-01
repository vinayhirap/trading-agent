"""
Telegram alerts from the owner's Pine script. Alerts only: nothing here places or records an order.

On when data/pine holds a .pine file. A thread inside the web app (started by the first chart request,
so it uses the app's Angel One login) runs the script after each candle closes and reports BUY, SELL,
stop and target events. Between closes it watches the live price against the open trade's stop and targets.

    python -m web.pine_watch      check the setup and send a test message
"""
import html
import json
import re
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from loguru import logger

IST = ZoneInfo("Asia/Kolkata")
ROOT = Path(__file__).resolve().parent.parent
FOLDER = ROOT / "data" / "pine"
LIBRARY = FOLDER / "node_modules" / "pinets" / "dist" / "pinets.min.cjs"
RUNNER = ROOT / "web" / "static" / "js" / "pine-node.js"
MINUTES = {"1m": 1, "5m": 5, "15m": 15}
ENTRIES = {"BUY", "SELL"}
STOPS = {"SL", "BE", "TSL"}
SETTLE = 3          # seconds after a close before asking for the finished candle
TRIES = 4           # the broker's history can be a few seconds late
ATTEMPTS = 4        # times one candle is asked for again after a failure
RETRY_AFTER = 35    # seconds between those attempts
CATCH_UP = 3        # missed candles whose signals are still reported

_thread = None
_guard = threading.Lock()


def config() -> dict | None:
    """What to watch, or None when the feature is off."""
    scripts = sorted(FOLDER.glob("*.pine"), key=lambda p: p.stat().st_mtime)
    if not scripts:
        return None
    chosen = {"symbols": ["NIFTY50"], "timeframe": "5m", "cost": 15}
    try:
        chosen.update(json.loads((FOLDER / "watch.json").read_text(encoding="utf-8-sig")))
    except FileNotFoundError:
        pass
    except (OSError, ValueError) as e:
        logger.warning(f"pine alerts: watch.json not read ({type(e).__name__}); using NIFTY50 5m")
    if chosen["timeframe"] not in MINUTES:
        logger.warning("pine alerts: timeframe must be 1m, 5m or 15m; using 5m")
        chosen["timeframe"] = "5m"
    return {**chosen, "script": scripts[-1]}


def session(symbol: str) -> tuple[int, int]:
    """Trading hours as minutes after midnight IST."""
    from web.candles import CRYPTO, CURRENCY, MCX

    if symbol in CRYPTO:
        return 0, 0
    if symbol in MCX:
        return 9 * 60, 23 * 60 + 30
    return (9 * 60, 17 * 60) if symbol in CURRENCY else (9 * 60 + 15, 15 * 60 + 30)


def closed_candle(symbol: str, minutes: int, now: datetime) -> int | None:
    """Start time, as the chart writes it, of the candle that has just closed; None outside the session."""
    opens, closes = session(symbol)
    day = now.hour * 60 + now.minute
    if now.weekday() > 4 or day < opens + minutes or day > closes + minutes:
        return None
    end = min(opens + (day - opens) // minutes * minutes, closes)
    midnight = int(now.replace(hour=0, minute=0, second=0, microsecond=0).timestamp()) + 19800
    return midnight + (end - minutes) * 60


def run_script(source: str, symbol: str, frame: str, rows: list, cost: float) -> dict:
    from web.candles import MCX

    job = {"source": source, "symbol": symbol, "tf": frame, "rows": rows, "minuteRows": rows, "commodity": symbol in MCX,
           "inputs": {"Stats: assumed cost per trade in index points (brokerage + slippage)": cost}}
    try:
        done = subprocess.run([shutil.which("node") or "node", str(RUNNER), str(LIBRARY)], input=json.dumps(job),
                              capture_output=True, text=True, encoding="utf-8", timeout=50)
        return json.loads(done.stdout.strip().splitlines()[-1])
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": "the script took more than 50 seconds"}
    except (OSError, ValueError, IndexError) as e:
        return {"ok": False, "error": f"Node.js gave no answer ({type(e).__name__})"}


def kinds(text: str) -> list[str]:
    """One name per event: the script writes several targets hit together as "TP1+2"."""
    if text.startswith("TP"):
        return [f"TP{n}" for n in re.findall(r"\d", text)]
    return ["STOP"] if text in STOPS else [text]


def message(symbol: str, frame: str, what: str, price: float | None, levels: dict, when: str) -> str:
    icon = {"BUY": "🟢", "SELL": "🔴", "SL": "🛑", "BE": "⚪", "TSL": "🟡"}.get(what, "🎯" if what.startswith("TP") else "🔔")
    head = f"{icon} <b>{html.escape(what)}</b> {html.escape(symbol)} {frame}"
    lines = [head + (f" @ {price:,.2f}" if price else ""), when]
    if what in ENTRIES and levels:
        lines.append(" | ".join(f"{k} {levels[k]:,.2f}" for k in ("SL", "TP1", "TP2", "TP3") if k in levels))
    lines.append("Unproven script signal. Paper only.")
    return "\n".join(lines)


class Watch:
    """State for one symbol: the open trade's levels and what has been reported for it."""

    def __init__(self, symbol: str, frame: str, send):
        self.symbol, self.frame, self.send = symbol, frame, send
        self.levels: dict = {}
        self.done: set = set()

    def _key(self, candle: int, kind: str) -> str:
        return f"pine:{self.symbol}:{self.frame}:{candle}:{kind}"

    def closed(self, out: dict, candle: int, close: float, since: int | None = None, closes: dict | None = None) -> None:
        """Report the candle that just closed, and any missed after `since`; keep the levels for live watching."""
        self.levels = dict(out.get("levels") or [])
        marks = out.get("marks") or []
        entry = max((i for i, m in enumerate(marks) if m["text"] in ENTRIES), default=None)
        self.done = {k for m in marks[entry + 1:] for k in kinds(m["text"])} if entry is not None else set()
        step = MINUTES[self.frame] * 60
        first = candle if since is None else max(since + 1, candle - (CATCH_UP - 1) * step)
        for mark in marks:
            at = mark["time"]
            if not first <= at <= candle:
                continue
            text = mark["text"]
            when = f"candle {datetime.fromtimestamp(at, timezone.utc):%d %b %H:%M} IST, closed"
            if at < candle:
                when += " (late: data was not available in time)"
            if text in ENTRIES or text.startswith("EXIT"):
                price = (closes or {}).get(at, close if at == candle else None)
            else:
                price = self.levels.get("SL" if text in STOPS else text) if at == candle else None
            for kind in kinds(text):
                shown = kind if text.startswith("TP") else text
                self.send(self._key(at, kind), message(self.symbol, self.frame, shown, price, self.levels, when))

    def touched(self, price: float, candle: int, now: datetime) -> None:
        """The live price reached the stop or a target of the open trade."""
        entry, stop, first = (self.levels.get(k) for k in ("Entry", "SL", "TP1"))
        if not (entry and stop and first):
            return
        way = 1 if first > entry else -1
        if "STOP" in self.done:                       # the trade is over
            return
        for name in ("SL", "TP1", "TP2", "TP3"):
            level, kind = self.levels.get(name), "STOP" if name == "SL" else name
            if level is None or kind in self.done:
                continue
            if (price - level) * way * (-1 if name == "SL" else 1) < 0:
                continue
            self.done.add(kind)
            what = name if name != "SL" or (stop - entry) * way < 0 else "BE" if abs(stop - entry) < abs(first - entry) * 0.2 else "TSL"
            self.send(self._key(candle, kind), message(self.symbol, self.frame, what, level, self.levels,
                                                       f"live price reached it at {now:%H:%M:%S} IST"))


def _sender():
    from config.settings import settings
    from src.alerts.telegram_sender import make_telegram_sender_from_settings

    return make_telegram_sender_from_settings(settings)


def _send(key: str, text: str) -> None:
    from src.alerts.daily_summary import NotificationPrefs

    if NotificationPrefs.load().is_enabled("signal_alert"):
        _sender().send_once(key, 86400, text)


def _candles(symbol: str, frame: str, candle: int) -> list | None:
    """Finished Angel One candles up to `candle`. Never alerts from delayed or old data."""
    from web import candles

    for attempt in range(TRIES):
        out = candles.load(symbol, frame, fresh=attempt > 0)   # share the page's request when it has the candle
        if out.get("ok") and out["source"] == "Angel One" and not out["stale"]:
            rows = [r for r in out["candles"] if r["time"] <= candle]
            if rows and rows[-1]["time"] == candle:
                return rows
        time.sleep(SETTLE)
    return None


def _loop() -> None:
    from src.streaming.price_store import price_store

    watches: dict = {}
    seen: dict = {}        # last candle checked successfully
    tried: dict = {}       # (candle, attempts, earliest next attempt)
    while True:
        time.sleep(1)
        try:
            chosen = config()
            if not chosen:
                continue
            now = datetime.now(IST)
            minutes = MINUTES[chosen["timeframe"]]
            for symbol in chosen["symbols"]:
                key = (symbol, chosen["timeframe"])
                watch = watches.setdefault(key, Watch(symbol, chosen["timeframe"], _send))
                candle = closed_candle(symbol, minutes, now)
                if candle is None:
                    continue
                if seen.get(key) and seen[key] // 86400 != candle // 86400:
                    watch.levels = {}                       # yesterday's trade is not today's
                asked, count, after = tried.get(key, (None, 0, 0.0))
                if asked != candle:
                    count, after = 0, 0.0
                closed_for = int(now.timestamp()) + 19800 - candle - minutes * 60
                if seen.get(key) != candle and closed_for >= SETTLE and count < ATTEMPTS and time.monotonic() >= after:
                    tried[key] = (candle, count + 1, time.monotonic() + RETRY_AFTER)
                    rows = _candles(symbol, chosen["timeframe"], candle)
                    if rows is None:
                        logger.warning(f"pine alerts {symbol}: no fresh Angel One candle (attempt {count + 1} of {ATTEMPTS})")
                        # the levels stay: the live price comes by another route and is still watched
                        continue
                    started = time.monotonic()
                    out = run_script(chosen["script"].read_text(encoding="utf-8-sig"), symbol, chosen["timeframe"],
                                     rows, float(chosen["cost"]))
                    if not out.get("ok"):
                        logger.warning(f"pine alerts {symbol}: {out.get('error')}")
                        watch.levels = {}
                        continue
                    watch.closed(out, candle, rows[-1]["close"], seen.get(key), {r["time"]: r["close"] for r in rows})
                    seen[key] = candle
                    logger.info(f"pine alerts {symbol} {chosen['timeframe']}: checked in {time.monotonic() - started:.1f}s")
                age = price_store.age_seconds(symbol)
                price = price_store.get(symbol, fallback=False)
                opens, closes = session(symbol)
                if price and age is not None and age <= 10 and opens <= now.hour * 60 + now.minute < closes:
                    watch.touched(float(price), candle + minutes * 60, now)
        except Exception as e:                      # one bad pass must not end the alerts
            logger.warning(f"pine alerts: {type(e).__name__}")
            time.sleep(10)


def problems() -> list[str]:
    found = []
    if not config():
        found.append(f"no .pine file in {FOLDER}")
    if not shutil.which("node"):
        found.append("Node.js is not installed")
    if not LIBRARY.exists():
        found.append("PineTS is not installed: npm install pinets@0.13.1 --prefix data/pine")
    return found


def start() -> None:
    """Start the watcher once, only when a script is in place."""
    global _thread
    if _thread or not config():
        return
    with _guard:
        if _thread:
            return
        if missing := problems():
            logger.warning("pine alerts off: " + "; ".join(missing))
            _thread = True
            return
        _thread = threading.Thread(target=_loop, name="pine-alerts", daemon=True)
        _thread.start()
        chosen = config()
        watched = f"{', '.join(chosen['symbols'])} {chosen['timeframe']}"
        logger.info(f"pine alerts on: {watched}")
        _send(f"pine:on:{datetime.now(IST):%Y-%m-%d}:{watched}", f"🔔 Pine alerts on: {html.escape(watched)}. Paper only.")


def main() -> int:
    if missing := problems():
        print("Not ready:\n  " + "\n  ".join(missing))
        return 1
    sender = _sender()
    if not sender.is_configured:
        print("Telegram is not set up: add TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID to .env")
        return 1
    chosen = config()
    now = int(time.time()) // 60 * 60 + 19800
    rows = [{"time": now - (200 - i) * 60, "open": 100, "high": 101, "low": 99, "close": 100, "volume": 0} for i in range(200)]
    out = run_script(chosen["script"].read_text(encoding="utf-8-sig"), chosen["symbols"][0], "1m", rows, float(chosen["cost"]))
    if not out.get("ok"):
        print(f"The script did not run: {out.get('error')}")
        return 1
    sent = sender.send_message(f"🔔 Test: Pine alerts are set up for {html.escape(', '.join(chosen['symbols']))} {chosen['timeframe']}.")
    print("Ready. Test message sent." if sent else "Script runs, but Telegram did not accept the test message.")
    return 0 if sent else 1


if __name__ == "__main__":
    sys.exit(main())
