# trading-agent/src/alerts/price_alert_manager.py
"""
Price and RSI alerts: watches live prices in a background thread and sends Telegram messages.

Alerts and their history are kept in data/price_alerts.json (not in git). A triggered one-time alert
stays in the list with what happened to its message, so it can be checked or set again.
Levels are compared with the price now ("at or above"), not only with a fresh crossing.
RSI is daily RSI(14): completed daily closes plus the live price.
"""
import html
import json
import os
import threading
import time
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from dataclasses import dataclass, asdict
import pandas as pd
from loguru import logger
from zoneinfo import ZoneInfo

ROOT       = Path(__file__).resolve().parents[2]  # src/alerts → src → project root
DATA_DIR   = ROOT / "data"
ALERTS_FILE = DATA_DIR / "price_alerts.json"
HISTORY_FILE = DATA_DIR / "alert_history.json"
IST        = ZoneInfo("Asia/Kolkata")

CHECK_INTERVAL = 30   # seconds between price checks
MAX_HISTORY    = 200  # keep last N fired alerts
MAX_PRICE_AGE  = 120  # seconds; an older price never fires an alert
REPEAT_GAP     = 3600 # a repeating alert stays quiet at least this long
MAX_ACTIVE     = 50
KEEP_FINISHED  = 50   # triggered and expired alerts kept in the list
VALID_DAYS     = 365  # an unused alert expires, as broker alerts do
MAX_NOTE       = 200  # a very long note would make Telegram refuse the message for ever
INDEX_SYMBOLS  = {"NIFTY50", "BANKNIFTY", "NIFTYIT", "SENSEX", "NIFTYMID", "FINNIFTY",
                  "NIFTYPHARMA", "NIFTYAUTO", "NIFTYFMCG", "NIFTYINFRA"}


def format_value(symbol: str, value: float) -> str:
    """Index points carry no rupee sign; currency pairs need four decimals."""
    if symbol in INDEX_SYMBOLS:
        return f"{value:,.2f}"
    if symbol in ("EURUSD", "GBPUSD"):
        return f"${value:,.4f}"
    if symbol.endswith("INR") or value < 10:
        return f"₹{value:,.4f}"
    return f"₹{value:,.2f}"


# ── Alert types ────────────────────────────────────────────────────────────────

ALERT_TYPES = {
    "ABOVE":           "Price rises above threshold",
    "BELOW":           "Price falls below threshold",
    "PCT_CHANGE":      "Price moves ±% from reference",
    "RSI_OVERSOLD":    "RSI drops below threshold",
    "RSI_OVERBOUGHT":  "RSI rises above threshold",
    "DAY_CHANGE":     "Price moved X% from the previous close",
}


# ── Data classes ───────────────────────────────────────────────────────────────

@dataclass
class PriceAlert:
    id:           str
    symbol:       str
    alert_type:   str         # ABOVE / BELOW / PCT_CHANGE / RSI_OVERSOLD / RSI_OVERBOUGHT
    threshold:    float       # price level or % or RSI value
    note:         str = ""    # user note, e.g. "Nifty breakout level"
    ref_price:    float = 0.0 # for PCT_CHANGE: price when alert was created
    active:       bool = True
    created_at:   str = ""
    last_checked: str = ""
    fire_once:    bool = True  # delete after firing?
    armed:        bool = True  # a repeating alert fires again only after its condition has cleared
    expired:      bool = False
    paused:       bool = False
    fired_at:     str = ""     # last time the condition was met
    fired_value:  float = 0.0
    delivery:     str = ""     # sent / off / not_set_up / retrying

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "PriceAlert":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


@dataclass
class FiredAlert:
    alert_id:    str
    symbol:      str
    alert_type:  str
    threshold:   float
    actual_value:float
    note:        str
    fired_at:    str
    message:     str


# ── Manager ────────────────────────────────────────────────────────────────────

class PriceAlertManager:
    """
    Background price alert checker.
    Loads alerts from JSON, checks live prices, fires Telegram on trigger.
    """

    def __init__(self):
            self._alerts:  list[PriceAlert] = []
            self._history: list[dict]       = []
            self._running  = False
            self._thread   = None
            self._lock     = threading.Lock()
            self._dm       = None   # lazy init — reused across all RSI checks
            DATA_DIR.mkdir(exist_ok=True)
            self._load()

    # ── Public API ─────────────────────────────────────────────────────────────

    def add_alert(
        self,
        symbol:     str,
        alert_type: str,
        threshold:  float,
        note:       str  = "",
        fire_once:  bool = True,
    ) -> str:
        """
        Add a new price alert. Returns the alert ID.

        Args:
            symbol:     e.g. "NIFTY50", "GOLD", "BTC"
            alert_type: one of ALERT_TYPES keys
            threshold:  price level, % change, or RSI value
            note:       optional human label
            fire_once:  if True, alert is deleted after first trigger
        """
        if alert_type not in ALERT_TYPES:
            raise ValueError(f"Unknown alert_type '{alert_type}'. Use: {list(ALERT_TYPES)}")
        symbol, threshold = symbol.upper(), float(threshold)
        if not threshold > 0:
            raise ValueError("The threshold must be above zero.")
        if alert_type.startswith("RSI") and threshold >= 100:
            raise ValueError("RSI is between 0 and 100.")
        if alert_type == "DAY_CHANGE" and (symbol in ("BTC", "ETH", "SOL", "XRP", "BNB") or symbol in ("USDINR", "EURUSD", "GBPUSD")):
            raise ValueError("Day change alerts need a previous close from the broker: NSE and MCX symbols only.")
        with self._lock:
            active = [a for a in self._alerts if a.active]
        if len(active) >= MAX_ACTIVE:
            raise ValueError(f"You already have {MAX_ACTIVE} active alerts. Delete one first.")
        if any((a.symbol, a.alert_type, a.threshold) == (symbol, alert_type, threshold) for a in active):
            raise ValueError("That alert already exists.")
        note = str(note or "").strip()[:MAX_NOTE]

        # For PCT_CHANGE, measure from the price now, or the last one seen if the market is shut.
        # With neither, the first fresh price becomes the reference.
        ref_price = 0.0
        if alert_type == "PCT_CHANGE":
            ref_price = self._get_price(symbol) or self._last_price(symbol)

        alert = PriceAlert(
            id         = str(uuid.uuid4())[:8],
            symbol     = symbol,
            alert_type = alert_type,
            threshold  = threshold,
            note       = note,
            ref_price  = ref_price,
            active     = True,
            created_at = datetime.now(IST).strftime("%Y-%m-%d %H:%M IST"),
            fire_once  = fire_once,
        )
        with self._lock:
            self._alerts.append(alert)
            self._save()
        logger.info(f"Alert added: {alert.symbol} {alert.alert_type} @ {alert.threshold}")
        return alert.id

    def update_alert(self, alert_id: str, threshold=None, note=None, fire_once=None, paused=None) -> None:
        """Change a waiting alert. A new level or a resume starts it afresh."""
        with self._lock:
            active = [a for a in self._alerts if a.active]
            alert = next((a for a in active if a.id == alert_id), None)
            if alert is None:
                raise ValueError("That alert is no longer waiting.")
            if threshold is not None:
                threshold = float(threshold)
                if not 0 < threshold < float("inf") or (alert.alert_type.startswith("RSI") and threshold >= 100):
                    raise ValueError("Enter a number above zero (RSI below 100).")
                if any(a is not alert and (a.symbol, a.alert_type, a.threshold)
                       == (alert.symbol, alert.alert_type, threshold) for a in active):
                    raise ValueError("That alert already exists.")
                if threshold != alert.threshold:
                    alert.threshold, alert.armed, alert.delivery = threshold, True, ""
            if note is not None:
                alert.note = str(note).strip()[:MAX_NOTE]
            if fire_once is not None:
                alert.fire_once = bool(fire_once)
            if paused is not None:
                if alert.paused and not paused:
                    alert.armed = True
                alert.paused = bool(paused)
            self._save()

    def delete_alert(self, alert_id: str) -> bool:
        """Remove alert by ID. Returns True if found."""
        with self._lock:
            before = len(self._alerts)
            self._alerts = [a for a in self._alerts if a.id != alert_id]
            removed = len(self._alerts) < before
            if removed:
                self._save()
        return removed

    def get_alerts(self) -> list[dict]:
        """Active alerts first, then finished ones, each with its current price or why there is none."""
        self._expire()
        with self._lock:
            alerts = sorted(reversed(self._alerts), key=lambda a: not a.active)
        out, prices = [], {}
        for a in alerts:
            row = a.to_dict()
            if a.active:
                if a.symbol not in prices:
                    price = self._get_price(a.symbol)
                    prices[a.symbol] = (price or None, "" if price else self._why_no_price(a.symbol))
                row["price"], row["waiting"] = prices[a.symbol]
                if a.alert_type == "DAY_CHANGE":
                    row["prev_close"] = self._prev_close(a.symbol) or None
                    if row["price"] and not row["prev_close"]:
                        row["waiting"] = "Needs the Angel One previous close"
            out.append(row)
        return out

    def get_all_alerts(self) -> list[dict]:
        """Return ALL alerts including inactive."""
        with self._lock:
            return [a.to_dict() for a in self._alerts]

    def get_history(self, limit: int = 50) -> list[dict]:
        """Return recent fired alert history."""
        with self._lock:
            return list(reversed(self._history[-limit:]))

    def clear_history(self):
        with self._lock:
            self._history = []
            self._save()

    def start(self):
        """Start background check loop (daemon thread)."""
        if self._running:
            return
        self._running = True
        self._thread  = threading.Thread(
            target=self._loop, daemon=True, name="PriceAlertManager"
        )
        self._thread.start()
        logger.info(
            f"PriceAlertManager started — "
            f"checking every {CHECK_INTERVAL}s | "
            f"{len(self._alerts)} alert(s) loaded"
        )

    def stop(self):
        self._running = False

    def check_now(self) -> list[FiredAlert]:
        """Manually trigger one check cycle. Returns list of fired alerts."""
        return self._check_all()

    # ── Background loop ────────────────────────────────────────────────────────

    def _loop(self):
        while self._running:
            try:
                fired = self._check_all()
                if fired:
                    logger.info(f"PriceAlertManager: {len(fired)} alert(s) fired")
            except Exception as e:
                logger.error(f"PriceAlertManager loop error: {e}")
            time.sleep(CHECK_INTERVAL)

    def _check_all(self) -> list[FiredAlert]:
        """Check all active alerts against live prices."""
        fired_list = []
        changed = self._expire()
        with self._lock:
            active = [a for a in self._alerts if a.active and not a.paused]

        if not active:
            if changed:
                with self._lock:
                    self._save()
            return fired_list

        prices, rsi_map = {}, {}
        for sym in {a.symbol for a in active}:
            try:
                prices[sym] = self._get_price(sym)
                if any(a.symbol == sym and a.alert_type.startswith("RSI") for a in active):
                    rsi_map[sym] = self._get_rsi(sym)
            except Exception as e:
                logger.debug(f"PriceAlertManager: {sym}: {e}")

        for alert in active:
            price = prices.get(alert.symbol)
            if not price:
                continue                       # no fresh price: wait, never guess
            if alert.alert_type == "PCT_CHANGE" and alert.ref_price <= 0:
                alert.ref_price, changed = price, True
                continue
            rsi = rsi_map.get(alert.symbol)
            if alert.alert_type.startswith("RSI") and rsi is None:
                continue

            if alert.alert_type == "DAY_CHANGE":
                prev = self._prev_close(alert.symbol)
                if not prev:
                    continue
                if alert.fired_at and not alert.fired_at.startswith(datetime.now(IST).strftime("%d %b %Y")):
                    alert.armed = True         # a new day, a new move
                met, actual_val = self._check_alert(alert, price, rsi, prev)
            else:
                met, actual_val = self._check_alert(alert, price, rsi)
            if not met:
                if not alert.armed:
                    alert.armed, changed = True, True
                continue
            if not alert.armed or alert.paused or alert not in self._alerts:  # told, paused or deleted
                continue

            fa = self._fire_alert(alert, actual_val, price)
            if fa is None:
                continue                       # not delivered: stays armed and is tried again
            fired_list.append(fa)
            alert.armed, changed = False, True
            alert.last_checked = datetime.now(IST).isoformat()
            alert.fired_at, alert.fired_value = fa.fired_at, actual_val
            if alert.fire_once:
                alert.active = False

        if changed:
            with self._lock:
                self._save()
        return fired_list

    def _check_alert(
        self, alert: PriceAlert, price: float, rsi: float, prev_close: float = 0.0
    ) -> tuple[bool, float]:
        """
        Check if alert condition is met.
        Returns (triggered, actual_value).
        """
        t = alert.alert_type

        if t == "ABOVE":
            return price >= alert.threshold, price

        elif t == "BELOW":
            return price <= alert.threshold, price

        elif t == "PCT_CHANGE":
            if alert.ref_price <= 0:
                return False, price
            pct = abs((price - alert.ref_price) / alert.ref_price * 100)
            return pct >= alert.threshold, pct

        elif t == "DAY_CHANGE":
            if prev_close <= 0:
                return False, price
            pct = abs(price / prev_close - 1) * 100
            return pct >= alert.threshold, pct

        elif t == "RSI_OVERSOLD":
            return rsi <= alert.threshold, rsi

        elif t == "RSI_OVERBOUGHT":
            return rsi >= alert.threshold, rsi

        return False, price

    def _fire_alert(
        self, alert: PriceAlert, actual_val: float, price: float
    ) -> FiredAlert | None:
        """Send and record. None means it could not be delivered and should be retried."""
        now_str = datetime.now(IST).strftime("%d %b %Y %H:%M IST")

        level = format_value(alert.symbol, alert.threshold)
        type_labels = {
            "ABOVE":          f"📈 Price is at or above {level}",
            "BELOW":          f"📉 Price is at or below {level}",
            "PCT_CHANGE":     f"⚡ Price moved {actual_val:.1f}% from {format_value(alert.symbol, alert.ref_price)}",
            "DAY_CHANGE":     f"⚡ Price is {actual_val:.1f}% from the previous close",
            "RSI_OVERSOLD":   f"🟢 Daily RSI oversold: {actual_val:.1f} ≤ {alert.threshold:g}",
            "RSI_OVERBOUGHT": f"🔴 Daily RSI overbought: {actual_val:.1f} ≥ {alert.threshold:g}",
        }
        trigger_text = type_labels.get(alert.alert_type, f"Alert triggered @ {actual_val:.2f}")

        msg = (
            f"🔔 <b>PRICE ALERT TRIGGERED</b>\n"
            f"<b>{alert.symbol}</b> | {now_str}\n\n"
            f"{trigger_text}\n"
            f"Current price: <code>{format_value(alert.symbol, price)}</code>\n"
        )
        if alert.note:
            msg += f"\n📝 <i>{html.escape(alert.note)}</i>"

        from src.streaming.price_store import price_store
        if price_store.source(alert.symbol) != "angel":
            msg += "\n<i>Not from the broker feed: may be delayed</i>"

        delivery = self._deliver(alert, msg)
        if delivery is None:
            alert.delivery = "retrying"
            return None
        alert.delivery = delivery
        if delivery == "sent":
            logger.info(f"🔔 Alert sent: {alert.symbol} {alert.alert_type} @ {actual_val:.2f}")

        # Record in history
        fa = FiredAlert(
            alert_id    = alert.id,
            symbol      = alert.symbol,
            alert_type  = alert.alert_type,
            threshold   = alert.threshold,
            actual_value= actual_val,
            note        = alert.note,
            fired_at    = now_str,
            message     = msg,
        )
        with self._lock:
            self._history.append(asdict(fa))
            # Trim history
            if len(self._history) > MAX_HISTORY:
                self._history = self._history[-MAX_HISTORY:]
            self._save()

        return fa

    def _deliver(self, alert: PriceAlert, msg: str) -> str | None:
        """"sent", "off" (category switched off), "not_set_up", or None to try again later."""
        try:
            from src.alerts import dedupe
            from src.alerts.daily_summary import NotificationPrefs
            from src.alerts.telegram_sender import make_telegram_sender_from_settings
            from config.settings import settings
            if not NotificationPrefs.load().is_enabled("price_alert"):
                return "off"
            sender = make_telegram_sender_from_settings(settings)
            if not sender.is_configured:
                return "not_set_up"
            key = f"price:{alert.id}:{alert.threshold:g}"
            if sender.send_once(key, 30 * 86400 if alert.fire_once else REPEAT_GAP, msg):
                return "sent"
            # a one-time message already claimed went out before a crash or restart
            return "sent" if alert.fire_once and dedupe.claimed(key) else None
        except Exception as e:
            logger.error(f"Alert Telegram send failed: {type(e).__name__}")
            return None

    def _expire(self) -> bool:
        """Retire old alerts and trim finished ones. True if anything changed."""
        cutoff = (datetime.now(IST) - timedelta(days=VALID_DAYS)).strftime("%Y-%m-%d")
        with self._lock:
            old = [a for a in self._alerts if a.active and a.created_at and a.created_at[:10] < cutoff]
            for a in old:
                a.active, a.expired = False, True
            finished = [a for a in self._alerts if not a.active]
            drop = {a.id for a in finished[:-KEEP_FINISHED]}
            if drop:
                self._alerts = [a for a in self._alerts if a.id not in drop]
        return bool(old or drop)

    # ── Price / RSI fetchers ───────────────────────────────────────────────────

    def _last_price(self, symbol: str) -> float:
        """Last price seen, however old, in the unit shown. 0 if unknown. Only for a reference."""
        from src.streaming.price_store import convert_price, price_store
        raw = price_store.get(symbol, fallback=False)
        if not raw or (symbol in price_store.MCX_SYMBOLS_NO_FALLBACK and price_store.source(symbol) != "angel"):
            return 0.0
        rate = price_store.get("USDINR", fallback=False)
        if convert_price(symbol, raw, 2.0) == raw:
            return float(raw)
        return convert_price(symbol, raw, rate) if rate else 0.0

    def _prev_close(self, symbol: str) -> float:
        """Previous close from the broker, only when the live price is from the broker too."""
        try:
            from src.streaming.price_store import price_store
            from web.dashboard import previous_closes
            if price_store.source(symbol) != "angel":
                return 0.0
            return float(previous_closes().get(symbol, {}).get("prev_close") or 0)
        except Exception as e:
            logger.debug(f"previous close {symbol}: {type(e).__name__}")
            return 0.0

    def _why_no_price(self, symbol: str) -> str:
        from src.analysis.realtime_advisor import market_open_for
        from src.streaming.price_store import price_store
        if not market_open_for(symbol):
            return "Market closed"
        if symbol in price_store.MCX_SYMBOLS_NO_FALLBACK and price_store.source(symbol) != "angel":
            return "Needs the Angel One feed"
        return "No price in the last 2 minutes"

    def _get_price(self, symbol: str) -> float:
        """
        Current price as the dashboard shows it (rupees). 0 when the market is closed or the last
        price is older than MAX_PRICE_AGE: an alert must never fire on yesterday's close.
        """
        from src.analysis.realtime_advisor import market_open_for
        from src.streaming.price_store import convert_price, price_store

        if not market_open_for(symbol):
            return 0.0

        def fresh(sym):
            age = price_store.age_seconds(sym)
            if age is None or age > MAX_PRICE_AGE:
                return 0.0
            return float(price_store.get(sym, fallback=False) or 0.0)

        # MCX has no usable substitute for the exchange price
        if symbol in price_store.MCX_SYMBOLS_NO_FALLBACK and price_store.source(symbol) != "angel":
            return 0.0
        raw = fresh(symbol)
        if not raw:
            return 0.0
        if convert_price(symbol, raw, 2.0) == raw:       # already quoted as shown
            return raw
        rate = fresh("USDINR")
        return convert_price(symbol, raw, rate) if rate else 0.0

    def _get_rsi(self, symbol: str) -> float | None:
        """Daily RSI(14) including the live price, or None when recent candles do not support it."""
        try:
            from src.data.manager import DataManager
            from src.data.models import Interval
            from src.features.indicators import rsi
            from src.streaming.price_store import price_store
            if self._dm is None:
                self._dm = DataManager()
            df = self._dm.get_ohlcv(symbol, Interval.D1, days_back=120)
            raw = price_store.get(symbol, fallback=False)
            if df.empty or not raw:
                return None
            today = datetime.now(IST).date()
            # a daily bar stamped in UTC can carry the previous date, so read its date in IST
            index = df.index.tz_convert(IST) if df.index.tz is not None else df.index
            done = df["close"][index.date < today]
            if len(done) < 20 or (today - index[len(done) - 1].date()).days > 5:
                return None
            if abs(raw / float(done.iloc[-1]) - 1) > 0.25:     # candles and feed in different units
                return None
            closes = pd.concat([done, pd.Series([raw])], ignore_index=True).astype(float)
            value = float(rsi(closes, 14).iloc[-1])
            return value if value == value else None
        except Exception as e:
            logger.debug(f"RSI {symbol}: {type(e).__name__}")
            return None

    # ── Persistence ────────────────────────────────────────────────────────────

    def _save(self):
        try:
            data = {
                "alerts":  [a.to_dict() for a in self._alerts],
                "history": self._history,
            }
            part = ALERTS_FILE.with_name(ALERTS_FILE.name + ".part")
            part.write_text(json.dumps(data, indent=2))
            os.replace(part, ALERTS_FILE)
        except Exception as e:
            logger.error(f"PriceAlertManager save failed: {e}")

    def _load(self):
        try:
            if ALERTS_FILE.exists():
                data = json.loads(ALERTS_FILE.read_text())
                self._alerts  = [PriceAlert.from_dict(d) for d in data.get("alerts",  [])]
                self._history = data.get("history", [])
                logger.info(
                    f"PriceAlertManager loaded: "
                    f"{len(self._alerts)} alerts, {len(self._history)} history"
                )
        except Exception as e:
            logger.error(f"PriceAlertManager load failed, keeping a copy of the file: {e}")
            try:                      # the next save would overwrite it
                os.replace(ALERTS_FILE, ALERTS_FILE.with_name(ALERTS_FILE.name + ".bad"))
            except OSError:
                pass
            self._alerts  = []
            self._history = []


# Module-level singleton
alert_manager = PriceAlertManager()