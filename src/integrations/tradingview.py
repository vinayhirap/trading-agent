"""
Webhook receiver for TradingView alerts. A separate process from the dashboard, so that only this
one narrow endpoint is ever reachable from the internet. It records and notifies; it cannot trade.

    POST /tv   JSON body with the shared secret
"""
import html
import os
import threading
import time
from collections import deque
from pathlib import Path

import pandas as pd
from fastapi import BackgroundTasks, FastAPI, Request
from fastapi.responses import PlainTextResponse
from loguru import logger

from src.integrations import alerts as store
from src.integrations import benchmark
from src.integrations import forward
from src.integrations import intraday
from src.integrations import surveillance

# Published by TradingView (support article 43000529348), checked 26 Dec 2026
TRADINGVIEW_IPS = {"52.89.214.238", "34.212.75.30", "54.218.53.128", "52.32.178.7"}
MAX_BODY = 4096
PER_MINUTE = 30


def message(alert: dict, check: dict | None) -> str:
    """Text for Telegram. Everything from outside is escaped."""
    name, symbol = html.escape(alert["strategy"]), html.escape(alert["symbol"])
    if alert["action"] == "exit":
        return f"<b>EXIT alert</b> {symbol}\nStrategy: {name}"
    head = "DO NOT TAKE" if check["reject"] else "Paper candidate"
    lines = [f"<b>{head}</b>: {symbol} at Rs {alert['price']:,.2f}", f"Strategy: {name}"]
    if check["qty"]:
        lines += [f"Up to {check['qty']} shares, cost Rs {check['cost']:,.0f}",
                  f"Stop Rs {alert['stop']:,.2f}, loss at stop Rs {check['loss_at_stop']:,.0f}",
                  f"Break-even move Rs {check['breakeven']:.2f} a share"]
    lines += [html.escape(r) for r in check["reject"]]
    lines += ["Care: " + html.escape(w) for w in check["warn"]]
    lines.append("Untested signal. No order was placed.")
    return "\n".join(lines)


def notify(alert: dict, data_dir: Path, nse_dir: Path, limits, send) -> None:
    check = None
    try:
        if alert["action"] == "buy":
            past = [a for a in store.read_alerts(data_dir) if a["id"] != alert["id"]]
            symbols = {a["symbol"] for a in past} | {alert["symbol"]}
            history, days = forward.load_history(symbols, nse_dir)
            book = forward.replay(past, history, days, limits).get(alert["strategy"], {"trades": []})
            held = {t["symbol"]: {"quantity": t["qty"], "entry_price": t["entry"], "stop_loss": t["stop"]}
                    for t in book["trades"] if t["exit_date"] is None}
            # alerts too new to have a fill still take a slot
            for a, why in book.get("skipped", []):
                if why.startswith("waiting") and a["symbol"] not in held:
                    qty = forward.max_quantity(a["price"], a["stop"], limits.capital, limits.capital,
                                               limits.risk_pct)
                    if qty:
                        held[a["symbol"]] = {"quantity": qty, "entry_price": a["price"], "stop_loss": a["stop"]}
            if intraday.is_intraday(alert):
                # open swing positions, then today's intraday buys with no exit alert yet
                held = {t["symbol"]: {} for t in book["trades"] if t["exit_date"] is None}
                closed = forward.closed_record(intraday.replay(past, limits, data_dir).get(
                    alert["strategy"], {"trades": []})["trades"])
                for a in sorted(past, key=lambda a: a["received"]):
                    if a["strategy"] == alert["strategy"] and a["day"] == alert["day"] and intraday.is_intraday(a):
                        if a["action"] == "buy" and not a.get("surveillance", {}).get("reject"):
                            held[a["symbol"]] = {}
                        elif a["action"] == "exit":
                            held.pop(a["symbol"], None)
            else:
                closed = forward.closed_record(book["trades"])
            check = forward.check_alert(alert, history.get(alert["symbol"]), limits, held, closed)
            if not check["reject"]:        # today's fills and candles are not in yet, so this cannot be worked out
                check["warn"].append("Today's daily loss limit is NOT checked. Take nothing if today's losses "
                                     "have already reached it.")
        text = message(alert, check)
    except Exception as e:
        logger.error(f"Alert check failed: {type(e).__name__}: {e}")
        text = f"Alert received for {html.escape(alert['symbol'])}, but the check failed. Do not act on it."
    if not send(text):
        logger.warning("Alert stored, but no Telegram message was sent.")


def send_with_retry(text: str) -> bool:
    """A rejected or unreachable send is tried again. A timeout is not: it may have arrived."""
    from src.alerts.daily_summary import NotificationPrefs
    from src.alerts.telegram_sender import TelegramSender
    sender = TelegramSender()
    if not sender.is_configured or not NotificationPrefs.load().is_enabled("signal_alert"):
        return False
    for wait in (0, 5, 30):
        time.sleep(wait)
        if sender.send_message(text) or sender.uncertain:
            return True
    return False


def create_app(secret: str | None = None, data_dir: Path = store.DATA_DIR, nse_dir: Path = forward.NSE_DIR,
               limits=None, send=None, check_ip: bool | None = None, refresh_lists: bool = False) -> FastAPI:
    secret = secret or store.load_secret(data_dir)
    limits = limits or forward.limits_from_settings()
    send = send or send_with_retry
    if check_ip is None:
        check_ip = os.environ.get("TV_IP_CHECK") == "1"

    if refresh_lists:
        def keep_fresh():
            while True:
                try:
                    status = surveillance.refresh(data_dir)
                    logger.info(f"NSE lists: {status}")
                except Exception as e:
                    logger.warning(f"NSE lists not refreshed: {type(e).__name__}")
                try:
                    benchmark.refresh(data_dir)
                except (Exception, SystemExit) as e:
                    logger.warning(f"NIFTY 50 history not refreshed: {type(e).__name__}")
                time.sleep(6 * 3600)
        threading.Thread(target=keep_fresh, daemon=True).start()

    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    recent: deque = deque()
    lock = threading.Lock()

    def caller(request: Request) -> str:
        peer = request.client.host if request.client else ""
        forwarded = request.headers.get("x-forwarded-for", "")
        # only the tunnel on this PC is trusted to say who called; it appends the real address last
        if forwarded and peer in ("127.0.0.1", "::1"):
            return forwarded.split(",")[-1].strip()
        return peer

    def refused(reason: str) -> None:
        logger.warning(f"Alert refused: {reason}")
        try:
            with lock:
                store.log_refused(reason, data_dir)
        except OSError as e:
            logger.warning(f"Refusal not saved: {type(e).__name__}")

    def reply(status: int, text: str) -> PlainTextResponse:
        return PlainTextResponse(text, status_code=status)

    @app.post("/tv")
    async def receive(request: Request, tasks: BackgroundTasks):
        if check_ip and caller(request) not in TRADINGVIEW_IPS:
            refused("sender is not a TradingView address")
            return reply(403, "refused")
        body = b""
        async for chunk in request.stream():
            body += chunk
            if len(body) > MAX_BODY:
                refused("message too large")
                return reply(413, "too large")
        try:
            alert = store.parse(body, secret)
        except store.Rejected as e:
            refused(str(e))
            return reply(e.status, "rejected")
        if alert["action"] == "buy" and alert["exchange"] == "NSE":
            # stored with the alert: the forward test must use what was known on the day, not later
            try:
                alert["surveillance"] = surveillance.check(alert["symbol"], alert["day"], data_dir)
            except Exception as e:
                logger.warning(f"Surveillance check failed: {type(e).__name__}")
                alert["surveillance"] = {"reject": [], "warn": ["NOT CHECKED: NSE lists."]}
        with lock:
            now = time.monotonic()
            while recent and now - recent[0] > 60:
                recent.popleft()
            if len(recent) >= PER_MINUTE:          # counted after the secret, so strangers cannot use it up
                return reply(429, "too many")
            recent.append(now)
            if not store.save_alert(alert, data_dir):
                return reply(200, "already received")
        logger.info(f"Alert stored: {alert['strategy']} {alert['action']} {alert['symbol']}")
        # TradingView gives up after 3 seconds, so prices are read after the reply
        tasks.add_task(notify, alert, data_dir, nse_dir, limits, send)
        return reply(200, "ok")

    return app
