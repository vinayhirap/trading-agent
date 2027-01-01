"""The NSP engine inside the dashboard process, so the page works without a second terminal.

It borrows the price feed's Angel One login: a second login would risk logging the feed out.
"""
import threading
import time
from datetime import datetime

from loguru import logger

from src.nsp import nsp_status
from src.nsp import nsp_signal_engine as eng
from src.nsp.nsp_manager import nsp_manager

_lock = threading.Lock()
_work = threading.Lock()      # a tick and a preview must not run together
_scheduler = None
TRIES = 3


class DashboardEngine(eng.NSPSignalEngine):
    def connect(self) -> bool:
        from src.streaming.angel_one_ticker import angel_one_ticker
        api = getattr(angel_one_ticker, "_smart_api", None)
        ok = api is not None and bool(getattr(angel_one_ticker, "_auth_token", None))
        self.adapter._smart_api, self.adapter._connected = (api, True) if ok else (None, False)
        self._login_day = datetime.now(eng.IST).date() if ok else None
        return True

    def _fetch_ohlcv(self, symbol, interval, bars):
        if self._login_day is None:
            return super()._fetch_ohlcv(symbol, interval, bars)
        from src.data.angel_candles import _wait_turn     # one queue with the charts
        for attempt in range(1, TRIES + 1):
            self._yahoo.discard(symbol)
            _wait_turn()
            df = super()._fetch_ohlcv(symbol, interval, bars)
            if symbol not in self._yahoo or attempt == TRIES:
                return df
            time.sleep(3 * attempt)      # usually "Too many requests": Angel One clears in seconds


def _tick(engine) -> None:
    with _work:
        engine.tick()


def _preview_key(symbol: str) -> tuple:
    """A preview is redone when the Angel One login arrives, and once the day's candles are complete."""
    from src.streaming.angel_one_ticker import angel_one_ticker
    now = datetime.now(eng.IST)
    return (symbol, now.date(), bool(getattr(angel_one_ticker, "_auth_token", None)),
            (now.hour, now.minute) >= (15, 30))


def _preview(engine, previewed: set) -> None:
    """With the market closed, show each symbol's latest scores and settle open signals."""
    if eng._is_session_active() or not _work.acquire(blocking=False):
        return
    try:
        for symbol in nsp_manager.active_symbols():
            key = _preview_key(symbol)
            if key in previewed:
                continue
            try:
                engine.connect()
                if engine.preview(symbol):
                    previewed.add(key)
            except Exception as e:
                logger.warning(f"NSP [{symbol}] preview failed: {type(e).__name__}")
                engine._note(symbol, f"Preview failed: {type(e).__name__}")
    finally:
        _work.release()


def start() -> bool:
    """True if this call started the engine. Does nothing if one is already beating."""
    global _scheduler
    with _lock:
        if _scheduler is not None or nsp_status.read()["running"]:
            return False
        from apscheduler.schedulers.background import BackgroundScheduler
        engine, previewed = DashboardEngine(), set()
        sched = BackgroundScheduler(timezone=str(eng.IST))
        sched.add_job(_tick, "cron", args=[engine], day_of_week="mon-fri", hour="9-15", minute="*/5",
                      second=10, max_instances=1, misfire_grace_time=60)
        # separate jobs: a slow data request must not stop the heartbeat
        sched.add_job(nsp_status.beat, "interval", seconds=30)
        sched.add_job(_preview, "interval", args=[engine, previewed], seconds=30, max_instances=1,
                      next_run_time=datetime.now(eng.IST))
        nsp_status.beat()
        sched.start()
        _scheduler = sched
        logger.info("NSP engine started inside the dashboard")
        return True
