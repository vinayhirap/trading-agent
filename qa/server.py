"""Starts the dashboard inside the QA sandbox. Run with the sandbox as the working directory.

offline: no network, no credentials, fake prices, market treated as open.
live:    real feeds and your .env values (kept in memory), Telegram switched off.
"""
import os
import socket
import sys
import threading
import time
from pathlib import Path

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
PORT, MODE = int(sys.argv[1]), sys.argv[2]

SECRET_PREFIXES = ("ANGEL", "TELEGRAM", "GROWW", "NEWS_", "GNEWS", "COINSWITCH", "ANTHROPIC",
                   "ZERODHA", "DASHBOARD", "ENABLE_", "NSP_", "INITIAL_CAPITAL", "MAX_")
LOCAL = ("127.0.0.1", "localhost", "::1", None, "")


def go_offline() -> None:
    for key in [k for k in os.environ if k.upper().startswith(SECRET_PREFIXES)]:
        del os.environ[key]
    os.environ.update(HTTP_PROXY="http://127.0.0.1:9", HTTPS_PROXY="http://127.0.0.1:9",
                      NO_PROXY="127.0.0.1,localhost", INITIAL_CAPITAL="25000")
    real = socket.getaddrinfo

    def only_local(host, *args, **kwargs):
        if host not in LOCAL:
            raise OSError(f"QA sandbox is offline, blocked: {host}")
        return real(host, *args, **kwargs)

    socket.getaddrinfo = only_local


def feed_prices() -> None:
    """Keeps fresh broker-labelled prices so paper orders can be tested on any day."""
    import yfinance as yf
    from src.data.models import ALL_SYMBOLS, AssetClass
    from src.streaming.price_store import price_store

    wanted = {s: i for s, i in ALL_SYMBOLS.items() if i.asset_class == AssetClass.EQUITY}
    prices = {s: float(yf.Ticker(i.symbol).fast_info.last_price) for s, i in wanted.items()}
    prices["USDINR"] = 90.0
    while True:
        for symbol, price in prices.items():
            price_store.update(symbol, round(price, 2), "angel")
        time.sleep(3)


class FakeStudy:
    class best_trial:
        value = 0.5

    trials = [1, 2, 3]


def main() -> None:
    if MODE == "offline":
        go_offline()
        from src.utils.market_hours import MarketHours
        MarketHours.is_nse_tradeable = lambda self, *a, **k: True
        MarketHours.is_mcx_tradeable = lambda self, *a, **k: True
        from src.prediction import optuna_tuner   # real tuning takes many minutes
        optuna_tuner.OptunaTuner.__init__ = lambda self, *a, **k: None
        optuna_tuner.OptunaTuner.run = lambda self, *a, **k: FakeStudy
        threading.Thread(target=feed_prices, daemon=True).start()
    else:
        from dotenv import dotenv_values
        env_file = os.environ.pop("QA_ENV_FILE", "")
        for key, value in (dotenv_values(env_file) if env_file else {}).items():
            if value is not None and not key.upper().startswith(("TELEGRAM", "DASHBOARD")):
                os.environ[key] = value
    import uvicorn
    uvicorn.run("web.main:app", host="127.0.0.1", port=PORT, log_level="warning")


if __name__ == "__main__":
    main()
