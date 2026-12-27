"""Real feeds, read-only. Run with --live. Uses your .env; Telegram is switched off; no orders are placed."""
import time

import pytest

from qa import sandbox


@pytest.fixture(scope="module")
def live(request, tmp_path_factory):
    if not request.config.getoption("--live"):
        pytest.skip("needs --live")
    srv = sandbox.Server(sandbox.build(tmp_path_factory.mktemp("live"), offline=False), "live")
    srv.start()
    client = srv.client()
    time.sleep(60)   # let the price feeds connect
    yield client
    log = srv.log_text()
    srv.stop()
    out = sandbox.PROJECT / "logs" / "qa"
    out.mkdir(parents=True, exist_ok=True)
    (out / "server_live.log").write_text(log, encoding="utf-8")


@pytest.mark.severity("High")
def test_live_prices(live):
    """Key symbols have a price"""
    prices = live.get("/api/prices").json()["prices"]
    missing = [s for s in ("NIFTY50", "BANKNIFTY", "RELIANCE", "SBIN", "TCS", "USDINR") if s not in prices]
    assert not missing, f"no price for {missing}"


@pytest.mark.severity("High")
def test_prices_agree_with_yahoo(live):
    """Dashboard share prices are within 2% of a fresh Yahoo quote"""
    import yfinance as yf
    prices = live.get("/api/prices").json()["prices"]
    wrong, checked = [], 0
    for symbol in ("RELIANCE", "TCS", "SBIN", "INFY", "ITC", "HDFCBANK", "LT"):
        if symbol not in prices:
            continue
        other = yf.Ticker(f"{symbol}.NS").fast_info.last_price
        checked += 1
        if abs(prices[symbol]["raw"] / other - 1) > 0.02:
            wrong.append(f"{symbol}: app {prices[symbol]['raw']}, Yahoo {other:.2f}")
    assert checked, "nothing to compare"
    assert not wrong, wrong


# ok=true with nothing inside is not a working source, so each entry also says what must be there
SOURCES = {
    "/api/signals?symbols=NIFTY50,SBIN,RELIANCE": lambda b: any(b["signals"].values()),
    "/api/regime?symbol=NIFTY50": lambda b: b["regime"],
    "/api/news": lambda b: b["sentiment"]["articles"],
    "/api/events": lambda b: b["events"],
    "/api/fii-dii": lambda b: b["data"]["today"],
    "/api/options-oi?symbol=NIFTY50": lambda b: b["chain"]["strikes"],
    "/api/mcx-tokens": lambda b: b["status"],
}


@pytest.mark.parametrize("path", SOURCES)
def test_live_source(live, path):
    """The outside data behind this page is reachable and not empty"""
    body = live.get(path).json()
    if "market hours only" in str(body.get("error")):
        pytest.skip("NSE serves this only while the market is open")
    assert body.get("ok"), body.get("error")
    if path == "/api/events" and not any(e["source"] == "rss" for e in body["events"]):
        pytest.skip("Indian dates shown; the US headline feed gave nothing, which may be no news or a block")
    assert SOURCES[path](body), f"answered, but with no data: {str(body)[:200]}"


@pytest.mark.severity("High")
def test_live_backtest(live):
    """A backtest runs on real history"""
    body = live.post("/api/backtest/run", json={"symbol": "RELIANCE", "start": "2024-01-01",
                                                "end": "2026-12-24", "capital": 25000, "risk": 0.01}).json()
    assert body["ok"], body.get("error")
