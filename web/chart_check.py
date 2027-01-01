"""
How far the Charts page's candles agree with each other, measured on your own Angel One feed.

    python -m web.chart_check                 NIFTY50
    python -m web.chart_check RELIANCE GOLD

1 minute candles are added up into 5 and 15 minute candles and compared with the ones Angel One sends.
This checks the broker's data against itself, not against the exchange, and says nothing about signals.
Stop the app first: a second Angel One login can end the app's session.
If Angel One refuses requests, this waits and asks again, which can take a few minutes.
"""
import sys
import time
from datetime import date, datetime, timedelta

from web import candles, pine_test

TOLERANCE = 0.0005        # 0.05 percent: half a point on 1,000
PARTS = {"5m": 5, "15m": 15}


def compare(minute: list[dict], larger: list[dict], minutes: int) -> tuple[int, int, list[int]]:
    """(candles compared, candles that agree, start times that differ). Only whole candles count."""
    have = {r["time"]: r for r in minute}
    compared, agreed, differ = 0, 0, []
    for bar in larger[:-1]:                       # the newest may still be forming
        parts = [have.get(bar["time"] + 60 * i) for i in range(minutes)]
        if not all(parts):
            continue
        built = (parts[0]["open"], max(p["high"] for p in parts), min(p["low"] for p in parts), parts[-1]["close"])
        compared += 1
        if all(abs(a - bar[k]) <= bar[k] * TOLERANCE for a, k in zip(built, ("open", "high", "low", "close"))):
            agreed += 1
        else:
            differ.append(bar["time"])
    return compared, agreed, differ


def fetch(api, symbol: str, frame: str, first: date, last: date, pause: float = 1.0) -> list[dict]:
    """Angel One candles only, waiting out refusals. No Yahoo stand-in: that would check the wrong data."""
    from src.data.adapters.angel_one_adapter import ANGEL_TOKENS
    from src.streaming.angel_one_ticker import NSE_TOKENS

    exchange, token = ANGEL_TOKENS.get(symbol) or NSE_TOKENS[symbol]
    raw = pine_test.download(api, exchange, token, frame, first, last, pause=pause)
    if symbol not in candles.MCX | candles.CURRENCY:
        return pine_test.chart_rows(raw)                    # normal trading hours only
    return [{"time": int(datetime.fromisoformat(t).timestamp()) + 19800, "open": o, "high": h, "low": l,
             "close": c, "volume": v} for t, o, h, l, c, v in raw]


def main(argv: list | None = None) -> int:
    from src.streaming.angel_one_ticker import angel_one_ticker

    wanted = [s.upper() for s in (sys.argv[1:] if argv is None else argv)] or ["NIFTY50"]
    if not angel_one_ticker._authenticate():
        print("Angel One login failed: check the .env settings")
        return 1
    today = datetime.now(pine_test.IST).date()
    bad = 0
    for symbol in wanted:
        try:
            got = {frame: fetch(angel_one_ticker._smart_api, symbol, frame, today - timedelta(days=5), today)
                   for frame in ("1m", *PARTS)}
        except (RuntimeError, KeyError) as e:
            print(f"{symbol}: not checked. {e}")
            bad += 1
            continue
        if not got["1m"]:
            print(f"{symbol}: Angel One sent no candles for these days")
            bad += 1
            continue
        print(f"{symbol}: {candles.missing(symbol, '1m', got['1m'])} one-minute candles missing inside the days loaded")
        for frame, minutes in PARTS.items():
            compared, agreed, differ = compare(got["1m"], got[frame], minutes)
            share = f"{agreed / compared * 100:.1f}%" if compared else "nothing to compare"
            print(f"  {frame}: {agreed} of {compared} candles agree with the 1 minute data ({share})")
            for start in differ[-3:]:
                print(f"    differs at {time.strftime('%d %b %H:%M', time.gmtime(start))} IST")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
