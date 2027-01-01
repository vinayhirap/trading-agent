"""
How far the Charts page's candles agree with each other, measured on your own Angel One feed.

    python -m web.chart_check                 NIFTY50
    python -m web.chart_check RELIANCE GOLD

1 minute candles are added up into 5 and 15 minute candles and compared with the ones Angel One sends.
This checks the broker's data against itself, not against the exchange, and says nothing about signals.
Stop the app first: a second Angel One login can end the app's session.
"""
import sys
import time

from web import candles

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


def main(argv: list | None = None) -> int:
    from src.streaming.angel_one_ticker import angel_one_ticker

    wanted = [s.upper() for s in (sys.argv[1:] if argv is None else argv)] or ["NIFTY50"]
    if not angel_one_ticker._authenticate():
        print("Angel One login failed: check the .env settings")
        return 1
    bad = 0
    for symbol in wanted:
        got = {}
        for frame in ("1m", *PARTS):
            out = candles.load(symbol, frame, fresh=True)
            if not out.get("ok") or out["source"] != "Angel One" or out["stale"]:
                print(f"{symbol} {frame}: no fresh Angel One candles ({out.get('error') or out.get('note')})")
                bad += 1
                break
            got[frame] = out["candles"]
            time.sleep(1)
        else:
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
