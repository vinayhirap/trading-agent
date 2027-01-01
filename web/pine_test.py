"""
Test the Pine script in data/pine on months of Angel One candles, with its own statistics table.

    python -m web.pine_test                      NIFTY50, 5 min, 6 months, 15 points cost
    python -m web.pine_test --months 3 --tf 1m
    python -m web.pine_test --until 2026-09-30   keep later months unseen while choosing settings
    python -m web.pine_test --set "ADX minimum=20"

Candles are saved in data/cache, so repeat runs use the same data without logging in.
Stop the app before the first download: a second Angel One login can end the app's session.
"""
import argparse
import json
import shutil
import subprocess
import sys
import time
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd

from web import pine_watch

IST = ZoneInfo("Asia/Kolkata")
CACHE = pine_watch.ROOT / "data" / "cache"
CHUNK_DAYS = {"1m": 25, "5m": 80, "15m": 150}      # kept under Angel One's limit for one request
COST_INPUT = "Stats: assumed cost per trade in index points (brokerage + slippage)"
STATS_INPUT = "Show stats table (full-position R, blocked-reason counters)"


WAITS = (1, 5, 15, 30, 60)     # seconds before each try: a refused request needs a real rest


def download(api, exchange: str, token: str, frame: str, first: date, last: date, pause: float = 1.0) -> list:
    from src.data.adapters.angel_one_adapter import ANGEL_INTERVAL_MAP
    from src.data.models import Interval

    interval = ANGEL_INTERVAL_MAP[{"1m": Interval.M1, "5m": Interval.M5, "15m": Interval.M15}[frame]]
    rows, start = [], first
    while start <= last:
        end = min(last, start + timedelta(days=CHUNK_DAYS[frame] - 1))
        message = ""
        for wait in WAITS:
            time.sleep(pause * wait)
            try:
                reply = api.getCandleData({"exchange": exchange, "symboltoken": token, "interval": interval,
                                           "fromdate": f"{start} 09:00", "todate": f"{end} 15:45"})
                if reply and reply.get("status"):
                    rows += reply.get("data") or []
                    break
                message = str((reply or {}).get("errorCode") or "no data")
            except Exception as e:                    # the text may quote headers: keep the type only
                message = type(e).__name__
        else:
            raise RuntimeError(f"Angel One gave no candles for {start} to {end}: {message}")
        print(f"  {start} to {end}: {len(rows)} candles so far")
        start = end + timedelta(days=1)
    return rows


def chart_rows(raw: list) -> list[dict]:
    """Angel One's rows as the chart writes them, normal trading hours only."""
    seen = {}
    for stamp, o, h, l, c, v in raw:
        t = datetime.fromisoformat(stamp)
        if t.hour * 60 + t.minute < 15 * 60 + 30 and l > 0:
            seen[int(t.timestamp()) + 19800] = (o, h, l, c, v)
    return [{"time": k, "open": o, "high": h, "low": l, "close": c, "volume": v}
            for k, (o, h, l, c, v) in sorted(seen.items())]


def candles(symbol: str, frame: str, months: int, refresh: bool) -> list[dict]:
    saved = CACHE / f"pine_{symbol}_{frame}_{months}m.csv"
    if saved.exists() and not refresh:
        print(f"Using the candles saved on {date.fromtimestamp(saved.stat().st_mtime)} (--refresh to download again)")
        return pd.read_csv(saved).to_dict("records")
    from src.data.adapters.angel_one_adapter import ANGEL_TOKENS
    from src.streaming.angel_one_ticker import NSE_TOKENS, angel_one_ticker

    if not angel_one_ticker._authenticate():
        raise RuntimeError("Angel One login failed: check the .env settings")
    exchange, token = ANGEL_TOKENS.get(symbol) or NSE_TOKENS[symbol]
    today = datetime.now(IST).date()
    rows = chart_rows(download(angel_one_ticker._smart_api, exchange, token, frame,
                               today - timedelta(days=months * 31), today))
    CACHE.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(saved, index=False)
    return rows


def run(source: str, symbol: str, frame: str, rows: list, inputs: dict) -> dict:
    job = {"source": source, "symbol": symbol, "tf": frame, "rows": rows, "minuteRows": rows,
           "commodity": False, "inputs": inputs, "keepTables": True}
    done = subprocess.run([shutil.which("node") or "node", str(pine_watch.RUNNER), str(pine_watch.LIBRARY)],
                          input=json.dumps(job), capture_output=True, text=True, encoding="utf-8", timeout=1800)
    lines = done.stdout.strip().splitlines()
    return json.loads(lines[-1]) if lines else {"ok": False, "error": "Node.js gave no answer (out of memory?)"}


def value(text: str):
    if text.lower() in ("true", "false"):
        return text.lower() == "true"
    try:
        return float(text) if "." in text else int(text)
    except ValueError:
        return text


def main(argv: list | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--symbol", default="NIFTY50")
    parser.add_argument("--tf", choices=list(CHUNK_DAYS), default="5m")
    parser.add_argument("--months", type=int, default=6)
    parser.add_argument("--cost", type=float, default=15.0)
    parser.add_argument("--until", help="use candles up to this date only (YYYY-MM-DD)")
    parser.add_argument("--since", help="use candles from this date only (YYYY-MM-DD)")
    parser.add_argument("--set", action="append", default=[], metavar="NAME=VALUE", help="change a script input")
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args(argv)

    if missing := pine_watch.problems():
        print("Not ready:\n  " + "\n  ".join(missing))
        return 1
    try:
        rows = candles(args.symbol.upper(), args.tf, args.months, args.refresh)
    except (RuntimeError, KeyError) as e:
        print(f"No candles: {e}")
        return 1
    day = lambda r: datetime.fromtimestamp(r["time"] - 19800, IST).date().isoformat()
    rows = [r for r in rows if (not args.since or day(r) >= args.since) and (not args.until or day(r) <= args.until)]
    if len(rows) < 300:
        print(f"Only {len(rows)} candles: too few to test.")
        return 1
    inputs = {COST_INPUT: args.cost, STATS_INPUT: True}
    for item in args.set:
        name, _, text = item.partition("=")
        inputs[name.strip()] = value(text.strip())
    print(f"Running on {len(rows)} candles, {day(rows[0])} to {day(rows[-1])}. This can take some minutes.")
    out = run(pine_watch.config()["script"].read_text(encoding="utf-8-sig"), args.symbol.upper(), args.tf, rows, inputs)
    if not out.get("ok"):
        print(f"The script did not run: {out.get('error')}")
        return 1
    for table in out.get("tables", []):
        for line in table:
            print("  " + " | ".join(line))
    print(f"\n  Buy and hold over the same candles: {rows[-1]['close'] - rows[0]['open']:+.0f} points")
    if args.set:
        print(f"  Changed inputs: {', '.join(args.set)}. A wrong name is ignored: check that the figures moved.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
