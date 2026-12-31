"""
Forward test for alerts marked "product": "intraday", on Angel One 5-minute candles.

  entry   open of the first 5-minute bar that starts after the alert arrived, plus slippage
  stop    at the stop, or the open if the bar opens below it; assumed before the target
  exit    exit alert: next bar's open. Otherwise square off at the 15:15 bar
"""
import time
from datetime import datetime, time as clock
from pathlib import Path

import pandas as pd

from src.integrations.alerts import DATA_DIR, IST, ensure_dir
from src.integrations.forward import SLIPPAGE, Limits, candidates, closed_record
from src.risk.costs import round_trip
from src.risk.guard import max_quantity
from src.risk.protections import entry_block

SQUARE_OFF = clock(15, 15)


def is_intraday(alert: dict) -> bool:
    return alert.get("product") == "intraday"


def _when(alert: dict) -> pd.Timestamp:
    return pd.Timestamp(datetime.fromisoformat(alert["received"]).astimezone(IST).replace(tzinfo=None))


def _path(symbol: str, day: str, data_dir: Path) -> Path:
    return data_dir / "candles" / f"{symbol}_{day}.csv"      # symbol is validated by alerts.parse


def load_candles(symbol: str, day: str, data_dir: Path = DATA_DIR) -> pd.DataFrame | None:
    path = _path(symbol, day, data_dir)
    return pd.read_csv(path, parse_dates=["time"]) if path.exists() else None


def fetch_missing(alerts: list[dict], api=None, master=None, data_dir: Path = DATA_DIR,
                  now: datetime | None = None, pause: float = 0.5) -> dict:
    """Download candles for finished days only, so a half-day is never cached."""
    now = now or datetime.now(IST)
    wanted = sorted({(a["symbol"], a["day"]) for a in alerts
                     if is_intraday(a) and a["action"] == "buy" and a["exchange"] == "NSE"})
    wanted = [(s, d) for s, d in wanted if not _path(s, d, data_dir).exists()
              and (d < now.date().isoformat() or (d == now.date().isoformat() and now.time() >= clock(15, 45)))]
    stats = {"saved": 0, "failed": []}
    if not wanted:
        return stats
    from src.data import angel_history
    if api is None:
        from src.integrations.angel_account import connect
        api = connect()
    master = master or angel_history.download_master()
    (ensure_dir(data_dir) / "candles").mkdir(exist_ok=True)
    for symbol, day in wanted:
        found = next(filter(None, (angel_history.find_token(master, n) for n in candidates(symbol))), None)
        rows = []
        if found:
            time.sleep(pause)                                # stay under the rate limit
            try:
                reply = api.getCandleData({"exchange": found[0], "symboltoken": found[1],
                                           "interval": "FIVE_MINUTE", "fromdate": f"{day} 09:15",
                                           "todate": f"{day} 15:30"})
                rows = (reply or {}).get("data") or []
            except Exception as e:
                stats["failed"].append(f"{symbol} {day}: {type(e).__name__}")
                continue
        if not rows:
            stats["failed"].append(f"{symbol} {day}: no candles")
            continue
        df = pd.DataFrame(rows, columns=["time", "open", "high", "low", "close", "volume"])
        df["time"] = df["time"].astype(str).str[:19]
        if df["time"].iloc[-1][11:16] < f"{SQUARE_OFF:%H:%M}":   # do not cache a half day for good
            stats["failed"].append(f"{symbol} {day}: candles stop before 15:15")
            continue
        df.to_csv(_path(symbol, day, data_dir), index=False)
        stats["saved"] += 1
    return stats


def _walk(bars: pd.DataFrame, i: int, stop: float, target, exit_time) -> dict | None:
    for j in range(i, len(bars)):
        b = bars.iloc[j]
        if j > i and b["open"] <= stop:
            price, why = b["open"], "gap below stop"
        elif j > i and exit_time is not None and b["time"] >= exit_time:
            price, why = b["open"], "exit alert"
        elif j > i and b["time"].time() >= SQUARE_OFF:
            price, why = b["open"], "square off"
        elif b["low"] <= stop:
            price, why = stop, "stop"
        elif target and j > i and b["open"] >= target:
            price, why = b["open"], "target"
        elif target and b["high"] >= target:
            price, why = target, "target"
        else:
            continue
        return {"exit_date": b["time"], "exit": price * (1 - SLIPPAGE), "why": why}
    return None                                              # candles stop before the square-off


def replay(alerts: list[dict], limits: Limits, data_dir: Path = DATA_DIR, swing: dict | None = None) -> dict:
    """`swing` is {strategy: trades}. Those fill at the open, so they take slots and cash first."""
    books: dict = {}
    alerts = sorted(alerts, key=lambda a: a["received"])
    for n, a in enumerate(alerts):
        if not is_intraday(a) or a["action"] != "buy":
            continue
        book = books.setdefault(a["strategy"], {"trades": [], "skipped": []})
        skip = book["skipped"].append
        stop = a["stop"]
        if a.get("surveillance", {}).get("reject"):
            skip((a, "under NSE surveillance"))
            continue
        if a["exchange"] != "NSE" or stop is None or stop >= a["price"]:
            skip((a, "not an NSE share with a valid stop"))
            continue
        bars = load_candles(a["symbol"], a["day"], data_dir)
        if bars is None:
            skip((a, "waiting for candles (run: tv_bridge candles)"))
            continue
        sent = _when(a)
        later = bars.index[bars["time"] >= sent]
        if not len(later) or bars["time"].iloc[later[0]].time() >= SQUARE_OFF \
                or bars["time"].iloc[later[0]].date().isoformat() != a["day"]:
            skip((a, "no bar left to enter before 15:15"))
            continue
        i = int(later[0])
        start = bars["time"].iloc[i]
        if bars["open"].iloc[i] <= stop:
            skip((a, "opened at or below the stop"))
            continue
        entry = bars["open"].iloc[i] * (1 + SLIPPAGE)
        open_now = {t["symbol"]: t for t in book["trades"] if t["exit_date"] >= start}
        closed = [t for t in book["trades"] if t["exit_date"] < start]
        day, others = start.normalize(), (swing or {}).get(a["strategy"], [])
        open_now.update({t["symbol"]: t for t in others
                         if t["entry_date"] <= day and (t["exit_date"] is None or t["exit_date"] >= day)})
        if a["symbol"] in open_now or len(open_now) >= limits.positions:
            skip((a, "already held or position limit"))
            continue
        if entry_block(closed_record(closed), limits.capital, a["symbol"], start.date()):
            skip((a, "entry block after losses"))
            continue
        lost_today = sum(t["net"] for t in closed if t["exit_date"].date() == start.date())
        # swing sales filled at the open are known by now; later ones have no time on daily bars
        lost_today += sum(t["net"] for t in others if t["exit_date"] == day
                          and t.get("why") in ("gap below stop", "exit alert"))
        if lost_today <= -limits.capital * limits.daily_loss_pct:
            skip((a, "daily loss limit"))
            continue
        cash = limits.capital + sum(t["net"] for t in closed) \
            + sum(t["net"] for t in others if t["exit_date"] is not None and t["exit_date"] < day) \
            - sum(t["entry"] * t["qty"] for t in open_now.values())
        at_risk = sum((t["entry"] - t["stop"]) * t["qty"] for t in open_now.values())
        budget = min(limits.risk_pct, limits.portfolio_risk - at_risk / limits.capital)
        qty = max_quantity(entry, stop * (1 - SLIPPAGE), limits.capital, max(0.0, cash), max(0.0, budget),
                           product="intraday")
        if not qty:
            skip((a, "risk, cash or position limit"))
            continue
        exit_time = next((_when(x) for x in alerts[n + 1:] if x["action"] == "exit" and x["day"] == a["day"]
                          and x["strategy"] == a["strategy"] and x["symbol"] == a["symbol"]), None)
        result = _walk(bars, i, stop, a["target"], exit_time)
        if result is None:
            skip((a, "candles are incomplete"))
            continue
        charges = round_trip(entry, result["exit"], qty, "intraday")
        book["trades"].append({"symbol": a["symbol"], "entry_date": start, "entry": entry, "qty": qty,
                               "stop": stop, "charges": charges,
                               "net": (result["exit"] - entry) * qty - charges, **result})
    return books
