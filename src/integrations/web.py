"""API for the dashboard's "TradingView test" page. Reads saved files; the two buttons only download."""
import asyncio
from datetime import date, datetime

from fastapi import APIRouter

from src.integrations import alerts as store
from src.integrations import angel_account, benchmark, forward, intraday, surveillance
from web.safety import SafeJSONResponse

router = APIRouter(prefix="/api/bridge", default_response_class=SafeJSONResponse)
_lock = asyncio.Lock()


def snapshot(data_dir=store.DATA_DIR, nse_dir=forward.NSE_DIR, limits=None) -> dict:
    limits = limits or forward.limits_from_settings()
    everything = store.read_alerts(data_dir)
    rows = [r for r in everything if r["strategy"] != "bridge_test"]
    today = datetime.now(store.IST).date()
    books, as_of = forward.all_books(rows, limits, nse_dir, data_dir)
    market = benchmark.load(data_dir)
    strategies = [{"name": name, **forward.summary(book, limits.capital, market),
                   "trades": [{"symbol": t["symbol"], "qty": t["qty"], "entry": round(float(t["entry"]), 2),
                               "date": t["entry_date"].strftime("%d %b"), "why": t["why"],
                               "net": round(float(t["net"]), 2)} for t in book["trades"][-20:]],
                   "skips": sorted({r for _, r in book["skipped"]})}
                  for name, book in sorted(books.items())]
    recent = [{"when": _time(r["received"]), "strategy": r["strategy"], "symbol": r["symbol"], "action": r["action"],
               "price": r["price"], "stop": r["stop"],
               "notes": (r.get("surveillance") or {}).get("reject", []) + (r.get("surveillance") or {}).get("warn", [])}
              for r in rows[-15:][::-1]]
    saved = surveillance.load(data_dir)
    lists = [{"name": label, "day": saved.get(key, {}).get("day"), "count": len(saved.get(key, {}).get("items", []))}
             for key, label in surveillance.LABELS.items()]
    for row in lists:
        row["stale"] = _age(row["day"], today) > surveillance.MAX_AGE_DAYS
    account = angel_account.load(data_dir)
    if not (isinstance(account, dict) and {"fetched", "cash", "open_positions", "holdings"} <= account.keys()):
        account = None
    else:
        account["stale"] = _age(account["fetched"], today) > 1
    return {"strategies": strategies, "alerts": recent, "lists": lists,
            "prices_to": str(as_of.date()) if as_of is not None else None,
            "prices_stale": as_of is not None and _age(str(as_of.date()), today) > 4,
            "last_received": _time(rows[-1]["received"]) if rows else None,
            "last_test": next((_time(r["received"]) for r in reversed(everything)
                               if r["strategy"] == "bridge_test"), None),
            "refused": [{"when": _time(r.get("when")), "reason": str(r.get("reason", ""))}
                        for r in store.read_refused(data_dir)[-5:][::-1]],
            "account": account}


def _age(text, today: date) -> int:
    """Days old; something unreadable or missing counts as very old."""
    try:
        return (today - date.fromisoformat(str(text)[:10])).days
    except ValueError:
        return 10**6


def _time(text) -> str:
    try:
        return f"{datetime.fromisoformat(str(text)).astimezone(store.IST):%d %b %H:%M}"
    except ValueError:
        return "unknown"


@router.get("")
async def get_state():
    try:
        return {"ok": True, **await asyncio.to_thread(snapshot)}
    except Exception as e:
        return {"ok": False, "error": f"Could not read the saved files ({type(e).__name__})."}


async def _job(work):
    if _lock.locked():
        return {"ok": False, "error": "A download is already running."}
    async with _lock:
        try:
            return {"ok": True, "result": await asyncio.to_thread(work)}
        except angel_account.AccountError as e:
            return {"ok": False, "error": str(e)}
        except Exception as e:
            return {"ok": False, "error": f"Failed ({type(e).__name__})."}


@router.post("/lists")
async def post_lists():
    return await _job(surveillance.refresh)


@router.post("/account")
async def post_account():
    return await _job(lambda: angel_account.sync()["fetched"])


@router.post("/candles")
async def post_candles():
    return await _job(lambda: intraday.fetch_missing(store.read_alerts()))
