"""API for the dashboard's "TradingView test" page. Reads saved files; the two buttons only download."""
import asyncio

from fastapi import APIRouter

from src.integrations import alerts as store
from src.integrations import angel_account, benchmark, forward, intraday, surveillance
from web.safety import SafeJSONResponse

router = APIRouter(prefix="/api/bridge", default_response_class=SafeJSONResponse)
_lock = asyncio.Lock()


def snapshot(data_dir=store.DATA_DIR, nse_dir=forward.NSE_DIR, limits=None) -> dict:
    limits = limits or forward.limits_from_settings()
    rows = [r for r in store.read_alerts(data_dir) if r["strategy"] != "bridge_test"]
    books, as_of = forward.all_books(rows, limits, nse_dir, data_dir)
    market = benchmark.load(data_dir)
    strategies = [{"name": name, **forward.summary(book, limits.capital, market),
                   "trades": [{"symbol": t["symbol"], "qty": t["qty"], "entry": round(float(t["entry"]), 2),
                               "date": t["entry_date"].strftime("%d %b"), "why": t["why"],
                               "net": round(float(t["net"]), 2)} for t in book["trades"][-20:]],
                   "skips": sorted({r for _, r in book["skipped"]})}
                  for name, book in sorted(books.items())]
    recent = [{"when": r["day"], "strategy": r["strategy"], "symbol": r["symbol"], "action": r["action"],
               "price": r["price"], "stop": r["stop"],
               "notes": (r.get("surveillance") or {}).get("reject", []) + (r.get("surveillance") or {}).get("warn", [])}
              for r in rows[-15:][::-1]]
    saved = surveillance.load(data_dir)
    lists = [{"name": label, "day": saved.get(key, {}).get("day"), "count": len(saved.get(key, {}).get("items", []))}
             for key, label in surveillance.LABELS.items()]
    return {"strategies": strategies, "alerts": recent, "lists": lists,
            "prices_to": str(as_of.date()) if as_of is not None else None,
            "account": angel_account.load(data_dir)}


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
