"""API for the My Holdings page."""
import asyncio

from fastapi import APIRouter, Request

from src.portfolio import analysis, history
from src.portfolio.prices import fill_missing
from src.portfolio.groww_api import GrowwError, credentials, fetch_holdings
from src.portfolio.groww_connector import GrowwConnector
from web.safety import SafeJSONResponse

router = APIRouter(prefix="/api/holdings", default_response_class=SafeJSONResponse)
_lock = asyncio.Lock()


def refresh() -> dict:
    connector, note, source = GrowwConnector(), "", "saved"
    if credentials():
        try:
            holdings = fetch_holdings()
            if holdings:
                connector._holdings = holdings
                connector._save()
                source = "groww"
            else:
                note = "Groww returned no holdings; showing the saved list."
        except GrowwError as e:
            note = f"{e} Showing the saved list."
    else:
        note = "Groww keys are not set in .env; showing the saved list."
    if not connector._holdings:
        raise RuntimeError(note or "No holdings found.")
    problems = set()
    before = {r["symbol"]: r.get("sector") for r in (analysis.load() or {}).get("rows", [])
              if r.get("sector") != "Unknown"}
    built = analysis.build(connector._holdings, fill=lambda s, df, days: fill_missing(s, df, days, problems),
                           sectors_before=before)
    if problems:
        note = " ".join(filter(None, [note, "Could not fill missing prices. " + "; ".join(sorted(problems))]))
    report = {**built, "note": note, "source": source,
              "holdings_as_of": connector.saved_at()}
    analysis.save(report)
    return report


def with_history(report: dict | None) -> dict | None:
    """Worked out on every read, so a newly imported file shows at once."""
    trades = history.load()
    if not report or not trades or report.get("version") != analysis.VERSION:
        return report
    return {**report, "history": history.summarise(report["rows"], trades)}


@router.get("")
async def get_report():
    return {"ok": True, "report": with_history(analysis.load())}


@router.post("/history")
async def post_history(request: Request):
    try:
        body = await request.json()
        if body.get("clear"):
            history.clear()
            return {"ok": True, "trades": 0, "report": analysis.load()}
        connector = GrowwConnector()
        count = await asyncio.to_thread(history.import_file, str(body.get("file", "")), str(body.get("name", "")),
                                        lambda name: connector._resolve_symbol(name, name) if name else "")
        return {"ok": True, "trades": count, "report": with_history(analysis.load())}
    except ValueError as e:
        return {"ok": False, "error": str(e)}
    except Exception as e:
        return {"ok": False, "error": f"Import failed ({type(e).__name__})."}


@router.post("/refresh")
async def post_refresh():
    if _lock.locked():
        return {"ok": False, "error": "A refresh is already running."}
    async with _lock:
        try:
            return {"ok": True, "report": with_history(await asyncio.to_thread(refresh))}
        except RuntimeError as e:
            return {"ok": False, "error": str(e)}
        except Exception as e:
            return {"ok": False, "error": f"Refresh failed ({type(e).__name__})."}
