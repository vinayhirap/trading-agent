"""API for the /analytics page. Read-only."""
from fastapi import APIRouter

from src.analytics import report
from src.execution.paper_broker import PaperBroker
from web.safety import SafeJSONResponse

router = APIRouter(prefix="/api/analytics", default_response_class=SafeJSONResponse)


def _answer(fn, *args) -> dict:
    try:
        return {"ok": True, **fn(*args)}
    except report.NoData as e:
        return {"ok": False, "error": str(e)}


@router.get("/share")
def share(symbol: str = ""):
    return _answer(report.share, symbol)


@router.get("/correlation")
def correlation(symbols: str = ""):
    return _answer(report.correlation, symbols.split(","))


@router.get("/rotation")
def rotation():
    return _answer(report.relative_rotation)


@router.get("/paper")
def paper():
    return _answer(report.paper, PaperBroker.LOG_PATH)


@router.get("/heatmap")
def heatmap():
    return _answer(report.heatmap)


@router.get("/screener")
def screener():
    return _answer(report.screener)


@router.get("/live-flow")
def live_flow_quotes():
    from src.analytics import live_flow
    try:
        symbols = [r["symbol"] for r in report.heatmap(top=150)["rows"]]
        return {"ok": True, **live_flow.snapshot(symbols)}
    except Exception as e:      # the type only: a login error's text can quote credentials
        return {"ok": False, "error": f"Live flow is not available ({type(e).__name__}). "
                                      "Check the NSE store and the ANGEL_ lines in .env."}
