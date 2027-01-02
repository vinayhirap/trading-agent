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
