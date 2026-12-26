"""API for the /astro page."""
import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from fastapi import APIRouter

from src.astro import engine, slots
from src.utils.market_hours import CALENDAR_YEARS, NSE_HOLIDAYS
from web.safety import SafeJSONResponse

REPORT = Path(__file__).resolve().parents[2] / "data" / "astro_report.json"
router = APIRouter(prefix="/api/astro", default_response_class=SafeJSONResponse)


def sessions(now: datetime, n: int = 10) -> list[date]:
    """Today counts until the 15:30 close."""
    d = now.date() + timedelta(days=int((now.hour, now.minute) >= (15, 30)))
    out = []
    while len(out) < n:
        if d.weekday() < 5 and d not in NSE_HOLIDAYS:
            out.append(d)
        d += timedelta(days=1)
    return out


def reading(d: date) -> dict:
    f = engine.features(d)
    s, why = engine.score(f)
    return {"date": d.isoformat(), "weekday": f["weekday"], "direction": engine.direction(s), "score": s,
            "why": why, "nakshatra": f["nakshatra"], "tithi": f["tithi"], "moon_sign": f["moon_sign"],
            "holidays_known": d.year in CALENDAR_YEARS}


@router.get("")
def astro():
    now = datetime.now(timezone.utc).replace(tzinfo=None) + engine.IST
    days = sessions(now)
    hours = engine.day_hours(days[0])
    sky = engine.positions(datetime.combine(days[0], datetime.min.time()).replace(hour=9, minute=15) - engine.IST)
    hm = lambda t: t.strftime("%H:%M")
    try:
        report = json.loads(REPORT.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        report = None
    model = slots.load()
    hourly = model and {"test": model["test"], "effects": model.get("effects", []), "trained_to": model["trained_to"],
                       "days": [{"date": d.isoformat(), "calls": slots.calls(model, d)} for d in days[:5]]}
    return {"ok": True, "hourly": hourly, "forecast": [reading(d) for d in days], "report": report,
            "sky": [{"planet": k, "lon": round(v["lon"], 2), "sign": engine.SIGNS[int(v["lon"] // 30)],
                     "degree": round(v["lon"] % 30, 1), "retro": v["retro"]} for k, v in sky.items()],
            "rahu_kaal": [hm(t) for t in hours["rahu_kaal"]],
            "horas": [{"from": hm(h["start"]), "to": hm(h["end"]), "lord": h["lord"]} for h in hours["horas"]]}
