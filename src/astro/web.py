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


TITHIS = ("Pratipada Dwitiya Tritiya Chaturthi Panchami Shashthi Saptami Ashtami Navami Dashami Ekadashi "
          "Dwadashi Trayodashi Chaturdashi").split()


def tithi_name(n: int) -> str:
    """1 to 30, counted from the new moon."""
    if n in (15, 30):
        return "Purnima (full moon)" if n == 15 else "Amavasya (new moon)"
    return f"{'Shukla' if n < 15 else 'Krishna'} {TITHIS[(n - 1) % 15]}"


def panchang(d: date, hours: dict) -> dict:
    """The day's almanac values for Mumbai, with any change during market hours."""
    f = engine.features(d)
    changes = slots._changes(datetime.combine(d, slots.OPEN), datetime.combine(d, slots.CLOSE))
    return {"tithi": tithi_name(f["tithi"]), "nakshatra": f["nakshatra"], "moon_sign": f["moon_sign"],
            "sunrise": hours["sunrise"].strftime("%H:%M"), "sunset": hours["horas"][-1]["end"].strftime("%H:%M"),
            "changes": [f"{what} at {t:%H:%M}" for t, what in sorted(changes.items())]}


def last_finished(now: datetime) -> date:
    """The latest session whose 16:00 update should have run."""
    d = now.date() - timedelta(days=int((now.hour, now.minute) < (16, 30)))
    while d.weekday() >= 5 or d in NSE_HOLIDAYS:
        d -= timedelta(days=1)
    return d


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
    asof = ((report or {}).get("outlook") or {}).get("asof")
    due = last_finished(now).isoformat()
    model = slots.load()
    hourly = model and {"test": model["test"], "effects": model.get("effects", []), "trained_to": model["trained_to"],
                       "days": [{"date": d.isoformat(), "calls": slots.calls(model, d)} for d in days[:5]]}
    return {"ok": True, "hourly": hourly, "stale": bool(asof and asof < due), "due": due,
            "panchang": panchang(days[0], hours), "forecast": [reading(d) for d in days], "report": report,
            "sky": [{"planet": k, "lon": round(v["lon"], 2), "sign": engine.SIGNS[int(v["lon"] // 30)],
                     "degree": round(v["lon"] % 30, 1), "retro": v["retro"]} for k, v in sky.items()],
            "rahu_kaal": [hm(t) for t in hours["rahu_kaal"]],
            "horas": [{"from": hm(h["start"]), "to": hm(h["end"]), "lord": h["lord"]} for h in hours["horas"]]}
