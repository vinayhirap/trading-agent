"""Sidereal (Lahiri, approximate) sky for NSE trading days. Uses only the date, never prices."""
import math
from datetime import date, datetime, time, timedelta

import ephem

IST = timedelta(hours=5, minutes=30)
MUMBAI = ("19.0760", "72.8777")
SIGNS = "Mesha Vrishabha Mithuna Karka Simha Kanya Tula Vrischika Dhanu Makara Kumbha Meena".split()
NAKSHATRAS = ("Ashwini,Bharani,Krittika,Rohini,Mrigashira,Ardra,Punarvasu,Pushya,Ashlesha,Magha,"
              "Purva Phalguni,Uttara Phalguni,Hasta,Chitra,Swati,Vishakha,Anuradha,Jyeshtha,Mula,"
              "Purva Ashadha,Uttara Ashadha,Shravana,Dhanishta,Shatabhisha,Purva Bhadrapada,"
              "Uttara Bhadrapada,Revati").split(",")
GOOD_NAK = {0, 3, 4, 7, 11, 12, 13, 16, 20, 25, 26}
HARSH_NAK = {1, 5, 8, 9, 10, 17, 18, 19, 24}
BODIES = {"Sun": ephem.Sun, "Moon": ephem.Moon, "Mars": ephem.Mars, "Mercury": ephem.Mercury,
          "Jupiter": ephem.Jupiter, "Venus": ephem.Venus, "Saturn": ephem.Saturn}
CHALDEAN = ["Sun", "Venus", "Mercury", "Moon", "Saturn", "Jupiter", "Mars"]
DAY_LORD = ["Moon", "Mars", "Mercury", "Jupiter", "Venus", "Saturn", "Sun"]  # Monday first
RAHU_PART = [1, 6, 4, 5, 3, 2, 7]  # zero-based eighth of the day, Monday first
ASPECTS = {"conjunction": 0, "sextile": 60, "square": 90, "trine": 120, "opposition": 180}


def _ayanamsa(utc: datetime) -> float:
    return 23.85306 + 0.013970 * (utc - datetime(2000, 1, 1, 12)).days / 365.25


def _tropical(body, utc):
    b = body()
    b.compute(utc)
    return math.degrees(ephem.Ecliptic(b, epoch=utc).lon)


def positions(utc: datetime) -> dict:
    out = {}
    for name, body in BODIES.items():
        lon = _tropical(body, utc)
        step = (_tropical(body, utc + timedelta(days=1)) - lon + 180) % 360 - 180
        out[name] = {"lon": (lon - _ayanamsa(utc)) % 360, "retro": step < 0}
    t = (utc - datetime(2000, 1, 1, 12)).days / 36525
    rahu = (125.04452 - 1934.136261 * t - _ayanamsa(utc)) % 360
    out["Rahu"] = {"lon": rahu, "retro": True}
    out["Ketu"] = {"lon": (rahu + 180) % 360, "retro": True}
    return out


def aspect(a: float, b: float, orb: float = 6.0) -> str | None:
    gap = abs((a - b + 180) % 360 - 180)
    return next((n for n, deg in ASPECTS.items() if abs(gap - deg) <= orb), None)


def features(day: date, at: time = time(9, 15)) -> dict:
    """The sky on a day at an IST clock time, the 09:15 open unless told otherwise."""
    p = positions(datetime.combine(day, at) - IST)
    moon, sun = p["Moon"]["lon"], p["Sun"]["lon"]
    f = {"weekday": day.strftime("%A"), "tithi": int((moon - sun) % 360 // 12) + 1,
         "nakshatra": NAKSHATRAS[int(moon // (360 / 27))], "moon_sign": SIGNS[int(moon // 30)],
         "sun_sign": SIGNS[int(sun // 30)]}
    for n in ("Mercury", "Venus", "Mars", "Jupiter", "Saturn"):
        f[f"{n.lower()}_retro"] = p[n]["retro"]
    for n in ("Sun", "Mars", "Jupiter", "Saturn", "Venus", "Rahu"):
        f[f"moon_{n.lower()}"] = aspect(moon, p[n]["lon"])
    for a, b in (("Sun", "Saturn"), ("Sun", "Jupiter"), ("Mars", "Saturn"), ("Jupiter", "Saturn")):
        f[f"{a.lower()}_{b.lower()}"] = aspect(p[a]["lon"], p[b]["lon"])
    return f


def score(f: dict) -> tuple[float, list[str]]:
    """Traditional rules, written down before any test against prices. Not tuned."""
    s, why = 0.0, []

    def add(x, text):
        nonlocal s
        s += x
        why.append(f"{x:+g} {text}")

    nak = NAKSHATRAS.index(f["nakshatra"])
    if nak in GOOD_NAK:
        add(1, f"Moon in {f['nakshatra']}, a gentle or swift star")
    if nak in HARSH_NAK:
        add(-1, f"Moon in {f['nakshatra']}, a harsh or fierce star")
    t = f["tithi"]
    add(0.5 if t <= 15 else -0.5, "waxing Moon" if t <= 15 else "waning Moon")
    if t in (4, 9, 14, 19, 24, 29, 30):
        add(-1, "empty (rikta) or new-moon tithi")
    if f["weekday"] in ("Wednesday", "Thursday", "Friday"):
        add(0.5, f"{f['weekday']} has a benefic lord")
    if f["weekday"] in ("Tuesday", "Saturday"):
        add(-0.5, f"{f['weekday']} has a malefic lord")
    if f["moon_jupiter"] in ("conjunction", "trine", "sextile"):
        add(1, f"Moon {f['moon_jupiter']} Jupiter")
    for n in ("saturn", "mars", "rahu"):
        if f[f"moon_{n}"] in ("conjunction", "square", "opposition"):
            add(-1, f"Moon {f[f'moon_{n}']} {n.title()}")
    if f["mercury_retro"]:
        add(-1, "Mercury retrograde")
    return s, why


def direction(s: float) -> str:
    return "UP" if s > 0 else "DOWN" if s < 0 else "NEUTRAL"


def day_hours(day: date) -> dict:
    """Sunrise, Rahu Kaal and planetary hours in IST for Mumbai."""
    obs = ephem.Observer()
    obs.lat, obs.lon = MUMBAI
    obs.date = datetime.combine(day, time(0, 0)) - IST
    rise = obs.next_rising(ephem.Sun()).datetime() + IST
    sett = obs.next_setting(ephem.Sun()).datetime() + IST
    eighth, hour = (sett - rise) / 8, (sett - rise) / 12
    start = rise + eighth * RAHU_PART[day.weekday()]
    first = CHALDEAN.index(DAY_LORD[day.weekday()])
    horas = [{"start": rise + hour * i, "end": rise + hour * (i + 1), "lord": CHALDEAN[(first + i) % 7]}
             for i in range(12)]
    return {"sunrise": rise, "rahu_kaal": (start, start + eighth), "horas": horas}
