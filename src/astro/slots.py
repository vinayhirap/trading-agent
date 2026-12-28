"""NIFTY calls for planetary time windows, learned from history matched with the sky.

A window ends when the sky changes: planetary hour, Rahu Kaal, or the Moon entering a new nakshatra or tithi.

The model is frozen in slots_model.json, so any session after `trained_to` is a genuine forward test."""
import json
import math
from datetime import date, datetime, time, timedelta
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression

from src.astro import engine

MODEL = Path(__file__).with_name("slots_model.json")
OPEN, CLOSE = time(9, 15), time(15, 30)
SHORTEST = timedelta(minutes=10)


def _moon(at: datetime) -> tuple[int, int]:
    """Nakshatra and tithi numbers at an IST moment."""
    p = engine.positions(at - engine.IST)
    moon, sun = p["Moon"]["lon"], p["Sun"]["lon"]
    return int(moon // (360 / 27)), int((moon - sun) % 360 // 12)


def _changes(a: datetime, b: datetime) -> dict:
    """Minute at which the Moon's nakshatra or tithi changes between a and b."""
    out = {}
    first, last = _moon(a), _moon(b)
    for k, what in enumerate(("Moon enters a new nakshatra", "a new tithi begins")):
        if first[k] != last[k]:
            lo, hi = a, b
            while hi - lo > timedelta(minutes=1):
                mid = lo + (hi - lo) / 2
                lo, hi = (mid, hi) if _moon(mid)[k] == first[k] else (lo, mid)
            out[hi.replace(second=0, microsecond=0)] = what
    return out


@lru_cache(maxsize=4096)
def windows(d: date) -> tuple:
    """(start, end, hora lord, in Rahu Kaal, what began it) covering 09:15 to 15:30 IST."""
    h = engine.day_hours(d)
    a, b = datetime.combine(d, OPEN), datetime.combine(d, CLOSE)
    rahu_start, rahu_end = (t.replace(second=0, microsecond=0) for t in h["rahu_kaal"])
    cuts = {x["start"].replace(second=0, microsecond=0): f"{x['lord']} hour begins" for x in h["horas"]}
    cuts.update({rahu_start: "Rahu Kaal begins", rahu_end: "Rahu Kaal ends"})
    cuts.update(_changes(a, b))
    edges, why = [a], ["market opens"]
    for t in sorted(cuts):
        if a + SHORTEST <= t <= b - SHORTEST and t - edges[-1] >= SHORTEST:
            edges.append(t)
            why.append(cuts[t])
    out = []
    for start, end, began in zip(edges, edges[1:] + [b], why):
        middle = start + (end - start) / 2
        lord = next(x["lord"] for x in h["horas"] if x["start"] <= middle < x["end"])
        out.append((start, end, lord, rahu_start <= middle < rahu_end, began))
    return tuple(out)


def scenario(window: tuple) -> dict:
    """What the sky is doing in one window. Uses the date and clock only."""
    start, end, lord, rahu, _ = window
    middle = start + (end - start) / 2
    f = engine.features(start.date(), middle.time())
    sky = engine.positions(middle - engine.IST)[lord]
    found = {"hora": lord, "nakshatra": f["nakshatra"], "tithi": f["tithi"], "moon_sign": f["moon_sign"],
             "weekday": f["weekday"], "rahu_kaal": rahu, "lord_sign": f"{lord} in {engine.SIGNS[int(sky['lon'] // 30)]}",
             "lord_retro": f"{lord} {sky['retro']}", "jupiter": f["moon_jupiter"], "saturn": f["moon_saturn"],
             "mars": f["moon_mars"]}
    part = f"clock{start.hour}"  # the usual time-of-day pattern, so the sky is not credited with it
    return {part: 1, **{f"{k}={v}": 1 for k, v in found.items()}}


def move(bars: pd.DataFrame, window: tuple) -> float | None:
    """Return inside a window, or None when fewer than 70% of its bars are there."""
    start, end = window[0], window[1]
    part = bars.iloc[bars.index.searchsorted(start):bars.index.searchsorted(end)]
    step = 1 if len(bars) < 2 else max((bars.index[1] - bars.index[0]).seconds // 60, 1)
    if len(part) * step < 0.7 * (end - start).seconds / 60:
        return None
    return float(part["close"].iloc[-1] / part["open"].iloc[0] - 1)


def history(minutes: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for d, bars in minutes[minutes.index.dayofweek < 5].groupby(lambda t: t.date()):
        for w in windows(d):
            r = move(bars, w)
            if r is not None:
                rows.append((d, w[0].hour, w[2], w[3], r, r > 0, scenario(w)))
    return pd.DataFrame(rows, columns=["date", "clock", "lord", "rahu", "move", "up", "x"])


def effects(rows: pd.DataFrame) -> list[dict]:
    """NIFTY in each planet's hour and in Rahu Kaal, against the usual move at that time of day."""
    rows = rows.assign(move=rows["move"] - rows.groupby("clock")["move"].transform("mean"))
    groups = [(f"{n} hour", rows[rows["lord"] == n]) for n in engine.CHALDEAN] + [("Rahu Kaal", rows[rows["rahu"]])]
    return [{"what": name, "windows": len(g), "up": round(float(g["up"].mean() * 100), 1),
             "move_bp": round(float(g["move"].mean() * 1e4), 2),
             "t": round(float(g["move"].mean() / g["move"].std() * math.sqrt(len(g))), 2)}
            for name, g in groups if len(g) > 30]


def fit(rows: pd.DataFrame):
    vec = DictVectorizer(sparse=True)
    model = LogisticRegression(C=0.05, max_iter=2000)
    model.fit(vec.fit_transform(rows["x"]), rows["up"].astype(bool))
    return vec, model


def evaluate(rows: pd.DataFrame) -> dict:
    """Each year predicted from earlier years only, against the usual direction at that time of day."""
    years = np.array([d.year for d in rows["date"]])
    got = []
    for year in np.unique(years)[3:]:
        past, now = rows[years < year], rows[years == year]
        vec, model = fit(past)
        p = model.predict_proba(vec.transform(now["x"]))[:, 1]
        usual = now["clock"].map(past.groupby("clock")["up"].mean() > 0.5)
        got.append(pd.DataFrame({"up": now["up"].astype(bool), "p": p, "usual": usual.fillna(True)}))
    t = pd.concat(got)
    right = (t["p"] > 0.5) == t["up"]
    pct = lambda s: round(float(s.mean() * 100), 1)
    return {"calls": len(t), "hit": pct(right), "usual": pct(t["usual"].astype(bool) == t["up"])}


def train(minutes: pd.DataFrame) -> dict:
    rows = history(minutes)
    vec, model = fit(rows)
    return {"trained_from": str(rows["date"].min()), "trained_to": str(rows["date"].max()),
            "test": evaluate(rows), "effects": effects(rows), "intercept": float(model.intercept_[0]),
            "weights": {k: round(float(w), 5) for k, w in zip(vec.feature_names_, model.coef_[0])}}


def load() -> dict | None:
    try:
        return json.loads(MODEL.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def chance_up(model: dict, window: tuple) -> float:
    z = model["intercept"] + sum(model["weights"].get(k, 0.0) for k in scenario(window))
    return 1 / (1 + math.exp(-z))


def calls(model: dict, d: date) -> list[dict]:
    out = []
    for w in windows(d):
        p = chance_up(model, w)
        out.append({"from": w[0].strftime("%H:%M"), "to": w[1].strftime("%H:%M"), "lord": w[2], "rahu": w[3],
                    "began": w[4], "said": "UP" if p > 0.5 else "DOWN", "chance": round(p * 100, 1)})
    return out


def review(model: dict, bars: pd.DataFrame, d: date) -> list[dict]:
    """Each finished window of one session against what NIFTY did inside it. bars: 5-minute open/close."""
    day = bars[bars.index.date == d]
    out = []
    for w, call in zip(windows(d), calls(model, d)):
        r = move(day, w) if len(day) and day.index[-1] + timedelta(minutes=5) >= w[1] else None
        if r is not None:
            out.append({**call, "move": round(r * 100, 2), "right": (call["said"] == "UP") == (r > 0)})
    return out


def forward(model: dict, bars: pd.DataFrame, seen: dict | None = None) -> dict:
    """Score sessions after the training data. bars: 5-minute open/close by IST start. seen keeps older results."""
    hits = dict(seen or {})
    for d, day in bars.groupby(lambda t: t.date()):
        if str(d) <= model["trained_to"]:
            continue
        for w in windows(d):
            r = move(day, w) if day.index[-1] + timedelta(minutes=5) >= w[1] else None
            if r is not None:
                hits.setdefault(w[0].isoformat(), (chance_up(model, w) > 0.5) == (r > 0))
    return {"calls": len(hits), "hit": round(float(np.mean(list(hits.values())) * 100), 1) if hits else None,
            "seen": hits}
