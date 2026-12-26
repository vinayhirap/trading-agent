"""Hour-by-hour NIFTY calls learned from history matched with the sky. Model and inputs fixed before testing.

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
STARTS = [time(h, 15) for h in range(9, 15)]
NAMES = ["09:15-10:15", "10:15-11:15", "11:15-12:15", "12:15-13:15", "13:15-14:15", "14:15-15:30"]


@lru_cache(maxsize=None)
def _day(d: date):
    return engine.features(d), engine.day_hours(d)


def scenario(d: date, i: int) -> dict:
    """What the sky is doing in one hour. Uses the date and clock only."""
    f, h = _day(d)
    middle = datetime.combine(d, STARTS[i]) + timedelta(minutes=30)
    hora = next(x["lord"] for x in h["horas"] if x["start"] <= middle < x["end"])
    start, end = h["rahu_kaal"]
    found = {"hora": hora, "nakshatra": f["nakshatra"], "tithi": f["tithi"], "moon_sign": f["moon_sign"],
             "weekday": f["weekday"], "rahu_kaal": start <= middle < end,
             "jupiter": f["moon_jupiter"], "saturn": f["moon_saturn"], "mars": f["moon_mars"]}
    return {NAMES[i]: 1, **{f"{NAMES[i]}|{k}={v}": 1 for k, v in found.items()}}


def history(minutes: pd.DataFrame) -> pd.DataFrame:
    """One row per hour of each past weekday session: did it close above its open?"""
    rows = []
    for d, bars in minutes[minutes.index.dayofweek < 5].groupby(lambda t: t.date()):
        for i, start in enumerate(STARTS):
            a = datetime.combine(d, start)
            b = datetime.combine(d, STARTS[i + 1] if i < 5 else time(15, 30))
            part = bars[(bars.index >= a) & (bars.index < b)]
            if len(part) >= 45:
                rows.append((d, i, part["close"].iloc[-1] > part["open"].iloc[0], scenario(d, i)))
    return pd.DataFrame(rows, columns=["date", "slot", "up", "x"])


def fit(rows: pd.DataFrame):
    vec = DictVectorizer(sparse=True)
    model = LogisticRegression(C=0.05, max_iter=2000)
    model.fit(vec.fit_transform(rows["x"]), rows["up"].astype(bool))
    return vec, model


def evaluate(rows: pd.DataFrame) -> dict:
    """Each year predicted from earlier years only, against the usual direction of that hour."""
    years = np.array([d.year for d in rows["date"]])
    got = []
    for year in np.unique(years)[3:]:
        past, now = rows[years < year], rows[years == year]
        vec, model = fit(past)
        p = model.predict_proba(vec.transform(now["x"]))[:, 1]
        usual = now["slot"].map(past.groupby("slot")["up"].mean() > 0.5)
        got.append(pd.DataFrame({"slot": now["slot"], "up": now["up"].astype(bool), "p": p, "usual": usual}))
    t = pd.concat(got)
    right = (t["p"] > 0.5) == t["up"]
    base = t["usual"].astype(bool) == t["up"]
    sure = (t["p"] - 0.5).abs() >= 0.05
    pct = lambda s: round(float(s.mean() * 100), 1) if len(s) else None
    return {"calls": len(t), "hit": pct(right), "usual": pct(base), "sure_calls": int(sure.sum()),
            "sure_hit": pct(right[sure]),
            "slots": {NAMES[i]: {"hit": pct(right[t["slot"] == i]), "usual": pct(base[t["slot"] == i])}
                      for i in range(6)}}


def train(minutes: pd.DataFrame) -> dict:
    rows = history(minutes)
    vec, model = fit(rows)
    return {"trained_from": str(rows["date"].min()), "trained_to": str(rows["date"].max()),
            "test": evaluate(rows), "intercept": float(model.intercept_[0]),
            "weights": {k: round(float(w), 5) for k, w in zip(vec.feature_names_, model.coef_[0])}}


def load() -> dict | None:
    try:
        return json.loads(MODEL.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def chance_up(model: dict, d: date, i: int) -> float:
    z = model["intercept"] + sum(model["weights"].get(k, 0.0) for k in scenario(d, i))
    return 1 / (1 + math.exp(-z))


def calls(model: dict, d: date) -> list[dict]:
    out = []
    for i, name in enumerate(NAMES):
        p = chance_up(model, d, i)
        out.append({"slot": name, "said": "UP" if p > 0.5 else "DOWN", "chance": round(max(p, 1 - p) * 100)})
    return out


def forward(model: dict, hourly: pd.DataFrame) -> dict:
    """Score sessions after the training data. hourly: open/close indexed by IST bar start."""
    hits = []
    for t, bar in hourly.iterrows():
        d = t.date()
        if t.time() in STARTS and str(d) > model["trained_to"]:
            hits.append((chance_up(model, d, STARTS.index(t.time())) > 0.5) == (bar["close"] > bar["open"]))
    return {"calls": len(hits), "hit": round(float(np.mean(hits) * 100), 1) if hits else None}
