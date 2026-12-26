"""Planet-position machine learning, the approach public astro-trading repos use.
Models and settings were fixed before the first run. Do not tune them on these results."""
from datetime import datetime, time
from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from src.astro import engine

FAKE_PERIODS = [365.0, 29.0, 101.0, 263.0, 733.0, 3911.0, 9973.0, 6007.0]  # days; no real planet


def _expand(angles: np.ndarray) -> np.ndarray:
    """Each body's angle and the angle between every pair, as sine and cosine."""
    a = [angles[:, i] for i in range(angles.shape[1])]
    a += [x - y for x, y in combinations(a, 2)]
    return np.column_stack([f(np.radians(x)) for x in a for f in (np.sin, np.cos)])


def real_sky(days: pd.DatetimeIndex) -> np.ndarray:
    names = ["Sun", "Moon", "Mercury", "Venus", "Mars", "Jupiter", "Saturn", "Rahu"]
    rows = [engine.positions(datetime.combine(d.date(), time(9, 15)) - engine.IST) for d in days]
    lon = np.array([[r[n]["lon"] for n in names] for r in rows])
    retro = np.array([[r[n]["retro"] for n in names[2:7]] for r in rows], float)
    return np.column_stack([_expand(lon), retro])


def fake_sky(days: pd.DatetimeIndex) -> np.ndarray:
    t = np.array([(d - pd.Timestamp("2000-01-01")).days for d in days], float)
    return _expand(np.column_stack([t / p * 360 for p in FAKE_PERIODS]))


def models() -> dict:
    return {"logistic": LogisticRegression(C=0.01, max_iter=2000),
            "forest": RandomForestClassifier(300, min_samples_leaf=5, random_state=7, n_jobs=-1)}


def random_split(model, x: np.ndarray, up: np.ndarray) -> float:
    """The flawed test: days before and after each test day are in the training set."""
    order = np.random.default_rng(7).permutation(len(up))
    cut = int(len(up) * 0.7)
    model.fit(x[order[:cut]], up[order[:cut]])
    return float((model.predict(x[order[cut:]]) == up[order[cut:]]).mean() * 100)


def walk_forward(model, x: np.ndarray, up: np.ndarray, years: np.ndarray) -> tuple[float, float, int]:
    """Train on everything before a year, predict that year. Returns hit, always-up hit, days."""
    hits, ups = [], []
    for year in np.unique(years)[4:]:
        past, now = years < year, years == year
        model.fit(x[past], up[past])
        hits.append(model.predict(x[now]) == up[now])
        ups.append(up[now])
    got, base = np.concatenate(hits), np.concatenate(ups)
    return float(got.mean() * 100), float(base.mean() * 100), len(got)


def run(bars: pd.DataFrame) -> list[dict]:
    ret = bars["close"].pct_change().dropna()
    up, years = (ret > 0).to_numpy(), ret.index.year.to_numpy()
    out = []
    for sky, build in (("real planets", real_sky), ("made-up planets", fake_sky)):
        x = build(ret.index)
        for name, model in models().items():
            hit, base, days = walk_forward(model, x, up, years)
            out.append({"sky": sky, "model": name, "random_split": round(random_split(model, x, up), 2),
                        "walk_forward": round(hit, 2), "always_up": round(base, 2), "days": days})
    return out
