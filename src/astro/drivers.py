"""Does overnight US trading predict NIFTY? Inputs and model fixed before the first run.

A US session dated D ends about 02:00 IST on D+1, so for NIFTY day d only US sessions dated before d are used."""
from datetime import datetime, time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from src.astro.outlook import next_sessions
from src.risk.costs import leg_charges

US = ["^GSPC", "^IXIC", "^VIX"]


def features(days: pd.DatetimeIndex, us: pd.DataFrame, known_before: pd.DatetimeIndex) -> np.ndarray:
    """Latest US daily changes (percent) from sessions dated strictly before known_before."""
    change = us[US].dropna().pct_change().dropna() * 100
    at = change.index.searchsorted(known_before, side="left") - 1
    x = change.to_numpy()[np.maximum(at, 0)].astype(float)
    x[at < 0] = 0
    return x


def walk_forward(x: np.ndarray, up: np.ndarray, years: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Each year is predicted by a model trained only on earlier years."""
    said, tested = np.zeros(len(up), bool), np.zeros(len(up), bool)
    for year in np.unique(years)[4:]:
        past, now = years < year, years == year
        said[now] = LogisticRegression(max_iter=1000).fit(x[past], up[past]).predict(x[now])
        tested |= now
    return said, tested


def run(bars: pd.DataFrame, us: pd.DataFrame, log: list | None = None, now: datetime | None = None) -> dict:
    prev = bars["close"].shift()
    days, years = bars.index[1:], bars.index[1:].year.to_numpy()
    moves = {"gap": (bars["open"] / prev - 1)[1:], "day": (bars["close"] / bars["open"] - 1)[1:],
             "full": (bars["close"] / prev - 1)[1:]}
    morning = features(days, us, days)                  # known at 08:00 on the day
    evening = features(days, us, bars.index[:-1])       # known at the previous 15:30 close
    cost = sum(leg_charges(25_000, 1, s, "intraday")["total"] for s in ("BUY", "SELL")) / 25_000 + 0.001
    out = {"rows": []}
    for name, key, x in (("Opening gap, called at 08:00", "gap", morning),
                         ("Open to close, called at 08:00", "day", morning),
                         ("Close to close, called at the earlier close", "full", evening)):
        move = moves[key].to_numpy()
        up = move > 0
        said, t = walk_forward(x, up, years)
        row = {"what": name, "days": int(t.sum()), "hit": round(float((said[t] == up[t]).mean() * 100), 1),
               "always_up": round(float(up[t].mean() * 100), 1), "net_a_year": None}
        if key == "day":  # the only one that can be bought and sold inside the call
            net = np.where(said[t], move[t] - cost, 0)
            row["net_a_year"] = round(float((np.prod(1 + net) ** (252 / len(net)) - 1) * 100), 2)
        out["rows"].append(row)

    log = list(log or [])
    day = next_sessions(bars.index[-1].date(), 1)[0]
    if now and datetime.combine(day, time(3, 0)) <= now < datetime.combine(day, time(9, 15)) \
            and not any(x["date"] == str(day) for x in log):
        model = LogisticRegression(max_iter=1000).fit(morning, (moves["gap"] > 0).to_numpy())
        today = features(pd.DatetimeIndex([day]), us, pd.DatetimeIndex([day]))
        p = float(model.predict_proba(today)[0, 1])
        log.append({"date": str(day), "said": "UP" if p > 0.5 else "DOWN", "gap": None,
                    "sure": round(max(p, 1 - p) * 100)})
    opens = {str(d.date()): float(g) for d, g in moves["gap"].items()}
    for entry in log:
        if entry["gap"] is None and entry["date"] in opens:
            entry["gap"] = round(opens[entry["date"]] * 100, 2)
    out["log"] = log
    return out
