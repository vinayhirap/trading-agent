"""Does the sky predict NIFTY direction? Costs included, out-of-sample from SPLIT."""
import numpy as np
import pandas as pd

from src.astro import engine
from src.risk.costs import leg_charges

SPLIT = "2023-01-01"
NOTIONAL = 25_000
SLIPPAGE = 0.0005


def side_cost(side: str) -> float:
    return leg_charges(NOTIONAL, 1, side, "delivery")["total"] / NOTIONAL + SLIPPAGE


def build(bars: pd.DataFrame) -> pd.DataFrame:
    """bars: daily open/close indexed by date."""
    rows = [engine.features(d.date()) for d in bars.index]
    df = pd.DataFrame(rows, index=bars.index)
    df["score"] = [engine.score(r)[0] for r in rows]
    df["ret"] = bars["close"].pct_change()
    df["intraday"] = bars["close"] / bars["open"] - 1
    return df.dropna(subset=["ret"])


def long_flat(ret: np.ndarray, hold: np.ndarray) -> dict:
    change = np.diff(np.r_[0, hold.astype(int), 0])
    cost = np.where(change[:-1] == 1, side_cost("BUY"), 0) + np.where(change[:-1] == -1, side_cost("SELL"), 0)
    if change[-1] == -1:
        cost[-1] += side_cost("SELL")
    equity = np.cumprod((1 + ret * hold) * (1 - cost))
    peak = np.maximum.accumulate(np.r_[1, equity])[1:]
    return {"cagr": round((equity[-1] ** (252 / len(ret)) - 1) * 100, 2),
            "max_dd": round((equity / peak - 1).min() * 100, 2),
            "trades": int((change == 1).sum())}


def hit_rate(signal: np.ndarray, ret: np.ndarray) -> tuple[float, int]:
    used = signal != 0
    n = int(used.sum())
    return (float((np.sign(ret[used]) == signal[used]).mean() * 100) if n else 0.0), n


def evaluate(signal: np.ndarray, ret: np.ndarray, seed: int = 7) -> dict:
    """p_value: share of random time shifts of the same signal that score at least as well."""
    rate, n = hit_rate(signal, ret)
    shifts = np.random.default_rng(seed).integers(20, len(ret) - 20, 2000)
    beat = sum(hit_rate(np.roll(signal, k), ret)[0] >= rate for k in shifts)
    return {"hit": round(rate, 2), "days": n, "p_value": round((beat + 1) / (len(shifts) + 1), 4),
            "long_flat": long_flat(ret, signal > 0)}


def mined_rules(train: pd.DataFrame, test: pd.DataFrame) -> dict:
    """Pick every single-factor rule with |t| > 2 in the old data, then recheck it on new data."""
    cols = [c for c in train.columns if c not in ("score", "ret", "intraday")]
    base, base_test = train["ret"].mean(), test["ret"].mean()
    tried, picked = 0, []
    for c in cols:
        for value, g in train.groupby(c)["ret"]:
            if len(g) < 30:
                continue
            tried += 1
            t = (g.mean() - base) / (g.std() / np.sqrt(len(g)))
            if abs(t) > 2:
                new = test.loc[test[c] == value, "ret"]
                held = bool(len(new) and np.sign(new.mean() - base_test) == np.sign(t))
                picked.append({"rule": f"{c} = {value}", "t_train": round(float(t), 2),
                               "days_test": int(len(new)), "held": held})
    return {"tried": tried, "expected_by_chance": round(tried * 0.046, 1), "picked": len(picked),
            "held": sum(p["held"] for p in picked),
            "rules": sorted(picked, key=lambda p: -abs(p["t_train"]))[:12]}


def run(bars: pd.DataFrame) -> dict:
    df = build(bars)
    train, test = df[df.index < SPLIT], df[df.index >= SPLIT]
    if len(train) < 250 or len(test) < 250:
        raise ValueError("need at least 250 days on each side of " + SPLIT)
    out = {"from": str(df.index[0].date()), "to": str(df.index[-1].date()), "split": SPLIT, "periods": {}}
    for name, part in (("old", train), ("new", test)):
        ret = part["ret"].to_numpy()
        out["periods"][name] = {
            "days": len(part), "up_days": round(float((ret > 0).mean() * 100), 2),
            "buy_hold": long_flat(ret, np.ones(len(ret), bool)),
            "rules": evaluate(np.sign(part["score"].to_numpy()), ret)}
    out["mined"] = mined_rules(train, test)
    new, hold = out["periods"]["new"], out["periods"]["new"]["buy_hold"]
    out["passed"] = bool(new["rules"]["p_value"] < 0.05
                         and new["rules"]["long_flat"]["cagr"] > hold["cagr"])
    return out


def intraday_windows(minutes: pd.DataFrame) -> dict:
    """Return inside Rahu Kaal and each hora lord's hour, 1-minute bars indexed by IST time."""
    got: dict[str, list] = {}
    for day, bars in minutes.groupby(minutes.index.date):
        h = engine.day_hours(day)
        windows = [("Rahu Kaal", *h["rahu_kaal"])] + [(f"{x['lord']} hora", x["start"], x["end"]) for x in h["horas"]]
        for name, a, b in windows:
            seg = bars[(bars.index >= a) & (bars.index < b)]
            if len(seg) >= 30:
                got.setdefault(name, []).append(seg["close"].iloc[-1] / seg["open"].iloc[0] - 1)
    return {k: {"windows": len(v), "up": round(float(np.mean(np.array(v) > 0) * 100), 1),
                "mean_bp": round(float(np.mean(v) * 1e4), 2),
                "t": round(float(np.mean(v) / np.std(v, ddof=1) * np.sqrt(len(v))), 2)}
            for k, v in sorted(got.items())}
