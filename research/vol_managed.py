"""
Does holding less in turbulent times bring the model's worst fall within 35%? Rule in docs/notes/ml_vol.md.

    python research/vol_managed.py            # uses the cache left by win\\ml.ps1
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.ml import data, engine, strategy  # noqa: E402

TARGET, WINDOW, REVIEW = 0.20, 63, 21
VARIANTS = ("top3", "top3_keep", "top10")
FALL_LIMIT = 35.0


def managed(curve: pd.Series, cost: float) -> pd.Series:
    """The same account, part in cash when its own recent volatility is high. Uses only earlier days."""
    returns = curve.pct_change().fillna(0.0)
    seen = returns.rolling(WINDOW).std().shift(1) * np.sqrt(250)
    wanted = (TARGET / seen).clip(upper=1.0).fillna(1.0).to_numpy()
    held, invested = 1.0, np.empty(len(curve))
    charge = np.zeros(len(curve))
    for i in range(len(curve)):
        if i % REVIEW == 0:
            charge[i] = abs(wanted[i] - held) * cost / 2
            held = wanted[i]
        invested[i] = held
    return pd.Series(np.cumprod(1 + invested * returns.to_numpy() - charge), index=curve.index)


def summary(curves: list[pd.Series]) -> dict:
    """Median start for the return, worst start for the fall, as the model's own tables do."""
    whole = [strategy.stats(c) for c in curves]
    later = [strategy.stats(c[c.index >= strategy.SPLIT]) for c in curves]
    cagr = [x["cagr_pct"] for x in whole]
    return {"cagr": float(np.median(cagr)), "worst_start": min(cagr), "fall": max(x["max_dd_pct"] for x in whole),
            "later": float(np.median([x["cagr_pct"] for x in later]))}


def passes(r: dict, nifty: dict) -> bool:
    return (r["cagr"] > nifty["cagr"] and r["worst_start"] > nifty["cagr"] and r["later"] > nifty["later"]
            and r["fall"] <= FALL_LIMIT)


def main(cache: Path = ROOT / "data" / "ml" / "cache") -> None:
    if not (cache / "base.pkl").exists():
        sys.exit("No cached run. Run win\\ml.ps1 first.")
    _, calendar, closes = pd.read_pickle(cache / "base.pkl")
    extra = pd.concat([pd.read_pickle(cache / f"panel_{p}.pkl")[["date", "symbol", "vol21", "breadth", "in_universe"]]
                       for p in range(engine.STEP)], ignore_index=True)
    extra = extra[extra["in_universe"]].drop_duplicates(["date", "symbol"]).drop(columns="in_universe")
    bench = data.nifty_total_return(data.SNAPSHOT)
    for key, h in engine.HORIZONS.items():
        grids = [pd.read_pickle(cache / f"oos_{key}_{p}.pkl").merge(extra, on=["date", "symbol"])
                 .rename(columns={f"fwd{h}": "fwd", "vol21": "vol"}) for p in range(engine.STEP)]
        market = bench.reindex(calendar, method="ffill")
        market = market[market.index >= min(g["date"].min() for g in grids)].dropna()
        nifty = summary([market])
        print(f"\n{engine.LABELS[key]}   NIFTY {nifty['cagr']:.1f}%/yr, worst fall {nifty['fall']:.1f}%")
        for name in VARIANTS:
            rule = strategy.VARIANTS[name]
            cost = engine.cost_fraction(8000 * 3 * rule.get("weight", 1 / rule["n"]))
            curves = [strategy.simulate(g, h, engine.STEP, rule, cost, closes, calendar, o)
                      for g in grids for o in range(h // engine.STEP)]
            for label, set_ in (("plain", curves), ("managed", [managed(c, cost) for c in curves])):
                r = summary(set_)
                print(f"  {name:<10} {label:<8} {r['cagr']:6.1f}%/yr  from 2020 {r['later']:6.1f}%  worst start "
                      f"{r['worst_start']:6.1f}%  fall {r['fall']:5.1f}%  {'PASS' if passes(r, nifty) else 'fail'}")


if __name__ == "__main__":
    main(*[Path(a) for a in sys.argv[1:2]])
