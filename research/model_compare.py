"""
Do other model families rank NSE shares better than the current LightGBM?

Rule fixed before running (27 Dec 2026): each model is tried once with the settings below, on the same
features and yearly walk-forward. The winner per horizon is the one with the highest mean rank IC on
2012-2019. 2020 onward is then reported for it, whatever it shows.

    python research/model_compare.py            # run again until it prints the table; finished steps are kept
"""
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.ml import data, engine, strategy  # noqa: E402

SPLIT = pd.Timestamp("2020-01-01")
CACHE = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "data" / "ml" / "cache")


class LambdaRank:
    """Learning-to-rank: optimises the order within each date."""
    def __init__(self, dates):
        self.dates = dates

    def fit(self, X, y):
        d = self.dates.loc[X.index].to_numpy()
        order = np.argsort(d, kind="stable")
        _, group = np.unique(d[order], return_counts=True)
        self.model = lgb.LGBMRanker(n_estimators=150, num_leaves=15, learning_rate=0.03, min_child_samples=1000,
                                    reg_lambda=10.0, random_state=42, verbosity=-1)
        self.model.fit(X.iloc[order], (y.to_numpy()[order] * 9.999).astype(int), group=group)
        return self

    def predict(self, X):
        return self.model.predict(X)


class Neural:
    def fit(self, X, y):
        take = np.random.default_rng(42).choice(len(X), min(len(X), 80_000), replace=False)
        self.model = make_pipeline(SimpleImputer(), StandardScaler(),
                                   MLPRegressor(hidden_layer_sizes=(32, 16), alpha=1.0, batch_size=2048, max_iter=25, random_state=42))
        self.model.fit(X.iloc[take], y.iloc[take])
        return self

    def predict(self, X):
        return self.model.predict(X)


def walk_forward(panel, calendar, h, factory, folder: Path):
    """engine.walk_forward, saving each year so a stopped run carries on."""
    folder.mkdir(parents=True, exist_ok=True)
    y = engine.target(panel, h)
    pos = calendar.searchsorted(panel["date"])
    end = calendar.to_numpy()[np.minimum(pos + h, len(calendar) - 1)]
    parts = []
    for year in range(2012, calendar[-1].year + 1):
        path = folder / f"{year}.pkl"
        train = y.notna().to_numpy() & (end < np.datetime64(f"{year}-01-01")) & (pos + h < len(calendar))
        test = (panel["date"].dt.year == year) & panel["in_universe"]
        if train.sum() < 5000 or not test.any():
            continue
        if not path.exists():
            model = factory().fit(panel.loc[train, engine.FEATURES], y[train])
            panel.loc[test, ["date", "symbol", f"fwd{h}", "mom12_1"]] \
                .assign(score=model.predict(panel.loc[test, engine.FEATURES])).to_pickle(path)
        parts.append(pd.read_pickle(path))
    return pd.concat(parts, ignore_index=True)


def main():
    panel, calendar, closes = pd.read_pickle(CACHE / "panel.pkl")
    models = {
        "lightgbm (current)": engine.make_model,
        "ridge": lambda: make_pipeline(SimpleImputer(), StandardScaler(), Ridge(alpha=100.0)),
        "xgboost": lambda: xgb.XGBRegressor(n_estimators=200, max_depth=4, learning_rate=0.02, subsample=0.8,
                                            colsample_bytree=0.7, min_child_weight=500, reg_lambda=10.0,
                                            tree_method="hist", random_state=42),
        "lambdarank": lambda: LambdaRank(panel["date"]),
        "neural net": Neural,
    }
    out = CACHE / "compare"
    out.mkdir(parents=True, exist_ok=True)
    bench = data.nifty_total_return()
    for key, h in engine.HORIZONS.items():
        scores = {}
        for name, factory in models.items():
            path = out / f"{key}_{name.split()[0]}.pkl"
            if not path.exists():
                walk_forward(panel, calendar, h, factory, out / f"{key}_{name.split()[0]}").to_pickle(path)
                print("done", key, name, flush=True)
            scores[name] = pd.read_pickle(path)
        both = scores["lightgbm (current)"].copy()
        both["score"] = np.mean([s.groupby("date")["score"].rank(pct=True) for s in scores.values()], axis=0)
        scores["average of all five"] = both
        print(f"\n== {engine.LABELS[key]}")
        extra = panel.loc[panel["in_universe"], ["date", "symbol", "vol21", "breadth"]]
        for name, oos in scores.items():
            f = f"fwd{h}"
            ic = oos.dropna(subset=[f]).groupby("date")[["score", f]].apply(
                lambda g: g["score"].corr(g[f], "spearman"))
            res = engine.evaluate(oos, h, engine.cost_fraction(8000), bench, calendar, closes)
            rows = oos.merge(extra, on=["date", "symbol"]).rename(columns={f: "fwd", "vol21": "vol"})
            safe = strategy.VARIANTS["safe"]
            offs = sorted({0, (h // 5) // 3, 2 * (h // 5) // 3})
            curves = [strategy.simulate(rows, h, 5, safe, engine.cost_fraction(5000), closes, calendar, o)
                      for o in offs]
            st = [strategy.stats(c) for c in curves]
            t = res["top"]["3"]
            print(f"{name:20s} IC to2019 {ic[ic.index < SPLIT].mean():.3f}  from2020 {ic[ic.index >= SPLIT].mean():.3f}"
                  f" | top3 {t['model_cagr_pct']:5.1f}% fall {t['daily_max_dd_pct']:4.1f}%"
                  f" checks {sum(res['checks'].values())}/8"
                  f" | risk rules {np.median([x['cagr_pct'] for x in st]):5.1f}% fall {max(x['max_dd_pct'] for x in st):4.1f}%",
                  flush=True)


if __name__ == "__main__":
    main()
