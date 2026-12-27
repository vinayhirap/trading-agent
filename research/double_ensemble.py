"""
DoubleEnsemble (Zhang et al., 2020) against the current LightGBM, under the rule of model_compare.py.

A compact version written from the paper's two ideas, fixed before it was run: three LightGBM members,
each with the current settings. After each member, rows are reweighted by how hard they were to learn,
and features whose shuffling hurts least are partly dropped. Scores are the members' average.

    python research/double_ensemble.py           # run again until it prints the table
"""
import numpy as np
import pandas as pd

import model_compare as mc
from src.ml import data, engine, strategy

MEMBERS, BINS, KEEP = 3, 5, (0.8, 0.7, 0.6, 0.5, 0.4)


class DoubleEnsemble:
    def fit(self, X, y):
        rng = np.random.default_rng(42)
        values, target = X.to_numpy(np.float32), y.to_numpy(float)
        weights, columns = np.ones(len(X)), np.arange(values.shape[1])
        self.members, total = [], np.zeros(len(X))
        for k in range(MEMBERS):
            model = engine.make_model().fit(X.iloc[:, columns], target, sample_weight=weights)
            self.members.append((columns, model))
            total += model.predict(X.iloc[:, columns])
            if k == MEMBERS - 1:
                break
            # 1. reweight: large loss now, and loss that did not fall during training, mark hard rows
            loss = (target - total / (k + 1)) ** 2
            early = (target - model.predict(X.iloc[:, columns], num_iteration=25)) ** 2
            late = (target - model.predict(X.iloc[:, columns])) ** 2
            h = pd.Series(loss).rank(pct=True) + pd.Series(late / (early + 1e-12)).rank(pct=True)
            bins = pd.cut(h, BINS, labels=False)
            mean_h = h.groupby(bins).transform("mean").to_numpy()
            weights = 1.0 / (0.5 ** k * mean_h + 0.1)
            weights /= weights.mean()
            # 2. select features: how much the ensemble's error changes when each one is shuffled
            sample = rng.choice(len(X), min(len(X), 30_000), replace=False)
            base = X.iloc[sample]
            gain = np.zeros(values.shape[1])
            for j in range(values.shape[1]):
                shuffled = base.copy()
                shuffled.iloc[:, j] = rng.permutation(shuffled.iloc[:, j].to_numpy())
                pred = sum(m.predict(shuffled.iloc[:, c]) for c, m in self.members) / len(self.members)
                diff = (target[sample] - pred) ** 2 - (target[sample] - total[sample] / (k + 1)) ** 2
                gain[j] = diff.mean() / (diff.std() + 1e-12)
            order = np.argsort(-gain)
            chosen = [rng.choice(part, max(1, int(round(len(part) * KEEP[i]))), replace=False)
                      for i, part in enumerate(np.array_split(order, len(KEEP)))]
            columns = np.sort(np.concatenate(chosen))
        return self

    def predict(self, X):
        return np.mean([m.predict(X.iloc[:, c]) for c, m in self.members], axis=0)


def main():
    panel, calendar, closes = pd.read_pickle(mc.CACHE / "panel.pkl")
    bench, out = data.nifty_total_return(), mc.CACHE / "compare"
    for key, h in engine.HORIZONS.items():
        path = out / f"{key}_double.pkl"
        if not path.exists():
            mc.walk_forward(panel, calendar, h, DoubleEnsemble, out / f"{key}_double").to_pickle(path)
        extra = panel.loc[panel["in_universe"], ["date", "symbol", "vol21", "breadth"]]
        print(f"\n== {engine.LABELS[key]}")
        for name, file in (("lightgbm (current)", f"{key}_lightgbm.pkl"), ("double ensemble", f"{key}_double.pkl")):
            oos, f = pd.read_pickle(out / file), f"fwd{h}"
            ic = oos.dropna(subset=[f]).groupby("date")[["score", f]].apply(
                lambda g: g["score"].corr(g[f], "spearman"))
            res = engine.evaluate(oos, h, engine.cost_fraction(8000), bench, calendar, closes)
            rows = oos.merge(extra, on=["date", "symbol"]).rename(columns={f: "fwd", "vol21": "vol"})
            curves = [strategy.simulate(rows, h, 5, strategy.VARIANTS["safe"], engine.cost_fraction(5000),
                                        closes, calendar, o)
                      for o in sorted({0, (h // 5) // 3, 2 * (h // 5) // 3})]
            st = [strategy.stats(c) for c in curves]
            t = res["top"]["3"]
            print(f"{name:20s} IC to2019 {ic[ic.index < mc.SPLIT].mean():.3f}  from2020 {ic[ic.index >= mc.SPLIT].mean():.3f}"
                  f" | top3 {t['model_cagr_pct']:5.1f}% fall {t['daily_max_dd_pct']:4.1f}% checks {sum(res['checks'].values())}/8"
                  f" | risk rules {np.median([x['cagr_pct'] for x in st]):5.1f}% fall {max(x['max_dd_pct'] for x in st):4.1f}%",
                  flush=True)


if __name__ == "__main__":
    main()
