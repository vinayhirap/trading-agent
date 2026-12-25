"""
Honest out-of-sample test of the long-only swing model.

Rules that keep it honest:
  * folds split by DATE, and training rows whose label window reaches into the
    test period are purged (symbols are pooled, so row-count gaps are not enough)
  * no feature selection or tuning on data that is later used for testing
  * a trade is entered at the NEXT day's open and pays real charges and slippage
  * the model must beat "buy every day" with the same stop and target
"""
import numpy as np
import pandas as pd

from src.risk.costs import round_trip

SL_ATR, TP_ATR = 1.5, 2.0
HORIZON = 7          # trading days
SLIPPAGE = 0.0005


def trade_table(df: pd.DataFrame, atr: pd.Series, trade_value: float = 3000.0) -> pd.DataFrame:
    """For each signal day t: enter at open t+1, exit on stop, target or time. Net of costs."""
    o, h, l, c = (df[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    a = atr.to_numpy(float)
    rows = []
    for t in range(len(df) - HORIZON):
        if not np.isfinite(a[t]) or a[t] <= 0:
            continue
        entry = o[t + 1] * (1 + SLIPPAGE)
        stop, target = entry - SL_ATR * a[t], entry + TP_ATR * a[t]
        exit_, hit = c[t + HORIZON], 0
        for j in range(t + 1, t + HORIZON + 1):
            if l[j] <= stop:                        # stop checked first: pessimistic
                exit_, hit = min(stop, o[j]), 0
                break
            if h[j] >= target:
                exit_, hit = max(target, o[j]), 1
                break
        exit_ *= 1 - SLIPPAGE
        qty = max(1, int(trade_value // entry))
        net = ((exit_ - entry) * qty - round_trip(entry, exit_, qty)) / (entry * qty)
        rows.append((df.index[t], df.index[t + HORIZON], hit, net))
    return pd.DataFrame(rows, columns=["date", "end", "hit", "net"])


def walk_forward(data: pd.DataFrame, features: list, make_model, n_folds: int = 6) -> pd.DataFrame:
    """data: trade_table rows joined with features. Returns out-of-sample rows with 'p'."""
    dates = np.sort(data["date"].unique())
    edges = np.linspace(int(len(dates) * 0.4), len(dates), n_folds + 1).astype(int)
    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        start, last = dates[a], dates[b - 1]
        train = data[data["end"] < start]           # purge overlapping labels
        test = data[(data["date"] >= start) & (data["date"] <= last)]
        if len(train) < 500 or test.empty or train["hit"].nunique() < 2:
            continue
        model = make_model().fit(train[features], train["hit"])
        out.append(test.assign(p=model.predict_proba(test[features])[:, 1]))
    return pd.concat(out) if out else pd.DataFrame()


def judge(oos: pd.DataFrame, top_pct: float = 0.10) -> dict:
    """Take the model's strongest `top_pct` picks each day and compare with taking everything."""
    if oos.empty:
        return {"passed": False, "reason": "not enough data"}
    rank = oos.groupby("date")["p"].rank(pct=True, method="first")
    picks = oos[rank > 1 - top_pct]
    base = oos.groupby("date")["net"].mean()
    edge = (picks.groupby("date")["net"].mean() - base).dropna()
    # holding periods overlap, so test on HORIZON-day block averages, not on each row
    blocks = edge.groupby(np.arange(len(edge)) // HORIZON).mean()
    t = float(blocks.mean() / (blocks.std(ddof=1) / np.sqrt(len(blocks)))) if len(blocks) > 2 else 0.0
    res = {
        "picks": int(len(picks)),
        "test_days": int(oos["date"].nunique()),
        "net_per_trade_pct": round(float(picks["net"].mean()) * 100, 3),
        "buy_everything_pct": round(float(oos["net"].mean()) * 100, 3),
        "edge_t_stat": round(t, 2),
    }
    res["passed"] = bool(res["net_per_trade_pct"] > 0 and res["test_days"] >= 250 and t >= 2.0
                         and res["net_per_trade_pct"] > res["buy_everything_pct"])
    return res
