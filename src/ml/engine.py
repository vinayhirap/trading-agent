"""
Cross-sectional ranking model for NSE shares, tested walk-forward.

For each horizon it estimates which liquid shares will do better than the others. Every number shown
in the app comes from predictions made on years the model had not seen.
"""
import json
import os
from datetime import datetime
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.ml import data as mldata
from src.ml import strategy
from src.ml.features import FEATURES, MARKET, STOCK, forward_returns, stock_features
from src.risk.costs import round_trip

ROOT = mldata.ROOT
OUT = ROOT / "web" / "static" / "ml"
LEDGER = ROOT / "data" / "ml" / "ledger.csv"

HORIZONS = {"swing": 10, "medium": 65, "long": 250}     # market days, multiples of STEP
LABELS = {"swing": "2 weeks", "medium": "3 months", "long": "1 year"}
STEP = 5
UNIVERSE = 500          # most traded shares on each date, judged with that date's data only
MIN_PRICE = 20.0
TOP = (3, 20)           # 3 = your position limit, 20 = steadier read of the ranking
SLIPPAGE = 0.001        # each side


def write_atomic(path: Path, text: str) -> None:
    """Replace a file in one step, so a stopped run cannot leave half a record."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8", newline="")
    os.replace(tmp, path)


def cost_fraction(trade_value: float) -> float:
    price = 500.0
    qty = max(1, int(trade_value // price))
    return round_trip(price, price, qty) / (price * qty) + 2 * SLIPPAGE


def build_panel(items, calendar: pd.DatetimeIndex, grid_start="2006-01-01", keep_cols_after=None, phase=0):
    """items: iterable of (symbol, status, frame). Returns rows on the weekly grid plus the latest day.
    The grid counts from a fixed start, so new prices never move past sample dates. phase (0 to STEP-1) shifts it."""
    last = calendar[-1]
    grid = set(calendar[calendar >= pd.Timestamp(grid_start)][phase::STEP]) | {last}
    hz = list(HORIZONS.values())
    parts = []
    for symbol, status, df in items:
        df = df[df["date"] >= pd.Timestamp("2005-01-01")].reset_index(drop=True)
        if len(df) < 260:
            continue
        f = stock_features(df).merge(forward_returns(df, calendar, hz), on="date")
        f = f[(f["date"].isin(grid)) & (f["date"] >= pd.Timestamp(grid_start)) & (f["bars"] >= 253)]
        if f.empty:
            continue
        f = f.assign(symbol=symbol, series=df.set_index("date")["series"].reindex(f["date"]).to_numpy())
        num = f.select_dtypes("float64").columns
        f[num] = f[num].astype("float32")
        parts.append(f)
    panel = pd.concat(parts, ignore_index=True)
    panel["series"] = panel["series"].fillna("EQ")

    ok = (panel["series"] == "EQ") & (panel["raw_close"] >= MIN_PRICE) & (panel["jump"] < 0.6)
    rank = panel[ok].groupby("date")["med_turnover"].rank(ascending=False, method="first")
    panel["in_universe"] = False
    panel.loc[rank[rank <= UNIVERSE].index, "in_universe"] = True

    u = panel[panel["in_universe"]]
    market = u.groupby("date").agg(mkt_r21=("r21", "median"), mkt_r63=("r63", "median"),
                                   mkt_vol=("vol21", "median"), breadth=("sma200", lambda s: (s > 0).mean()))
    panel = panel.join(market, on="date")

    # stock features as a percentile against that day's universe
    values = {d: {c: np.sort(g[c].dropna().to_numpy()) for c in STOCK} for d, g in u.groupby("date")}
    for d, idx in panel.groupby("date").groups.items():
        ref = values.get(d)
        if ref is None:
            continue
        for c in STOCK:
            x = panel.loc[idx, c].to_numpy(float)
            pct = np.searchsorted(ref[c], x, side="right") / max(len(ref[c]), 1)
            panel.loc[idx, c] = np.where(np.isnan(x), np.nan, pct).astype("float32")
    return panel


def make_model():
    return lgb.LGBMRegressor(n_estimators=250, num_leaves=15, learning_rate=0.02, min_child_samples=1000,
                             subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=10.0,
                             random_state=42, verbosity=-1)


def target(panel: pd.DataFrame, h: int) -> pd.Series:
    """Percentile of the forward return within that day's universe."""
    t = pd.Series(np.nan, index=panel.index)
    u = panel[panel["in_universe"] & panel[f"fwd{h}"].notna()]
    t.loc[u.index] = u.groupby("date")[f"fwd{h}"].rank(pct=True)
    return t


def walk_forward(panel: pd.DataFrame, calendar: pd.DatetimeIndex, h: int, first_year=2012):
    """One model per calendar year, trained only on windows that ended before that year."""
    y = target(panel, h)
    pos = calendar.searchsorted(panel["date"])
    end = calendar.to_numpy()[np.minimum(pos + h, len(calendar) - 1)]
    oos = []
    for year in range(first_year, calendar[-1].year + 1):
        start = np.datetime64(f"{year}-01-01")
        train = y.notna().to_numpy() & (end < start) & (pos + h < len(calendar))
        test = (panel["date"].dt.year == year) & panel["in_universe"]
        if train.sum() < 5000 or not test.any():
            continue
        model = make_model().fit(panel.loc[train, FEATURES], y[train])
        oos.append(panel.loc[test, ["date", "symbol", f"fwd{h}", "mom12_1"]]
                   .assign(score=model.predict(panel.loc[test, FEATURES])))
    return pd.concat(oos, ignore_index=True) if oos else pd.DataFrame()


def _curve(returns: np.ndarray, periods_per_year: float) -> dict:
    eq = np.cumprod(1 + returns)
    peak = np.maximum.accumulate(np.maximum(eq, 1))
    return {"cagr_pct": round(float(eq[-1] ** (periods_per_year / len(eq)) - 1) * 100, 1),
            "max_dd_pct": round(float((1 - eq / peak).max()) * 100, 1)}


def portfolio(oos, col, h, top, cost, bench: pd.Series, calendar, offset=0) -> pd.DataFrame:
    """Buy the `top` scores every h days, equal weight, hold h days. No overlap."""
    dates = np.sort(oos["date"].unique())[offset::h // STEP]
    rows = []
    groups = dict(tuple(oos[oos["date"].isin(dates)].groupby("date")))
    for d in dates:
        g = groups[d].dropna(subset=[f"fwd{h}", col])
        i = calendar.searchsorted(d)
        if len(g) < 50 or i + h >= len(calendar):
            continue
        b = bench.reindex([calendar[i], calendar[i + h]], method="ffill").to_numpy()
        picks = g.nlargest(top, col)
        rows.append((d, float(picks[f"fwd{h}"].mean() - cost), float(g[f"fwd{h}"].mean() - cost),
                     float(b[1] / b[0] - 1), float((picks[f"fwd{h}"] > g[f"fwd{h}"].median()).mean())))
    return pd.DataFrame(rows, columns=["date", "picks", "universe", "nifty", "beat"])


def daily_fall(oos, h, top, cost, closes: dict, calendar, offset=0) -> float:
    """Worst peak-to-bottom fall of the top picks, marked every day, not only when they are sold."""
    dates = np.sort(oos["date"].unique())[offset::h // STEP]
    groups = dict(tuple(oos[oos["date"].isin(dates)].groupby("date")))
    level, peak, worst = 1.0, 1.0, 0.0
    for d in dates:
        g = groups[d].dropna(subset=[f"fwd{h}", "score"])
        i = calendar.searchsorted(d)
        if len(g) < 50 or i + h >= len(calendar):
            continue
        paths = []
        for r in g.nlargest(top, "score").to_dict("records"):
            s = closes[r["symbol"]]
            window = s.reindex(calendar[i + 1:i + h + 1], method="ffill").to_numpy(float)
            final = 1 + r[f"fwd{h}"]                              # exit value relative to the entry
            last = window[~np.isnan(window)]
            path = window / last[-1] * final if len(last) else np.full(h, final)
            paths.append(np.where(np.isnan(path), 1.0, path))
        value = level * (np.mean(paths, axis=0) - cost / 2)
        running = np.maximum.accumulate(np.maximum(value, peak))
        worst = max(worst, float((1 - value / running).max()))
        peak = float(running[-1])
        level *= 1 + float(g.nlargest(top, "score")[f"fwd{h}"].mean() - cost)
    return round(worst * 100, 1)


def evaluate(oos, h, cost, bench, calendar, closes) -> dict:
    """oos: one out-of-sample table, or a list with one per weekly grid. Every start day of each is tested."""
    tables_in = [oos] if isinstance(oos, pd.DataFrame) else oos
    tables_in = [o[o["date"] >= bench.index[0]] for o in tables_in]
    per_year = 250 / h
    def rank_corr(col):
        return [o.dropna().groupby("date")[[col, f"fwd{h}"]].apply(
            lambda g: g[col].corr(g[f"fwd{h}"], "spearman")) for o in tables_in]
    by_grid = rank_corr("score")
    ic, mom_ic = pd.concat(by_grid), pd.concat(rank_corr("mom12_1"))
    blocks = by_grid[0].iloc[::h // STEP]             # non-overlapping windows of one grid only
    t = float(blocks.mean() / (blocks.std(ddof=1) / np.sqrt(len(blocks)))) if len(blocks) > 2 else 0.0
    res = {"ic": round(float(ic.mean()), 3), "momentum_ic": round(float(mom_ic.mean()), 3),
           "ic_t": round(t, 2), "ic_positive_pct": round(float((ic > 0).mean()) * 100, 1),
           "periods": int(len(blocks)), "from": str(ic.index.min().date()), "to": str(ic.index.max().date()),
           "cost_pct": round(cost * 100, 2), "top": {}}
    starts = [(o, off) for o in tables_in for off in range(h // STEP)]
    for top in TOP:
        runs, moms, tables = [], [], []
        for o, off in starts:
            p = portfolio(o, "score", h, top, cost, bench, calendar, off)
            m = portfolio(o, "mom12_1", h, top, cost, bench, calendar, off)
            runs.append({"model": _curve(p["picks"].to_numpy(), per_year),
                         "nifty": _curve(p["nifty"].to_numpy(), per_year),
                         "universe": _curve(p["universe"].to_numpy(), per_year)})
            moms.append(_curve(m["picks"].to_numpy(), per_year))
            tables.append(p)
        med = lambda k, f: round(float(np.median([r[k][f] for r in runs])), 1)
        p = pd.concat(tables)
        recent = p[p["date"] > p["date"].max() - pd.DateOffset(years=5)]
        yearly = pd.concat([t.assign(year=t["date"].dt.year).groupby("year")[["picks", "nifty"]]
                            .apply(lambda g: (1 + g).prod() - 1) for t in tables]).groupby(level=0).median()
        falls = [daily_fall(o, h, top, cost, closes, calendar, off) for o, off in starts]
        res["top"][str(top)] = {
            **{f"{k}_{f}": med(k, f) for k in ("model", "nifty", "universe") for f in ("cagr_pct", "max_dd_pct")},
            "daily_max_dd_pct": max(falls), "daily_min_dd_pct": min(falls), "starts": len(starts),
            "best_start_cagr_pct": max(r["model"]["cagr_pct"] for r in runs),
            "worst_start_cagr_pct": min(r["model"]["cagr_pct"] for r in runs),
            "momentum_cagr_pct": round(float(np.median([m["cagr_pct"] for m in moms])), 1),
            "picks_beat_median_pct": round(float(p["beat"].mean()) * 100, 1),
            "periods_up_pct": round(float((p["picks"] > 0).mean()) * 100, 1),
            "beat_nifty_pct": round(float((p["picks"] > p["nifty"]).mean()) * 100, 1),
            "recent5y_excess_pct": round(float((recent["picks"] - recent["nifty"]).mean()) * per_year * 100, 1),
            "yearly": [{"year": int(y), "model_pct": round(float(r.picks) * 100, 1),
                        "nifty_pct": round(float(r.nifty) * 100, 1)} for y, r in yearly.iterrows()],
        }
    three, twenty = res["top"]["3"], res["top"]["20"]
    res["checks"] = {
        "Ranking skill is significant (t of 2 or more)": res["ic_t"] >= 2,
        "Top 3 beat NIFTY 50 after costs": three["model_cagr_pct"] > three["nifty_cagr_pct"],
        "Top 3 beat NIFTY 50 from the worst start date": three["worst_start_cagr_pct"] > three["nifty_cagr_pct"],
        "Top 20 beat NIFTY 50 after costs": twenty["model_cagr_pct"] > twenty["nifty_cagr_pct"],
        "Still ahead of NIFTY 50 in the last 5 years": three["recent5y_excess_pct"] > 0,
        "Top 3 worst day-by-day fall is 35% or less": three["daily_max_dd_pct"] <= 35,
        "Beats a simple 12-month momentum rule": three["model_cagr_pct"] > three["momentum_cagr_pct"],
        "Enough independent periods (30 or more)": res["periods"] >= 30,
    }
    res["passed"] = all(res["checks"].values())
    return res


def calibration(oos, h) -> list:
    """What really happened, out of sample, to shares in each tenth of the ranking."""
    d = oos.dropna(subset=[f"fwd{h}"]).copy()
    g = d.groupby("date")
    d["bucket"] = np.minimum((g["score"].rank(pct=True, method="first") * 10).astype(int), 9)
    d["beat"] = d[f"fwd{h}"] > g[f"fwd{h}"].transform("median")
    out = []
    for b, x in d.groupby("bucket"):
        r = x[f"fwd{h}"]
        out.append({"bucket": int(b) + 1, "n": int(len(x)), "beat_pct": round(float(x["beat"].mean()) * 100, 1),
                    "up_pct": round(float((r > 0).mean()) * 100, 1), "median_pct": round(float(r.median()) * 100, 1),
                    "low_pct": round(float(r.quantile(0.1)) * 100, 1),
                    "high_pct": round(float(r.quantile(0.9)) * 100, 1)})
    return out


def predict_latest(panel, calendar, h):
    y = target(panel, h)
    train = y.notna()
    model = make_model().fit(panel.loc[train, FEATURES], y[train])
    now = panel[panel["date"] == calendar[-1]].copy()
    now["score"] = model.predict(now[FEATURES])
    ref = np.sort(now.loc[now["in_universe"], "score"].to_numpy())
    now["bucket"] = np.minimum((np.searchsorted(ref, now["score"], side="right") / len(ref) * 10).astype(int), 9) + 1
    now["rank"] = now["score"].where(now["in_universe"]).rank(ascending=False, method="first")
    return now


def update_ledger(new: pd.DataFrame, closes: dict, calendar, cost, path: Path = LEDGER, opens=None) -> dict:
    """Keep every live top-20 call and score it once its window closes."""
    old = pd.read_csv(path, parse_dates=["asof"]) if path.exists() else pd.DataFrame()
    if len(old):    # the update runs daily; record one set of calls a week, or the record repeats itself
        latest = old.groupby("horizon")["asof"].max()
        due = [row.horizon not in latest or (row.asof - latest[row.horizon]).days >= 7 for row in new.itertuples()]
        new = new[np.array(due, dtype=bool)]
    both = pd.concat([old, new], ignore_index=True).drop_duplicates(["asof", "horizon", "symbol"], keep="first")
    path.parent.mkdir(parents=True, exist_ok=True)
    write_atomic(path, both.to_csv(index=False))
    live = {}
    for key, h in HORIZONS.items():
        rows = []
        for r in both[both["horizon"] == key].itertuples():
            i = calendar.searchsorted(r.asof)
            s = closes.get(r.symbol)
            if s is None or i + h >= len(calendar):
                continue
            entry = (opens or {}).get(r.symbol, s)          # bought at the next open, as in the backtest
            a, b = entry.asof(calendar[i + 1]), s.asof(calendar[i + h])
            if a and a == a and b == b:
                rows.append(b / a - 1 - cost)
        live[key] = {"closed": len(rows), "open": int((both["horizon"] == key).sum()) - len(rows),
                     "up_pct": round(float(np.mean(np.array(rows) > 0)) * 100, 1) if rows else None,
                     "avg_pct": round(float(np.mean(rows)) * 100, 2) if rows else None,
                     "since": str(both["asof"].min().date())}
    return live


def _cached(path, make):
    """Reuse a finished step, so a stopped run can carry on."""
    if path is None:
        return make()
    if path.exists():
        return pd.read_pickle(path)
    value = make()
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.to_pickle(value, path)
    return value


def missing_inputs(panel, day) -> list:
    """Inputs the newest day lacks but the model was trained with."""
    now = panel[(panel["date"] == day) & panel["in_universe"]]
    return [c for c in FEATURES if len(now) and now[c].isna().mean() > 0.5]


def run(snapshot: Path = mldata.SNAPSHOT, trade_value: float = 8000.0, out: Path = OUT, log=print,
        cache: Path = None, ledger: Path = LEDGER, store_dir: Path = mldata.nse_store.DATA_DIR) -> dict:
    bench = mldata.nifty_total_return(snapshot)
    def prepare():
        log("Reading price history ...")
        frames = list(mldata.stocks(snapshot, store_dir))
        log(f"Missed demergers corrected: {sum(df.attrs.get('demergers', 0) for _, _, df in frames)}")
        days = pd.concat([f[2]["date"] for f in frames]).value_counts()
        calendar = pd.DatetimeIndex(sorted(days[days >= 100].index))
        closes = {sym: df.set_index("date")["close"] for sym, _, df in frames}
        return frames, calendar, closes

    frames, calendar, closes = _cached(cache and cache / "base.pkl", prepare)
    opens = {sym: df.set_index("date")["open"] for sym, _, df in frames}
    panel, extras, oos_by = None, [], {key: [] for key in HORIZONS}
    for phase in range(STEP):
        log(f"Training on weekly grid {phase + 1} of {STEP} ...")
        grid = _cached(cache and cache / f"panel_{phase}.pkl",
                       lambda: build_panel(frames, calendar, phase=phase))
        for key, h in HORIZONS.items():
            oos_by[key].append(_cached(cache and cache / f"oos_{key}_{phase}.pkl",
                                       lambda: walk_forward(grid, calendar, h)))
        extras.append(grid.loc[grid["in_universe"], ["date", "symbol", "vol21", "breadth", "in_universe"]])
        if phase == 0:
            panel = grid          # today's ranks and the live record use this one
    del frames
    extra = pd.concat(extras, ignore_index=True)
    cost = cost_fraction(trade_value)
    report = {"run_at": datetime.now().isoformat(timespec="seconds"), "asof": str(calendar[-1].date()),
              "trade_value": trade_value, "universe": UNIVERSE, "horizons": {},
              "missing_inputs": missing_inputs(panel, calendar[-1])}
    stocks, ledger_rows = {}, []
    for key, h in HORIZONS.items():
        log(f"Testing {LABELS[key]} from every start day ...")
        oos = oos_by[key][0]
        res = evaluate(oos_by[key], h, cost, bench, calendar, closes)
        res.update(label=LABELS[key], days=h, buckets=calibration(pd.concat(oos_by[key], ignore_index=True), h))
        res["rules"] = strategy.compare(oos_by[key], extra, h, STEP, trade_value * 3, cost_fraction, closes, calendar, bench)
        report["horizons"][key] = res
        now = predict_latest(panel, calendar, h)
        res["forward"] = strategy.live_update(
            ledger.with_name("rules.csv"), now[now["in_universe"]].rename(columns={"vol21": "vol"}),
            key, h, cost_fraction(trade_value), closes, calendar,
            opens=opens, cost_of=cost_fraction, capital=trade_value * 3)
        for r in now.itertuples():
            s = stocks.setdefault(r.symbol, {"close": round(float(r.raw_close), 2), "tested": bool(r.in_universe)})
            if r.in_universe:       # accuracy was measured on these shares only
                s[key] = [int(r.bucket), int(r.rank)]
                if r.rank <= 20:
                    ledger_rows.append((calendar[-1], key, r.symbol, int(r.rank)))
    new = pd.DataFrame(ledger_rows, columns=["asof", "horizon", "symbol", "rank"])
    report["live"] = update_ledger(new, closes, calendar, cost, ledger, opens=opens)
    report["stocks"] = stocks
    out.mkdir(parents=True, exist_ok=True)
    write_atomic(out / "predictions.json", json.dumps(report, separators=(",", ":")))
    return report
