"""Performance and reliability measures. Returns are simple daily fractions; money is in rupees."""
from statistics import NormalDist

import numpy as np
import pandas as pd

DAYS = 252
_N = NormalDist()
_EULER = 0.5772156649015329


def _clean(x) -> np.ndarray:
    a = np.asarray(x, dtype=float)
    return a[np.isfinite(a)]


def max_drawdown(equity) -> float:
    e = _clean(equity)
    if not e.size:
        return 0.0
    return float(np.max(1 - e / np.maximum.accumulate(e)))


def sharpe(returns, rf_annual: float = 0.0):
    r = _clean(returns) - rf_annual / DAYS
    if r.size < 2 or np.ptp(r) == 0:
        return None
    return float(r.mean() / r.std(ddof=1) * np.sqrt(DAYS))


def sortino(returns, rf_annual: float = 0.0):
    """Downside deviation is taken over ALL days, with days above the target counted as zero."""
    r = _clean(returns) - rf_annual / DAYS
    if r.size < 2:
        return None
    down = np.sqrt(np.mean(np.minimum(r, 0) ** 2))
    return float(r.mean() / down * np.sqrt(DAYS)) if down > 0 else None


def omega(returns, threshold: float = 0.0):
    r = _clean(returns) - threshold
    loss = -r[r < 0].sum()
    return float(r[r > 0].sum() / loss) if loss > 0 else None


def alpha_beta(returns: pd.Series, benchmark: pd.Series, rf_annual: float = 0.0) -> dict:
    d = pd.concat([returns, benchmark], axis=1, join="inner").dropna()
    if len(d) < 30 or d.iloc[:, 1].var() == 0:
        return {"alpha_annual": None, "beta": None, "days": len(d)}
    x, y = d.iloc[:, 1] - rf_annual / DAYS, d.iloc[:, 0] - rf_annual / DAYS
    beta = float(np.cov(y, x, ddof=1)[0, 1] / x.var(ddof=1))
    return {"alpha_annual": float((y.mean() - beta * x.mean()) * DAYS), "beta": beta, "days": len(d)}


def var_es(returns, confidence: float = 0.95) -> tuple:
    """Historical 1-day value at risk and expected shortfall, as positive loss fractions."""
    r = _clean(returns)
    if r.size < 100:
        return None, None
    cut = np.quantile(r, 1 - confidence)
    return float(max(-cut, 0)), float(max(-r[r <= cut].mean(), 0))


def equity_report(equity: pd.Series, benchmark: pd.Series | None = None, rf_annual: float = 0.065) -> dict:
    e = equity.dropna()
    if len(e) < 2:
        return {}
    r = e.pct_change().dropna()
    years = max((e.index[-1] - e.index[0]).days / 365, 1 / 365)
    cagr = float((e.iloc[-1] / e.iloc[0]) ** (1 / years) - 1) if years >= 0.5 else None
    dd = max_drawdown(e)
    var, es = var_es(r)
    out = {"total_return": float(e.iloc[-1] / e.iloc[0] - 1), "cagr": cagr, "max_drawdown": dd,
           "sharpe": sharpe(r, rf_annual), "sortino": sortino(r, rf_annual), "omega": omega(r),
           "calmar": cagr / dd if cagr is not None and dd > 0 else None, "var95": var, "es95": es}
    if benchmark is not None:
        b = benchmark.reindex(e.index).ffill()
        out.update(alpha_beta(r, b.pct_change(), rf_annual))
        out["benchmark_return"] = float(b.iloc[-1] / b.iloc[0] - 1)
    return out


def bootstrap_mean_ci(values, n: int = 10000, level: float = 0.95, seed: int = 7) -> tuple:
    """Interval for the average trade. Trades that overlap in time make it narrower than it should be."""
    v = _clean(values)
    if v.size < 2:
        return None, None
    rng = np.random.default_rng(seed)
    means = np.array([rng.choice(v, v.size).mean() for _ in range(n)])
    tail = (1 - level) / 2
    return float(np.quantile(means, tail)), float(np.quantile(means, 1 - tail))


def probabilistic_sharpe(returns, benchmark_sharpe: float = 0.0):
    """Chance the true per-day Sharpe is above `benchmark_sharpe` (also per day), allowing for skew
    and fat tails. Bailey and Lopez de Prado, 2012."""
    r = _clean(returns)
    if r.size < 30 or np.ptp(r) == 0:
        return None
    sr = r.mean() / r.std(ddof=1)
    z = (r - r.mean()) / r.std()
    var = 1 - np.mean(z ** 3) * sr + (np.mean(z ** 4) - 1) / 4 * sr ** 2
    return float(_N.cdf((sr - benchmark_sharpe) * np.sqrt(r.size - 1) / np.sqrt(var))) if var > 0 else None


def deflated_sharpe(returns, trials: int, trial_sharpe_std: float | None = None):
    """Probabilistic Sharpe against the best result that `trials` worthless settings would give by luck.
    `trial_sharpe_std` is the spread of per-day Sharpe across the trials; without it, pure noise of the
    same length is assumed."""
    r = _clean(returns)
    if r.size < 30:
        return None
    if trials <= 1:
        return probabilistic_sharpe(r)
    spread = trial_sharpe_std if trial_sharpe_std is not None else 1 / np.sqrt(r.size - 1)
    luck = spread * ((1 - _EULER) * _N.inv_cdf(1 - 1 / trials) + _EULER * _N.inv_cdf(1 - 1 / (trials * np.e)))
    return probabilistic_sharpe(r, luck)


def scorecard(trades: list, capital: float, benchmark: pd.Series | None = None) -> dict:
    """Judge closed paper trades (one record per whole position) against the success rules in CLAUDE.md."""
    pnl = [float(t["pnl"]) for t in trades]
    out = {"trades": len(pnl), "net": round(sum(pnl), 2), "days": 0}
    if not pnl:
        return out | {"passed": False, "checks": {"has closed trades": False}}
    starts = [str(t.get("opened_at") or t["date"])[:10] for t in trades]
    first, last = pd.Timestamp(min(starts)), pd.Timestamp(max(t["date"] for t in trades))
    wins, losses = [p for p in pnl if p > 0], [p for p in pnl if p < 0]
    low, high = bootstrap_mean_ci(pnl)
    equity = capital + np.concatenate([[0.0], np.cumsum(pnl)])
    r_multiples = [t["pnl"] / t["risk_rs"] for t in trades if t.get("risk_rs")]
    out.update(days=(last - first).days, win_rate=len(wins) / len(pnl), expectancy=sum(pnl) / len(pnl),
               expectancy_95=(low, high), profit_factor=sum(wins) / -sum(losses) if losses else None,
               avg_r=float(np.mean(r_multiples)) if r_multiples else None,
               charges=round(sum(float(t.get("charges", 0)) for t in trades), 2),
               max_drawdown=max_drawdown(equity), total_return=sum(pnl) / capital)
    checks = {"at least 50 closed trades": len(pnl) >= 50,
              "at least 3 months": out["days"] >= 90,
              "expectancy above zero": out["expectancy"] > 0,
              "expectancy above zero at the low end of the 95% range": low is not None and low > 0,
              "max drawdown under 10%": out["max_drawdown"] < 0.10}
    if benchmark is not None:
        window = benchmark.loc[first:last].dropna()
        if len(window) > 1:
            out["benchmark_return"] = float(window.iloc[-1] / window.iloc[0] - 1)
            checks["beats NIFTY 50 (price only)"] = out["total_return"] > out["benchmark_return"]
    if "benchmark_return" not in out:
        checks["beats NIFTY 50 (price only)"] = False
    return out | {"checks": checks, "passed": all(checks.values())}


def portfolio_risk(values: dict, closes: pd.DataFrame, lookback: int = 500) -> dict:
    """1-day historical VaR of today's holdings. `values` is rupees per symbol, `closes` one column each."""
    known = [s for s in values if s in closes.columns]
    missing = sorted(set(values) - set(known))
    if not known:
        return {"var95_rs": None, "es95_rs": None, "days": 0, "missing": missing}
    rets = closes[known].pct_change(fill_method=None).tail(lookback).dropna()
    rupees = rets.mul(pd.Series({s: values[s] for s in known}), axis=1).sum(axis=1)
    var, es = var_es(rupees)
    return {"var95_rs": var, "es95_rs": es, "days": len(rupees), "missing": missing}
