"""
The Backtest page's rule across many NSE shares, without picking them with hindsight.

A share can be bought only while it was in that month's most-traded list (built from what was known then,
delisted shares included). Each period is judged on its own, and the rule is compared with random entries
that use the same exits, sizing and costs. This is not a portfolio: each share has its own account.
"""
import numpy as np
import pandas as pd

from src.backtesting.backtest_engine import BacktestEngine

BIG_MOVE = 25.0   # a trade beyond this many percent may be a corporate action that was not adjusted


class _CachedEngine(BacktestEngine):
    """Indicators are the same for every run on one share, so work them out once."""
    cache: dict = {}

    def _compute_features(self, df):
        key = (len(df), df.index[0], df.index[-1])
        if key not in self.cache:
            self.cache[key] = super()._compute_features(df)
        return self.cache[key]


def member_days(universe: pd.DataFrame, sessions) -> dict:
    """sid -> days on which it was in the list decided before that day."""
    decided = sorted(universe["as_of"].unique())
    days: dict = {}
    for i, as_of in enumerate(decided):
        until = decided[i + 1] if i + 1 < len(decided) else sessions.max()
        span = [d.date() for d in sessions[(sessions > as_of) & (sessions <= until)]]
        for sid in universe.loc[universe["as_of"] == as_of, "sid"]:
            days.setdefault(sid, set()).update(span)
    return days


def _rows(result) -> list:
    out = []
    for t in result.trades:
        value = t.entry_price * t.quantity
        out.append({"month": f"{t.entry_date:%Y-%m}", "net": t.net_pnl / value * 100,
                    "gross": t.gross_pnl / value * 100})
    return out


def evaluate(prices: pd.DataFrame, universe: pd.DataFrame, periods: list, capital: float = 25_000,
             seeds: int = 2, limit: int = 0, progress=None) -> list:
    """prices: the adjusted store. periods: [(name, start, end)]. One summary per period."""
    members = member_days(universe, pd.DatetimeIndex(sorted(prices["date"].unique())))
    sids = sorted(members)[:limit or None]
    rule = {name: [] for name, _, _ in periods}
    chance = {name: [] for name, _, _ in periods}
    shares = {name: 0 for name, _, _ in periods}
    by_sid = dict(tuple(prices[prices["sid"].isin(sids)].groupby("sid")))
    for number, sid in enumerate(sids, 1):
        df = by_sid[sid].sort_values("date").set_index("date")[["open", "high", "low", "close", "volume"]]
        symbol, allowed = str(by_sid[sid]["symbol"].iloc[-1]), members[sid]
        _CachedEngine.cache.clear()
        for name, start, end in periods:
            if not any(start <= d <= end for d in allowed):
                continue
            seen = {"flat": 0, "buy": 0}

            def real(day, signal, conf):
                if day not in allowed:
                    return "HOLD", 0.0
                seen["flat"] += 1
                seen["buy"] += "BUY" in signal and conf >= engine.min_confidence
                return signal, conf

            engine = _CachedEngine(initial_capital=capital)
            engine.entry_rule = real
            rule[name] += _rows(engine.run(symbol, start, end, df=df, verbose=False))
            shares[name] += 1
            often = seen["buy"] / seen["flat"] if seen["flat"] else 0.0
            for seed in range(seeds):
                dice = np.random.default_rng([int(sid), seed, start.toordinal()])

                def random_entry(day, signal, conf, dice=dice):
                    if day in allowed and dice.random() < often:
                        return "BUY", 1.0
                    return ("SELL", conf) if "SELL" in signal else ("HOLD", 0.0)

                engine = _CachedEngine(initial_capital=capital)
                engine.entry_rule = random_entry
                chance[name] += _rows(engine.run(symbol, start, end, df=df, verbose=False))
        if progress:
            progress(number, len(sids))
    return [summary(name, rule[name], chance[name], shares[name]) for name, _, _ in periods]


def interval(trades: pd.DataFrame, draws: int = 2000) -> tuple:
    """95% range of the mean net result. Whole months are resampled: trades in one month move together."""
    months = trades.groupby("month")["net"].agg(["sum", "count"]).to_numpy()
    pick = np.random.default_rng(0).integers(0, len(months), (draws, len(months)))
    means = months[pick, 0].sum(axis=1) / months[pick, 1].sum(axis=1)
    return tuple(float(x) for x in np.percentile(means, [2.5, 97.5]))


def summary(name: str, rule: list, chance: list, shares: int) -> dict:
    out = {"period": name, "shares": shares, "trades": len(rule), "passed": False}
    if not rule:
        return out
    r = pd.DataFrame(rule)
    low, high = interval(r)
    random_mean = float(pd.DataFrame(chance)["net"].mean()) if chance else None
    out.update(net=float(r["net"].mean()), gross=float(r["gross"].mean()), low=low, high=high,
               win_rate=float((r["net"] > 0).mean() * 100), random=random_mean,
               big_moves=int((r["net"].abs() > BIG_MOVE).sum()))
    out["passed"] = bool(len(r) >= 50 and r["month"].nunique() >= 12 and low > 0
                         and random_mean is not None and out["net"] > random_mean)
    return out
