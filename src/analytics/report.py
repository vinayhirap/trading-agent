"""Data for the Analytics page. Reads the NSE store and the paper ledger; changes nothing."""
import json
from functools import lru_cache
from pathlib import Path

import pandas as pd

from config.settings import settings
from src.analytics import rotation, stats, volatility
from src.data import nse_store
from src.risk.guard import risk_capital
from src.risk.protections import whole_trades

BENCH = "NIFTYBEES"
OHLC = ["open", "high", "low", "close"]
COLS = ["date", "symbol", "sid", "series", "isin", "turnover", "adj_factor", *OHLC]


class NoData(Exception):
    """Something the person can act on; the text is shown on the page."""


def is_etf(isin: pd.Series) -> pd.Series:
    """Fund units (NIFTY, gold and cash ETFs) have ISINs starting INF; company shares start INE."""
    return isin.astype(str).str.startswith("INF")


def _file(data_dir) -> Path:
    path = Path(data_dir or nse_store.DATA_DIR) / "prices.parquet"
    if not path.exists():
        raise NoData("No NSE price store yet. Run win\\nse_sync.ps1.")
    return path


def _read(path: Path, filters) -> pd.DataFrame:
    df = pd.read_parquet(path, columns=COLS, filters=filters)
    for c in OHLC:
        df[c] = df[c] * df["adj_factor"]
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values("date")


def history(symbols, data_dir=None) -> dict:
    """{symbol: daily bars indexed by date}, including the days before a rename. Unknown symbols are left out."""
    path = _file(data_dir)
    names = _read(path, [("symbol", "in", list(symbols))])
    if names.empty:
        return {}
    ids = names.groupby("symbol")["sid"].last().to_dict()      # latest holder of that name
    full = _read(path, [("sid", "in", list(ids.values()))])
    return {s: full[full["sid"] == i].drop_duplicates("date", keep="last").set_index("date")
            for s, i in ids.items()}


def share(symbol: str, data_dir=None) -> dict:
    symbol = symbol.strip().upper()
    found = history([symbol, BENCH], data_dir)
    if symbol not in found:
        raise NoData(f"{symbol or 'That symbol'} is not in the NSE store.")
    df, bench = found[symbol], found.get(BENCH)
    periods = []
    for years in (1, 3, 5):
        start = df.index[-1] - pd.DateOffset(years=years)
        if df.index[0] > start:                    # not listed that long
            continue
        close = df["close"][df.index >= start]
        row = stats.equity_report(close, None if bench is None else bench["close"])
        row.update(years=years, jumps=int((close.pct_change().abs() > 0.30).sum()))
        periods.append(row)
    cones = volatility.cones(df.reset_index(drop=True))
    close = df["close"][df.index >= df.index[-1] - pd.DateOffset(years=5)]
    market = None if bench is None else bench["close"].reindex(close.index).ffill()
    series = [{"date": str(d.date()), "share": round(float(c), 4),
               "nifty": None if market is None or pd.isna(market[d]) else round(float(market[d]), 4)}
              for d, c in close.items()]
    return {"symbol": symbol, "asof": str(df.index[-1].date()), "periods": periods,
            "cones": cones.to_dict("records"), "series": series}


def correlation(symbols, data_dir=None, sessions: int = 252) -> dict:
    wanted = list(dict.fromkeys(s.strip().upper() for s in symbols if s.strip()))[:10]
    if len(wanted) < 2:
        raise NoData("Enter at least two symbols.")
    found = history(wanted, data_dir)
    known = [s for s in wanted if s in found]
    if len(known) < 2:
        raise NoData("Fewer than two of those symbols are in the NSE store.")
    closes = pd.DataFrame({s: found[s]["close"] for s in known}).tail(sessions + 1)
    m = closes.pct_change(fill_method=None).corr(min_periods=60)
    return {"symbols": known, "matrix": [[None if pd.isna(v) else round(float(v), 2) for v in m[s]] for s in known],
            "missing": [s for s in wanted if s not in found]}


@lru_cache(maxsize=2)
def _rotation(path: Path, _stamp: float, top: int) -> dict:
    last = pd.read_parquet(path, columns=["date"])["date"].max()
    d = _read(path, [("date", ">=", last - pd.Timedelta(days=550))])
    bench = d[d["symbol"] == BENCH].drop_duplicates("date", keep="last").set_index("date")["close"]
    if bench.empty:
        raise NoData(f"{BENCH} is missing from the NSE store.")
    d = d[(d["series"] == "EQ") & ~is_etf(d["isin"])].drop_duplicates(["date", "sid"], keep="last")
    recent = d[d["date"] > sorted(d["date"].unique())[-64]]
    ids = recent.groupby("sid")["turnover"].median().nlargest(top).index
    d = d[d["sid"].isin(ids)]
    closes = d.pivot(index="date", columns="sid", values="close")
    closes.columns = d.groupby("sid")["symbol"].last().reindex(closes.columns).values
    bench = bench.reindex(closes.index)
    rows = rotation.latest(closes, bench).to_dict("records")
    strength, momentum = rotation.indicators(closes, bench)
    weekly = [i for i in range(-36, 0, 5)]                      # eight weekly points, the last one today
    for row in rows:
        s, m = strength[row["symbol"]].iloc[weekly], momentum[row["symbol"]].iloc[weekly]
        row["tail"] = [[round(float(a), 2), round(float(b), 2)] for a, b in zip(s, m) if pd.notna(a) and pd.notna(b)]
    return {"asof": str(pd.Timestamp(last).date()), "rows": rows}


def relative_rotation(data_dir=None, top: int = 200) -> dict:
    path = _file(data_dir)
    return _rotation(path, path.stat().st_mtime, top)


def paper(ledger: Path, data_dir=None) -> dict:
    """Scorecard of closed paper trades and 1-day risk of the open ones."""
    data = json.loads(Path(ledger).read_text(encoding="utf-8")) if Path(ledger).exists() else {}
    positions = data.get("positions", {})
    initial = data.get("initial_capital", settings.INITIAL_CAPITAL)
    try:
        found = history([BENCH, *positions], data_dir)
    except NoData:
        found = {}
    bench = found[BENCH]["close"] if BENCH in found else None
    card = stats.scorecard(whole_trades(data.get("closed_trades", []), positions), initial, bench)
    risk = None
    if positions:
        closes = pd.DataFrame({s: found[s]["close"] for s in positions if s in found})
        prices = {s: float(closes[s].dropna().iloc[-1]) for s in closes}
        values = {s: p["quantity"] * prices.get(s, p["entry_price"]) for s, p in positions.items()}
        capital = risk_capital(initial, data.get("cash", initial), positions, prices)
        risk = stats.portfolio_risk(values, closes) | {"open_value": sum(values.values()),
                                                       "daily_limit": capital * settings.MAX_DAILY_LOSS_PCT}
    return {"scorecard": card, "risk": risk, "positions": list(positions)}


@lru_cache(maxsize=2)
def _heatmap(path: Path, _stamp: float, top: int) -> dict:
    last = pd.read_parquet(path, columns=["date"])["date"].max()
    d = _read(path, [("date", ">=", last - pd.Timedelta(days=100))])
    d = d[(d["series"] == "EQ") & ~is_etf(d["isin"])]
    recent = d[d["date"] > sorted(d["date"].unique())[-21:][0]]
    turnover = recent.groupby("symbol")["turnover"].median().nlargest(top)
    found = history([*turnover.index], path.parent)
    rows = []
    for symbol, value in turnover.items():
        df = found.get(symbol)
        if df is None or df.index[-1] != last:          # suspended or renamed
            continue
        close = df["close"]
        change = {k: None if len(close) <= n else round(float(close.iloc[-1] / close.iloc[-1 - n] - 1) * 100, 2)
                  for k, n in (("1D", 1), ("1W", 5), ("1M", 21), ("1Y", 252))}
        rows.append({"symbol": symbol, "turnover": float(value), "change": change})
    return {"asof": str(pd.Timestamp(last).date()), "rows": rows}


def heatmap(data_dir=None, top: int = 60) -> dict:
    path = _file(data_dir)
    return _heatmap(path, path.stat().st_mtime, top)


@lru_cache(maxsize=2)
def _screener(path: Path, _stamp: float, top: int) -> dict:
    base = _heatmap(path, _stamp, top)
    last = pd.Timestamp(base["asof"])
    d = _read(path, [("date", ">=", last - pd.Timedelta(days=100))])
    d = d[d["series"] == "EQ"]
    found = history([r["symbol"] for r in base["rows"]], path.parent)
    rows = []
    for r in base["rows"]:
        close = found[r["symbol"]]["close"]
        traded = d[d["symbol"] == r["symbol"]].sort_values("date")["turnover"]
        usual = traded.tail(60).median()
        year = len(close) >= 252                    # no 52-week or 200-day figure for new listings
        rows.append({
            "symbol": r["symbol"], "price": round(float(close.iloc[-1]), 2),
            "week": r["change"]["1W"], "month": r["change"]["1M"], "year": r["change"]["1Y"],
            "below_high": round(float(1 - close.iloc[-1] / close.tail(252).max()) * 100, 1) if year else None,
            "above_200": bool(close.iloc[-1] > close.tail(200).mean()) if year else None,
            "surge": round(float(traded.tail(5).mean() / usual), 2) if usual > 0 else None,
        })
    return {"asof": base["asof"], "rows": rows}


def screener(data_dir=None, top: int = 300) -> dict:
    path = _file(data_dir)
    out = _screener(path, path.stat().st_mtime, top)
    # Outside the cache: prices grow old while the server keeps running.
    return {**out, "age_days": (pd.Timestamp.today().normalize() - pd.Timestamp(out["asof"])).days}
