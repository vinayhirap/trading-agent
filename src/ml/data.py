"""Daily NSE history: the 2005+ snapshot (delisted stocks included), extended by the local NSE store."""
import shutil
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import nse_store
from src.ml import delivery

ROOT = Path(__file__).resolve().parents[2]
SNAPSHOT = ROOT / "data" / "nse_full"
URL = "https://codeload.github.com/ancap97/NSEDATA4ME/zip/refs/heads/data"   # third party, unofficial
COLS = ["date", "series", "open", "high", "low", "close", "volume", "turnover", "trades", "deliv_pct", "adj_factor"]


def fetch(dest: Path = SNAPSHOT) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.parent / "nse_full.zip"
    print("Downloading about 400 MB ...")
    urllib.request.urlretrieve(URL, tmp)
    with zipfile.ZipFile(tmp) as z:
        for name in z.namelist():
            rel = name.split("/data/", 1)[-1] if "/data/" in name else ""
            if not rel or name.endswith("/") or ".." in rel:
                continue
            out = dest / rel
            out.parent.mkdir(parents=True, exist_ok=True)
            with z.open(name) as src, open(out, "wb") as dst:
                shutil.copyfileobj(src, dst)
    tmp.unlink()


def _recent(data_dir: Path) -> pd.DataFrame:
    if not (data_dir / "prices.parquet").exists():
        return pd.DataFrame()
    return nse_store.load_prices(data_dir=data_dir)


def demergers(snapshot: Path, store_dir: Path) -> dict:
    """Demergers the snapshot missed: {symbol: [(ex_date, factor, snapshot_move)]}.

    Taken from data/nse/snapshot_check.csv (scripts/nse_snapshot_check.py). A row counts only if the
    snapshot fell more than the store, the store's move is ordinary, and NSE lists a scheme of
    arrangement then. Other disagreements are splits or bonuses where the store is the side that is off.
    """
    found, actions = store_dir / "snapshot_check.csv", snapshot / "actions" / "actions.parquet"
    if not found.exists() or not actions.exists():
        return {}
    rows = pd.read_csv(found, parse_dates=["date"])
    rows = rows[(rows["issue"] == "adjusted_move") & (rows["snapshot"] < rows["store"])
                & rows["store"].between(0.7, 1.25)]
    acts = pd.read_parquet(actions, columns=["symbol", "ex_date", "type"])
    schemes = acts[acts["type"] == "SCHEME"]
    out = {}
    for r in rows.itertuples():
        near = (schemes["symbol"] == r.symbol) & ((pd.to_datetime(schemes["ex_date"]) - r.date).abs().dt.days <= 7)
        if near.any():
            out.setdefault(r.symbol, []).append((r.date, r.snapshot / r.store, r.snapshot))
    return out


def adjust_demergers(df: pd.DataFrame, events: list) -> int:
    """Scale prices before each ex-date, in place. Skips a date the snapshot has since corrected."""
    done = 0
    for day, factor, seen in events:
        at = df.index[df["date"] == day]
        if not len(at) or at[0] == 0:
            continue
        i = at[0]
        if abs(df.at[i, "close"] / df.at[i - 1, "close"] / seen - 1) > 0.01:
            continue
        before = df.index < i
        for c in ("open", "high", "low", "close"):
            df.loc[before, c] *= factor
        df.loc[before, "volume"] /= factor
        done += 1
    return done


def splice(old: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    """Append newer rows. Old prices are rescaled on the last shared day, so a later split leaves no gap."""
    if new.empty:
        return old
    last = old["date"].iloc[-1]
    later = new[new["date"] > last]
    if "adj_factor" in new and "raw_close" in old:
        later = later.assign(raw_close=later["close"] / later["adj_factor"])
    if later.empty:
        return old
    shared = new[new["date"] == last]
    if shared.empty:            # no overlap: the basis is unknown, so do not join
        return old
    k = float(shared["close"].iloc[0]) / float(old["close"].iloc[-1])
    old = old.copy()
    for c in ("open", "high", "low", "close"):
        old[c] = old[c] * k
    old["volume"] = old["volume"] / k
    later = later.reindex(columns=old.columns).dropna(axis=1, how="all")    # absent columns become NaN anyway
    return pd.concat([old, later], ignore_index=True)


def stocks(snapshot: Path = SNAPSHOT, store_dir: Path = nse_store.DATA_DIR,
           delivery_dir: Path = delivery.DELIVERY):
    """Yield (symbol, status, adjusted daily frame) for every main-board security."""
    master = pd.read_parquet(snapshot / "symbol_master.parquet")
    master = master[~master["is_sme"].astype(bool)]
    recent = _recent(store_dir)
    missed = demergers(snapshot, store_dir)
    extra = delivery.load(delivery_dir)
    by_symbol = dict(tuple(recent.groupby("symbol"))) if len(recent) else {}
    files = {p.stem.lower(): p for p in (snapshot / "store").glob("*.parquet")}
    for row in master.itertuples():
        path = files.get(str(row.key).lower())
        if path is None:
            continue
        df = pd.read_parquet(path, columns=COLS).sort_values("date").reset_index(drop=True)
        for c in ("open", "high", "low", "close"):
            df[c] = df[c] / df["adj_factor"]
        df["volume"] = df["volume"] * df["adj_factor"]
        df["raw_close"] = df["close"] * df["adj_factor"]     # the price actually quoted that day
        df = df.drop(columns="adj_factor")
        df.attrs["demergers"] = adjust_demergers(df, missed.get(row.symbol, []))
        new = by_symbol.get(row.symbol)
        if new is not None:
            applied = df.attrs["demergers"]
            df = splice(df, new.sort_values("date"))
            df.attrs["demergers"] = applied
        if row.symbol in extra:
            df = delivery.fill(df, extra[row.symbol])
        yield row.symbol, row.status, df


def nifty_total_return(snapshot: Path = SNAPSHOT) -> pd.Series:
    """NIFTY 50 price index plus its published dividend yield: a close stand-in for the TR index."""
    d = pd.read_parquet(snapshot / "indices" / "nifty_50.parquet").sort_values("date").set_index("date")
    ret = d["close"].pct_change().fillna(0) + d["div_yield"].ffill().fillna(1.2) / 100 / 250
    return (1 + ret).cumprod().astype(float)
