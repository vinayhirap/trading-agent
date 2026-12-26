"""
Delivery % and trade counts for the days after the history snapshot ends.

The models were trained with them and the local price store does not keep them, so they are read
from NSE's daily "full bhavcopy". A day that cannot be fetched stays empty and the page says so.
"""
import io
import time
from datetime import date
from pathlib import Path

import pandas as pd
import requests

from src.data import nse_store

ROOT = Path(__file__).resolve().parents[2]
DELIVERY = ROOT / "data" / "ml" / "delivery"
NEEDED = ["SYMBOL", "SERIES", "DATE1", "NO_OF_TRADES", "DELIV_PER"]


def url(day: date) -> str:
    return f"{nse_store.ARCHIVES}/products/content/sec_bhavdata_full_{day:%d%m%Y}.csv"


def parse(text: str) -> pd.DataFrame:
    df = pd.read_csv(io.StringIO(text), skipinitialspace=True, dtype=str)
    df.columns = df.columns.str.strip()
    missing = [c for c in NEEDED if c not in df.columns]
    if missing:
        raise ValueError(f"not a delivery file, missing {missing}")
    return pd.DataFrame({"symbol": df["SYMBOL"].str.strip(), "series": df["SERIES"].str.strip(),
                         "date": pd.to_datetime(df["DATE1"].str.strip(), format="%d-%b-%Y"),
                         "trades": pd.to_numeric(df["NO_OF_TRADES"], errors="coerce"),
                         "deliv_pct": pd.to_numeric(df["DELIV_PER"], errors="coerce")})   # "-" becomes empty


def update(days, folder: Path = DELIVERY, session=None, pause: float = 0.5, log=print) -> dict:
    """Fetch the files not yet saved. Safe to run again; stops if NSE refuses."""
    folder.mkdir(parents=True, exist_ok=True)
    if session is None:
        session = requests.Session()
        session.headers["User-Agent"] = "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"
    stats = {"downloaded": 0, "failed": 0}
    for day in sorted(days):
        path = folder / f"{day:%Y%m%d}.csv"
        if path.exists():
            continue
        try:
            r = session.get(url(day), timeout=30)
            if r.status_code in (401, 403, 429):
                log(f"NSE refused delivery files (HTTP {r.status_code}). Trying again next run.")
                break
            if r.status_code != 200:
                raise ValueError(f"HTTP {r.status_code}")
            parse(r.text)                                   # never save an error page
            part = path.with_suffix(".part")
            part.write_text(r.text, encoding="utf-8")
            part.replace(path)
            stats["downloaded"] += 1
        except (requests.RequestException, ValueError) as e:
            stats["failed"] += 1
            log(f"Delivery file {day:%Y-%m-%d}: {e}")
        time.sleep(pause)
    return stats


def days_needed(snapshot: Path, store_dir: Path = nse_store.DATA_DIR) -> list:
    """Trading days the store has and the snapshot does not."""
    prices, index = store_dir / "prices.parquet", snapshot / "indices" / "nifty_50.parquet"
    if not prices.exists() or not index.exists():
        return []
    last = pd.read_parquet(index, columns=["date"])["date"].max()
    days = pd.read_parquet(prices, columns=["date"])["date"]
    return sorted(days[days > last].unique().astype("datetime64[us]").tolist())


def load(folder: Path = DELIVERY) -> dict:
    """{symbol: frame indexed by (date, series)}."""
    frames = [parse(p.read_text(encoding="utf-8")) for p in sorted(folder.glob("*.csv"))]
    if not frames:
        return {}
    every = pd.concat(frames, ignore_index=True).drop_duplicates(["symbol", "date", "series"])
    return {s: g.set_index(["date", "series"])[["trades", "deliv_pct"]] for s, g in every.groupby("symbol")}


def fill(df: pd.DataFrame, extra: pd.DataFrame) -> pd.DataFrame:
    """Fill empty trades and deliv_pct only; values already there are kept."""
    found = extra.reindex(pd.MultiIndex.from_arrays([df["date"], df["series"]]))
    for c in ("trades", "deliv_pct"):
        df[c] = df[c].astype(float).fillna(pd.Series(found[c].to_numpy(float), index=df.index))
    return df
