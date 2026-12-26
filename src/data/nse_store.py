"""
Daily NSE equity history, including stocks that were later delisted.

    raw files (data/nse/raw)  ->  build()  ->  data/nse/prices.parquet + actions.csv + quality.csv

Prices are adjusted for splits, consolidations and bonuses, and demergers are estimated from the
price gap. Dividends and rights are NOT adjusted. An action is applied only when the price gap on its ex-date agrees with it.
NSE restricts redistribution of this data: data/nse is ignored by git.
"""
import io
import re
import time
import zipfile
from datetime import date, timedelta
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from loguru import logger

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "nse"
ARCHIVES = "https://nsearchives.nseindia.com"
UDIFF_START = date(2024, 7, 8)          # NSE changed the bhavcopy format on this day
SERIES = ("EQ", "BE", "BZ")             # main board; SME series are left out
COLUMNS = ["date", "symbol", "series", "isin", "open", "high", "low", "close", "volume", "turnover"]
ACTION_COLUMNS = ["symbol", "ex_date", "purpose"]
# "SPL DIV" is a special dividend and "BONDS" are not a bonus
SPLIT_RE = re.compile(r"SPLT|SPLIT|SUB-?DIVISION|CONSOLIDAT|\bF\.?V\.? ?SPL")
BONUS_RE = re.compile(r"\bBON(?:US)?(?![A-Z])")

OLD_NAMES = dict(zip(["SYMBOL", "SERIES", "ISIN", "OPEN", "HIGH", "LOW", "CLOSE", "TOTTRDQTY", "TOTTRDVAL"],
                     COLUMNS[1:]))
UDIFF_NAMES = dict(zip(["TckrSymb", "SctySrs", "ISIN", "OpnPric", "HghPric", "LwPric", "ClsPric",
                        "TtlTradgVol", "TtlTrfVal"], COLUMNS[1:]))


def bhav_url(d: date) -> str:
    if d >= UDIFF_START:
        return f"{ARCHIVES}/content/cm/BhavCopy_NSE_CM_0_0_0_{d:%Y%m%d}_F_0000.csv.zip"
    month = d.strftime("%b").upper()
    return f"{ARCHIVES}/content/historical/EQUITIES/{d.year}/{month}/cm{d:%d}{month}{d.year}bhav.csv.zip"


def actions_url(d: date) -> str:
    return f"{ARCHIVES}/archives/equities/bhavcopy/pr/PR{d:%d%m%y}.zip"


# ── download ────────────────────────────────────────────────────────────────
class Blocked(RuntimeError):
    pass


def download(start: date, end: date, data_dir: Path = DATA_DIR, session=None, pause: float = 0.5) -> dict:
    """Fetch missing raw files. Safe to stop and run again."""
    raw = data_dir / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    absent_file = data_dir / "absent.txt"
    absent = set(absent_file.read_text().split()) if absent_file.exists() else set()
    if session is None:
        session = requests.Session()
        session.headers["User-Agent"] = "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"
    stats = {"downloaded": 0, "absent": 0, "failed": []}

    def fetch(url: str, path: Path) -> bool:
        if path.exists():
            return True
        if path.name in absent:
            return False
        try:
            r = session.get(url, timeout=30)
        except requests.RequestException as e:
            stats["failed"].append(f"{path.name}: {type(e).__name__}")
            return False
        time.sleep(pause)
        if r.status_code in (401, 403, 429):
            raise Blocked(f"NSE refused the request (HTTP {r.status_code}). Wait, then run again.")
        if r.status_code == 404:
            if (date.today() - day).days > 7:      # recent files may simply be late
                absent.add(path.name)
                stats["absent"] += 1
            return False
        if r.status_code != 200 or not r.content.startswith(b"PK"):
            stats["failed"].append(f"{path.name}: HTTP {r.status_code}, not a zip")
            return False
        part = path.with_suffix(".part")
        part.write_bytes(r.content)
        part.replace(path)
        stats["downloaded"] += 1
        return True

    day = start
    try:
        while day <= end:
            # weekends are tried too: NSE has held special sessions on them
            if fetch(bhav_url(day), raw / f"bhav_{day:%Y%m%d}.zip"):
                fetch(actions_url(day), raw / f"pr_{day:%Y%m%d}.zip")
            if day.day == 1:
                logger.info(f"NSE download: {day:%b %Y} | files {stats['downloaded']}")
            day += timedelta(days=1)
    finally:
        absent_file.write_text("\n".join(sorted(absent)))
    return stats


# ── parse ───────────────────────────────────────────────────────────────────
def _member(path: Path, wanted) -> bytes | None:
    with zipfile.ZipFile(path) as z:
        name = next((n for n in z.namelist() if wanted(Path(n).name.lower())), None)
        return z.read(name) if name else None


def parse_bhav(path: Path, day: date) -> pd.DataFrame:
    df = pd.read_csv(io.BytesIO(_member(path, lambda n: n.endswith(".csv"))), dtype=str)
    df.columns = df.columns.str.strip()
    df = df.rename(columns=UDIFF_NAMES if "TckrSymb" in df.columns else OLD_NAMES)
    for c in ("symbol", "series", "isin"):
        df[c] = df[c].str.strip()
    df = df[df["series"].isin(SERIES)].copy()
    for c in COLUMNS[4:]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["date"] = pd.Timestamp(day)
    return df[COLUMNS]


def parse_actions(path: Path) -> pd.DataFrame:
    """Corporate actions from the bc*.csv file inside the daily PR zip."""
    body = _member(path, lambda n: n.startswith("bc") and n.endswith(".csv"))
    if not body:
        return pd.DataFrame(columns=ACTION_COLUMNS)
    lines = [ln.rstrip() for ln in body.decode("utf-8", errors="replace").splitlines() if ln.strip()]
    head = [h.strip() for h in lines[0].split(",")]
    i_sym, i_ex, i_why = head.index("SYMBOL"), head.index("EX_DT"), head.index("PURPOSE")
    rows, bad_dates = [], 0
    for ln in lines[1:]:
        f = ln.split(",")
        if len(f) < len(head):
            continue
        extra = len(f) - len(head)
        if extra:                     # an unquoted comma in the company name or in the purpose
            f = next((g for g in (f[:2] + [",".join(f[2:3 + extra])] + f[3 + extra:],
                                  f[:i_why] + [",".join(f[i_why:])])
                      if pd.notna(_date(g[i_ex]))), f)
        ex = _date(f[i_ex])
        if pd.isna(ex) and f[i_ex].strip():
            bad_dates += 1
        if pd.notna(ex):
            rows.append((f[i_sym].strip(), ex, f[i_why].strip()))
    if bad_dates:
        logger.warning(f"{path.name}: {bad_dates} corporate action rows have an unknown date format")
    return pd.DataFrame(rows, columns=ACTION_COLUMNS)


def _date(text: str):
    text = text.strip()
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):            # current files
        return pd.to_datetime(text, format="%Y-%m-%d", errors="coerce")
    if not re.fullmatch(r"\d{1,2}[-/ ](\d{2}|[A-Za-z]{3})[-/ ]\d{2,4}", text):
        return pd.NaT
    return pd.to_datetime(text, dayfirst=True, errors="coerce")


def price_factor(purpose: str) -> float | None:
    """
    Factor for prices BEFORE the ex-date. 1.0 = nothing to adjust, None = a split or bonus
    whose terms could not be read.
    """
    text = purpose.upper()
    factor = 1.0
    split = SPLIT_RE.search(text)
    if split:
        m = re.search(r"(\d+(?:\.\d+)?)[^\d]*?TO\s*(?:RS|RE)?\.?\s*(\d+(?:\.\d+)?)", text[split.start():])
        if not m or float(m[1]) <= 0 or float(m[2]) <= 0:
            return None
        factor *= float(m[2]) / float(m[1])
    if BONUS_RE.search(text) and not re.search(r"DEBENT|PREF|NCD|NCRPS|DVR", text):
        m = re.search(r"\bBON[A-Z]*[^\d]*?(\d+)\s*:\s*(\d+)", text)
        if not m or int(m[1]) + int(m[2]) == 0 or int(m[2]) == 0:
            return None
        factor *= int(m[2]) / (int(m[1]) + int(m[2]))
    return factor


def manual_actions(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """
    Corporate actions exported from nseindia.com (or typed by hand) into data/nse/manual/*.csv.
    They fill what the daily files cut short or leave out. Needs symbol, ex-date and purpose columns.
    """
    frames = [pd.DataFrame(columns=ACTION_COLUMNS)]
    for path in sorted((data_dir / "manual").glob("*.csv")):
        df = pd.read_csv(path, dtype=str, encoding="utf-8-sig")
        df.columns = [re.sub(r"[^a-z]", "", c.lower()) for c in df.columns]
        if not {"symbol", "exdate", "purpose"} <= set(df.columns):
            raise ValueError(f"{path.name}: needs SYMBOL, EX-DATE and PURPOSE columns")
        df = df.assign(ex_date=df["exdate"].fillna("").map(_date)).dropna(subset=["symbol", "ex_date", "purpose"])
        frames.append(df.assign(symbol=df["symbol"].str.strip())[ACTION_COLUMNS])
    return pd.concat([f for f in frames if len(f)] or frames[:1], ignore_index=True)


# ── build ───────────────────────────────────────────────────────────────────
def assign_ids(prices: pd.DataFrame, max_gap_days: int = 30) -> pd.Series:
    """
    One id per security across renames (same ISIN) and face-value splits (new ISIN, same symbol).
    A symbol reused after a long gap is treated as a different company.
    """
    spans = prices.groupby(["symbol", "isin"])["date"].agg(["min", "max"]).reset_index()
    parent: dict = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for row in spans.itertuples():
        parent[find(("p", row.symbol, row.isin))] = find(("i", row.isin))
    for _, g in spans.sort_values("min").groupby("symbol"):
        prev = None
        for row in g.itertuples():
            if prev is not None and (row.min - prev.max).days <= max_gap_days:
                parent[find(("i", row.isin))] = find(("i", prev.isin))
            prev = row
    ids: dict = {}
    keys = {(r.symbol, r.isin): ids.setdefault(find(("i", r.isin)), len(ids)) for r in spans.itertuples()}
    return pd.Series([keys[k] for k in zip(prices["symbol"], prices["isin"])], index=prices.index)


def adjust(prices: pd.DataFrame, actions: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Add adj_factor to prices and a status to each split or bonus:
    applied, not_needed (already covered that day), unconfirmed (gap disagrees),
    unreadable, no_prices (symbol not stored), future, or estimated (demerger).
    """
    prices = prices.sort_values(["sid", "date"]).reset_index(drop=True)
    prices["adj_factor"] = 1.0
    log = []
    by_symbol = {s: g[["date", "sid"]].sort_values("date") for s, g in prices.groupby("symbol")}
    by_sid = {s: g for s, g in prices.groupby("sid")}
    # actions of one company on one day move the price together
    events: dict = {}
    demergers: set = set()
    for a in actions.sort_values("ex_date").itertuples():
        factor = price_factor(a.purpose)
        text = a.purpose.upper()
        if factor == 1.0:
            if "DEMERG" in text:
                demergers.add((a.symbol, a.ex_date))
            continue
        key = (bool(SPLIT_RE.search(text)), bool(BONUS_RE.search(text)),
               None if factor is None else round(factor, 6))
        # each daily file repeats upcoming actions, so keep one of each
        events.setdefault((a.symbol, a.ex_date), {}).setdefault(key, (a.purpose, factor))

    last_day = prices["date"].max()
    for (symbol, ex_date), found in events.items():
        rows = list(found.values())
        known = [i for i, (_, f) in enumerate(rows) if f is not None]
        gap, used, status = np.nan, (), "future" if ex_date > last_day else "no_prices"
        named = by_symbol.get(symbol)
        if named is not None and known:
            near = named[(named["date"] - ex_date).abs() <= pd.Timedelta(days=15)]
            if len(near):
                g = by_sid[near["sid"].iloc[-1]]
                before, after = g[g["date"] < ex_date], g[g["date"] >= ex_date]
                if len(before) and len(after):
                    gap = after["open"].iloc[0] / before["close"].iloc[-1]
                    # the set of actions whose combined factor is closest to the price gap
                    choices = [c for n in range(1, len(known) + 1) for c in combinations(known, n)]
                    best = min(choices, key=lambda c: abs(np.log(gap / np.prod([rows[i][1] for i in c]))))
                    total = float(np.prod([rows[i][1] for i in best]))
                    status = "unconfirmed"
                    if 0.75 <= gap / total <= 1.33:
                        used = best
                        prices.loc[before.index, "adj_factor"] *= total
        for i, (purpose, factor) in enumerate(rows):
            if factor is None:
                state = "not_needed" if used else "unreadable"
            elif used:
                state = "applied" if i in used else "not_needed"
            else:
                state = status
            log.append((symbol, ex_date, purpose, factor, gap, state))
    log = pd.DataFrame(log, columns=["symbol", "ex_date", "purpose", "factor", "gap", "status"])

    # NSE sometimes moves an ex-date and both dates stay in the files
    done = log[log["status"] == "applied"]
    for i, r in log[log["status"] == "unconfirmed"].iterrows():
        twin = done[(done["symbol"] == r["symbol"]) & ((done["ex_date"] - r["ex_date"]).abs().dt.days <= 15)]
        if np.isclose(twin["factor"].astype(float), r["factor"]).any():
            log.loc[i, "status"] = "not_needed"

    # A demerger has no stated ratio: the fall at the open is taken as the value that left
    extra = []
    for symbol, ex_date in sorted(demergers):
        named = by_symbol.get(symbol)
        if named is None:
            continue
        near = named[(named["date"] - ex_date).abs() <= pd.Timedelta(days=15)]
        if not len(near):
            continue
        g = by_sid[near["sid"].iloc[-1]]
        before, after = g[g["date"] < ex_date], g[g["date"] >= ex_date]
        if len(before) and len(after):
            gap = after["open"].iloc[0] / before["close"].iloc[-1]
            if 0.2 < gap < 0.95:
                prices.loc[before.index, "adj_factor"] *= gap
                extra.append((symbol, ex_date, "DEMERGER", gap, gap, "estimated"))
    if extra:
        log = pd.concat([log, pd.DataFrame(extra, columns=log.columns)], ignore_index=True)
    return prices, log


def check(prices: pd.DataFrame, actions: pd.DataFrame) -> pd.DataFrame:
    """Rows a person should look at before trusting a backtest."""
    out = []
    ratio = (prices["close"] * prices["adj_factor"]).groupby(prices["sid"]).pct_change() + 1
    for r, x in zip(prices[(ratio < 0.65) | (ratio > 1.5)].itertuples(), ratio[(ratio < 0.65) | (ratio > 1.5)]):
        out.append(("price_jump", r.symbol, r.date, f"adjusted close moved x{x:.2f}"))
    bad = prices[(prices["low"] <= 0) | (prices["high"] < prices[["open", "close", "low"]].max(axis=1))
                 | (prices["low"] > prices[["open", "close"]].min(axis=1))]
    out += [("bad_ohlc", r.symbol, r.date, "open/high/low/close disagree") for r in bad.itertuples()]
    for r in actions[actions["status"].isin(["unconfirmed", "unreadable"])].itertuples():
        out.append((f"action_{r.status}", r.symbol, r.ex_date, r.purpose))
    days = pd.DatetimeIndex(sorted(prices["date"].unique()))
    for a, b in zip(days[:-1], days[1:]):
        if (b - a).days > 5:
            out.append(("missing_days", "", a, f"no file until {b:%Y-%m-%d}"))
    return pd.DataFrame(out, columns=["issue", "symbol", "date", "detail"])


def build(data_dir: Path = DATA_DIR) -> dict:
    raw = data_dir / "raw"
    frames, actions = [], [pd.DataFrame(columns=ACTION_COLUMNS)]
    for path in sorted(raw.glob("bhav_*.zip")):
        day = pd.to_datetime(path.stem[-8:], format="%Y%m%d").date()
        try:
            frames.append(parse_bhav(path, day))
        except Exception as e:
            logger.error(f"{path.name}: {e}. Delete it and download again.")
            raise
    if not frames:
        raise FileNotFoundError(f"No bhavcopy files in {raw}. Run the download first.")
    logger.info(f"Building from {len(frames)} days of prices. This takes a few minutes.")
    for path in sorted(raw.glob("pr_*.zip")):
        try:
            actions.append(parse_actions(path))
        except Exception as e:
            logger.warning(f"{path.name}: corporate actions not read ({e})")
    prices = pd.concat(frames, ignore_index=True).drop_duplicates(["date", "symbol", "series"])
    prices["sid"] = assign_ids(prices)
    actions.append(manual_actions(data_dir))
    acts = pd.concat([a for a in actions if len(a)] or actions[:1], ignore_index=True)
    acts["ex_date"] = pd.to_datetime(acts["ex_date"])
    prices, log = adjust(prices, acts)
    issues = check(prices, log)
    prices.to_parquet(data_dir / "prices.parquet", index=False)
    log.to_csv(data_dir / "actions.csv", index=False)
    issues.to_csv(data_dir / "quality.csv", index=False)
    return {"rows": len(prices), "securities": int(prices["sid"].nunique()),
            "from": str(prices["date"].min().date()), "to": str(prices["date"].max().date()),
            "actions": log["status"].value_counts().to_dict(),
            "issues": issues["issue"].value_counts().to_dict()}


def load_prices(adjusted: bool = True, data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Long table, one row per security per day. `sid` stays the same across renames."""
    df = pd.read_parquet(data_dir / "prices.parquet")
    if adjusted:
        for c in ("open", "high", "low", "close"):
            df[c] = df[c] * df["adj_factor"]
        df["volume"] = df["volume"] / df["adj_factor"]
    return df
