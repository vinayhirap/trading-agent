"""
Test the dip rule in docs/notes/dip_rule.md on every main-board share.    python scripts/dip_rule.py
Needs the history snapshot used by the models (data/ml).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import pandas as pd

from rule_lab_daily import MIN_VALUE, STAKE, net_return, summarise

STOP = 0.06
MAX_HOLD = 10
CONTROL_HOLD = 5
CONTROL_EVERY = 5          # every fifth eligible day: enough for an average, quicker to run


def rsi(close: pd.Series, n: int = 2) -> pd.Series:
    move = close.diff()
    up = move.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    down = (-move.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    return 100 * up / (up + down)


def prepare(df: pd.DataFrame):
    df = df.reset_index(drop=True)
    close = df["close"]
    liquid = (close * df["volume"]).rolling(60).median().shift().to_numpy() >= MIN_VALUE
    quoted = (df["raw_close"].fillna(close) if "raw_close" in df else close).to_numpy(float)
    uptrend = (close > close.rolling(200).mean()).to_numpy()
    return df, liquid & uptrend & (quoted <= STAKE)


def dips(df: pd.DataFrame) -> list:
    """(entry date, net return). Decide on a close, act at the next open; the stop is checked first."""
    df, eligible = prepare(df)
    o, low, c = (df[k].to_numpy(float) for k in ("open", "low", "close"))
    average = df["close"].rolling(5).mean().to_numpy()
    strength = rsi(df["close"]).to_numpy()
    out, free_from = [], 0
    for i in range(200, len(df) - 1):
        if i < free_from or not eligible[i] or not strength[i] < 10:
            continue
        entry, j = o[i + 1], i + 1
        if not entry > 0:
            continue
        stop, exit_ = entry * (1 - STOP), None
        while j < len(df):
            if low[j] <= stop:
                exit_ = min(o[j], stop) if j > i + 1 else stop      # a gap through the stop fills at the open
                break
            if (c[j] > average[j] or j - i >= MAX_HOLD) and j + 1 < len(df):
                j += 1
                exit_ = o[j]
                break
            j += 1
        if exit_ is None:                       # still open, or delisted: last price
            j, exit_ = len(df) - 1, c[-1]
        r = net_return(entry, exit_)
        if np.isfinite(r):
            out.append((df["date"].iloc[i + 1], r))
        free_from = j
    return out


def control(df: pd.DataFrame) -> list:
    """What any day in the same uptrends would have made."""
    df, eligible = prepare(df)
    o = df["open"].to_numpy(float)
    out = []
    for i in np.flatnonzero(eligible)[::CONTROL_EVERY]:
        sell = i + 1 + CONTROL_HOLD
        if sell < len(df) and o[i + 1] > 0:
            r = net_return(o[i + 1], o[sell])
            if np.isfinite(r):
                out.append((df["date"].iloc[i + 1], r))
    return out


def verdict(rule: list, base: list) -> dict:
    """Both halves are split at the rule's middle date, so rule and control cover the same days."""
    r = summarise(rule)
    if r["trades"] < 100:
        return {**r, "pass": False, "why": "fewer than 100 trades"}
    middle = sorted(d for d, _ in rule)[len(rule) // 2]
    mean = lambda rows: 100 * float(np.mean([x for _, x in rows])) if rows else float("nan")
    halves = [mean([t for t in base if t[0] < middle]), mean([t for t in base if t[0] >= middle])]
    mine = [r["first_half_pct"], r["second_half_pct"]]
    made = all(m is not None and m > 0 for m in mine)
    beat = all(m is not None and m > h for m, h in zip(mine, halves))
    why = "passed" if made and beat else "lost money in a half" if not made else "no better than any uptrend day"
    return {**r, "control_first_half_pct": round(halves[0], 3), "control_second_half_pct": round(halves[1], 3),
            "pass": made and beat, "why": why}


def main() -> None:
    from src.ml.data import SNAPSHOT, stocks
    if not (SNAPSHOT / "symbol_master.parquet").exists():
        sys.exit("No history snapshot. Run win\\ml.ps1 first.")
    rule, base = [], []
    for _, _, df in stocks():
        if len(df) > 260:
            rule += dips(df)
            base += control(df)
    result = verdict(rule, base)
    print(result)
    print("PASS: test it as a 3-position portfolio next." if result["pass"] else "FAIL: do not trade it or adjust it.")
    (ROOT / "data" / "dip_rule.json").write_text(json.dumps(result, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
