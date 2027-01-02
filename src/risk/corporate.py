"""
Splits, bonuses and demergers on a paper holding, so that a changed share count is not booked as a crash.
Reads data/nse/actions.csv, written by win\\nse_sync.ps1.
"""
import csv
import time
from pathlib import Path

ACTIONS = Path(__file__).resolve().parents[2] / "data" / "nse" / "actions.csv"
UNEXPLAINED = 0.75      # a price this far under the stop is held for a person to check
UNEXPLAINED_STALE = 0.90    # the same, when the action list is old: catches bonuses down to about 1:9
STALE_DAYS = 4              # a Friday sync still counts on Monday, or Tuesday after a holiday
READABLE = ("applied", "future", "no_prices")


def stale(path: Path | None = None) -> bool:
    """True when the action list is missing or has not been rebuilt for STALE_DAYS."""
    path = path or ACTIONS
    return not path.exists() or time.time() - path.stat().st_mtime > STALE_DAYS * 86400


def pending(symbol: str, after: str, upto: str, path: Path = ACTIONS) -> tuple:
    """(factor, last ex-date) for actions with after < ex-date <= upto.
    (1.0, None): none. (None, ex-date): there is one but its ratio is not certain."""
    if not path.exists():
        return 1.0, None
    found, unsure, last = {}, False, None
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            day = row["ex_date"][:10]
            if row["symbol"] != symbol or not after < day <= upto or row["status"] == "not_needed":
                continue
            last = max(last or day, day)
            if row["status"] in READABLE and row["factor"]:
                found[(day, row["purpose"])] = float(row["factor"])
            else:
                unsure = True
    factor = 1.0
    for value in found.values():
        factor *= value
    return (None if unsure else factor), last
