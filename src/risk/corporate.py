"""
Splits, bonuses and demergers on a paper holding, so that a changed share count is not booked as a crash.
Reads data/nse/actions.csv, written by win\\nse_sync.ps1.
"""
import csv
from pathlib import Path

ACTIONS = Path(__file__).resolve().parents[2] / "data" / "nse" / "actions.csv"
UNEXPLAINED = 0.75      # a price this far under the stop is held for a person to check
READABLE = ("applied", "future", "no_prices")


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
