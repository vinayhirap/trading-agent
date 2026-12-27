"""
Add older FII/DII days from a JSON or CSV file. NSE's feed gives only the latest day.

Columns or keys: date, fii_buy, fii_sell, fii_net, dii_buy, dii_sell, dii_net (Rs crore).
Buy and sell may be empty when net is given. Imported days never replace NSE or typed figures.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.analysis.fii_dii_tracker import FIIDIITracker, make_row  # noqa: E402

KEYS = ("fii_buy", "fii_sell", "fii_net", "dii_buy", "dii_sell", "dii_net")


def read(path: Path) -> list[dict]:
    text = path.read_text(encoding="utf-8-sig")
    if path.suffix.lower() == ".json":
        return json.loads(text)
    return list(csv.DictReader(text.splitlines()))


def run(path: Path) -> dict:
    tracker = FIIDIITracker()
    official = {r.date: r for r in tracker.rows() if r.source == "nse"}
    good, bad, clash, same = [], 0, [], 0
    for item in read(path):
        try:
            row = make_row(item.get("date"), *(item.get(k) for k in KEYS), "import")
        except (ValueError, AttributeError):
            bad += 1
            continue
        known = official.get(row.date)
        if known:
            if abs(known.fii_net_cr - row.fii_net_cr) > 1 or abs(known.dii_net_cr - row.dii_net_cr) > 1:
                clash.append(row.date)
            else:
                same += 1
        good.append(row)
    return {"stored": tracker.save(good), "rejected": bad, "match_nse": same, "differ_from_nse": clash}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file", type=Path)
    print(run(ap.parse_args().file))
