"""Rebuild the planetary-window model: python scripts/astro_slots.py <folder of 1-minute NIFTY CSV files>"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.astro import slots  # noqa: E402

files = sorted(Path(sys.argv[1]).rglob("*.csv"))
data = pd.concat(pd.read_csv(f, parse_dates=["Timestamp"]) for f in files).set_index("Timestamp").sort_index()
data.columns = data.columns.str.lower()
model = slots.train(data)
slots.MODEL.write_text(json.dumps(model), encoding="utf-8")
print(json.dumps({"test": model["test"], "effects": model["effects"]}, indent=1))
