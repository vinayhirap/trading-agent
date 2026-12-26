"""
Test the model honestly. Save it for the dashboard ONLY if it passes.

    python scripts/train_validated.py                 # equity
    python scripts/train_validated.py --trade-value 8000
"""
import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib
import lightgbm as lgb
import pandas as pd
from loguru import logger

from run_pipeline_v3 import ASSET_CONFIG
from src.data.manager import DataManager
from src.data.models import Interval
from src.features.model_features import FEATURE_SCHEMA, build_model_features
from src.research.validation import HORIZON, buy_threshold, judge, trade_table, walk_forward


def make_model():
    return lgb.LGBMClassifier(n_estimators=200, num_leaves=15, learning_rate=0.02,
                              min_child_samples=200, subsample=0.8, subsample_freq=1,
                              colsample_bytree=0.7, reg_lambda=5.0, random_state=42, verbosity=-1)


def fetch(dm, symbol: str, days: int) -> pd.DataFrame:
    """Yahoo fails now and then and works on the next try."""
    for attempt in range(3):
        df = dm.get_ohlcv(symbol, Interval.D1, days_back=days, force_refresh=True)
        if not df.empty:
            break
        if attempt < 2:
            time.sleep(5 * (attempt + 1))
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=2500)
    ap.add_argument("--trade-value", type=float, default=3000.0,
                    help="rupees per trade; small trades lose more to fixed charges")
    args = ap.parse_args()

    dm = DataManager()
    market = fetch(dm, "NIFTY50", args.days)
    if market.empty:
        sys.exit("Could not download NIFTY50 data. Check your internet connection.")

    frames, features = [], None
    for sym in ASSET_CONFIG["equity"]["symbols"]:
        df = fetch(dm, sym, args.days)
        # never learn from a candle that is still forming
        if not df.empty:
            df = df[df.index.tz_convert("Asia/Kolkata").date < datetime.now().date()]
        if len(df) < 400:
            logger.warning(f"{sym}: only {len(df)} bars, skipped")
            continue
        f = build_model_features(df, market_df=market)
        atr = pd.concat([df["high"] - df["low"], (df["high"] - df["close"].shift()).abs(),
                         (df["low"] - df["close"].shift()).abs()], axis=1).max(axis=1).rolling(14).mean()
        t = trade_table(df, atr, args.trade_value, market)
        features = features or list(f.columns)
        frames.append(t.join(f.iloc[200:], on="date", how="inner"))

    if not frames:
        sys.exit("No usable data.")
    data = pd.concat(frames, ignore_index=True).sort_values("date")
    result = judge(walk_forward(data, features, make_model))
    result.update(run_at=datetime.now().isoformat(timespec="seconds"), symbols=len(frames),
                  horizon_days=HORIZON, trade_value=args.trade_value)
    (ROOT / "data" / "edge_report.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))

    path = ROOT / "models" / "ensemble_equity.pkl"
    if not result["passed"]:
        if path.exists() and joblib.load(path).get("feature_schema") == FEATURE_SCHEMA:
            path.unlink()  # an earlier pass no longer holds
        print("\nFAILED: no reliable edge after charges. No model saved. Do not trade on ML signals.")
        return

    model = make_model().fit(data[features], data["hit"])
    threshold = buy_threshold(model, data, features)
    joblib.dump({"buy_model": model, "threshold": threshold,
                 "feature_cols": features, "feature_schema": FEATURE_SCHEMA}, path)
    print("\nPASSED the historical test. Next step is 2 to 3 months of PAPER trading, not real money.")


if __name__ == "__main__":
    main()
