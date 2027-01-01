"""Save the NIFTY and BANKNIFTY option chains, so the open-interest rules can be tested later.

    python scripts/oi_log.py            save one snapshot (only while the market is open)
    python scripts/oi_log.py --check    fetch and print, save nothing, any time
"""
from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.analysis.options_oi import OptionsOIAnalyzer, StrikeData
from src.utils.market_hours import MarketHours

OUT = ROOT / "data" / "options"
SYMBOLS = ("NIFTY", "BANKNIFTY")
STRIKES_EACH_SIDE = 40
HEAD = ["time", "expiry", "spot", "atm"] + [f for f in StrikeData.__dataclass_fields__ if f != "is_atm"]


def run(out: Path = OUT, analyzer=None, symbols=SYMBOLS, market_open=None) -> int:
    if market_open is None:
        market_open = MarketHours().is_nse_tradeable()
    if not market_open:
        print("Market closed: nothing saved.")
        return 0
    analyzer = analyzer or OptionsOIAnalyzer()
    out.mkdir(parents=True, exist_ok=True)
    failed = 0
    for symbol in symbols:
        for expiry_index in (0, 1):
            chain = analyzer.get_chain(symbol, n_strikes=STRIKES_EACH_SIDE,
                                       expiry_index=expiry_index, force_refresh=True)
            now = datetime.now()
            if not chain or not chain.strikes:
                failed += 1
                with (out / "failures.log").open("a", encoding="utf-8") as f:
                    f.write(f"{now:%Y-%m-%d %H:%M} {symbol} expiry {expiry_index}: no chain from NSE\n")
                print(f"{symbol} expiry {expiry_index}: FAILED")
                continue
            path = out / f"{symbol}_{now:%Y-%m}.csv"
            new = not path.exists()
            head = HEAD
            if not new:     # keep the file's own columns, so rows stay aligned after a field is added
                with path.open(newline="", encoding="utf-8") as f:
                    head = next(csv.reader(f), HEAD)
            with path.open("a", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, head, extrasaction="ignore")
                if new:
                    writer.writeheader()
                for strike in chain.strikes:
                    writer.writerow({"time": chain.fetched_at, "expiry": chain.expiry,
                                     "spot": chain.spot_price, "atm": chain.atm_strike, **asdict(strike)})
            print(f"{symbol} {chain.expiry}: {len(chain.strikes)} strikes saved")
    return 1 if failed else 0


def check() -> int:
    analyzer = OptionsOIAnalyzer()
    failed = 0
    for symbol in SYMBOLS:
        chain = analyzer.get_chain(symbol, force_refresh=True)
        if chain:
            print(f"{symbol}: OK, expiry {chain.expiry}, spot {chain.spot_price:.0f}, {len(chain.strikes)} strikes")
        else:
            failed += 1
            print(f"{symbol}: FAILED (see the warning above)")
    return 1 if failed else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    sys.exit(check() if parser.parse_args().check else run())
