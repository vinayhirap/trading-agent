"""
Compare momentum, breakout and 200-day trend rules with NIFTY 50 (dividends included).

    python scripts/baselines.py                 # NSE store + month-end universe (run nse_sync first)
    python scripts/baselines.py --source yahoo  # quick look on today's large caps; can never pass
"""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd

from config.settings import settings
from src.research import data as rdata
from src.research.portfolio import evaluate
from src.research.rules import GRID

OUT = ROOT / "data" / "research"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["nse", "yahoo"], default="nse")
    ap.add_argument("--capital", type=float, default=settings.INITIAL_CAPITAL)
    args = ap.parse_args()

    d = rdata.load(args.source)
    bench, bench_name = rdata.benchmark(d["market"])
    print(f"{len(d['prices'])} shares, {d['market'].index[0].date()} to {d['market'].index[-1].date()}, "
          f"starting capital Rs {args.capital:,.0f}")
    print(f"Benchmark: {bench_name}\n")

    results = []
    for rule in GRID:
        print(f"Testing {rule} ...")
        results.append(evaluate(d["prices"], d["market"], bench, rule, d["eligible"],
                                args.capital, survivor_free=args.source == "nse"))

    OUT.mkdir(parents=True, exist_ok=True)
    now = datetime.now().isoformat(timespec="seconds")
    # every setting ever tried is kept: a pass found after many trials means less
    log = OUT / "trials.csv"
    rows = [{"run_at": now, "source": args.source, "rule": r["rule"], **x["params"],
             "cagr_pct": x["cagr_pct"], "nifty_pct": x["nifty"]["cagr_pct"], "trades": x["trades"]}
            for r in results for x in [r["default"], *r["neighbours"]]]
    pd.DataFrame(rows).to_csv(log, mode="a", header=not log.exists(), index=False)
    seen = pd.read_csv(log)[["source", "rule", "look", "exit"]].drop_duplicates()
    report = {"run_at": now, "source": args.source, "capital": args.capital, "benchmark": bench_name,
              "data_to": str(d["market"].index[-1].date()), "settings_ever_tried": len(seen),
              "results": results}
    for r in results:
        for jump in r["audit"].get("jumps", []):
            for share in jump["shares"]:
                share["symbol"] = d["names"][share["symbol"]]
    (OUT / "baselines.json").write_text(json.dumps(report, indent=2))

    print(f"\n{'rule':<10}{'CAGR':>8}{'NIFTY':>8}{'maxDD':>8}{'trades':>8}{'exp Rs':>9}{'IC':>7}{'invested':>10}")
    for r in results:
        m = r["default"]
        print(f"{r['rule']:<10}{m['cagr_pct']:>7}%{m['nifty']['cagr_pct']:>7}%{m['max_drawdown_pct']:>7}%"
              f"{m['trades']:>8}{m['expectancy_rs']:>9}{str(r['rank_ic']):>7}{m['invested_pct']:>9}%")
    print("\nAccount check (rupees). Days moving 5% or more often mean a bad price: check them.")
    for r in results:
        a = r["audit"]
        print(f"\n{r['rule']}: start {a['start']:,.0f}, peak {a['peak']:,.0f}, end {a['end']:,.0f}, "
              f"closed trades {a['closed_pnl']:+,.0f}, still open {a['open_pnl']:+,.0f}")
        for j in a["jumps"]:
            moved = "; ".join(f"{s['symbol']} {s['previous_close']} -> open {s['open']}, close {s['close']}"
                              for s in j["shares"])
            print(f"  {j['date']} {j['change_pct']:+}%  {moved}")
    for r in results:
        print(f"\n{r['rule']}: " + ("PASSED. Paper trade it for 3 months." if r["passed"]
                                    else "FAILED: " + "; ".join(r["reasons"])))
    print(f"\nSettings ever tried: {len(seen)}. The more you try, the less one pass proves.")


if __name__ == "__main__":
    main()
