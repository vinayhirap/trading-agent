"""
Try a fixed list of changes to the Pine script and keep only what also works on months it was not picked on.

    python -m web.pine_tune                 NIFTY50, 5 min, 12 months, 15 points cost
    python -m web.pine_tune --tf 15m

The older half of the candles picks; the newer half checks. A change passes only if it makes points after
cost in BOTH halves with at least 30 trades in each. Even then it has earned paper trading, not money.
Stop the app before the first download.
"""
import argparse
import re
import sys

from web import pine_test, pine_watch

MIN_TRADES = 30
# name: {script input title: value}. Fixed before any result is seen; adding to it after looking is fitting.
VARIANTS = {
    "as it is": {},
    "score 7 or more": {"Min confluence score (max 13)": 7},
    "score 8 or more": {"Min confluence score (max 13)": 8},
    "only with the higher-timeframe trend": {"HTF trend filter": "Strict"},
    "ADX 25 or more": {"Auto-tune: ADX minimum on 5m and above (1m keeps the Quality-filters value)": 25},
    "long only": {"Trade direction": "Long only"},
    "short only": {"Trade direction": "Short only"},
    "no time stop": {"Time stop: exit stale trades that never reach TP1": False},
    "no exit on opposite signal": {"Exit + reverse on opposite signal": False},
    "no move to entry after TP1": {"Move SL to entry after TP1": False},
    "no trail after TP1": {"Chandelier trail after TP1 (best price minus N robust ATR, never lower than the BE stop)": False},
    "no re-entries": {"Re-entry after a trailed win (new 10-bar high/low in the same trend)": False},
    "skip the first 45 minutes": {"Skip first N minutes of the day": 45},
}


def unknown_inputs(source: str) -> list[str]:
    """The library ignores a misspelt input without a word, so each title must be in the script."""
    return sorted({title for change in VARIANTS.values() for title in change if f'"{title}"' not in source})


def figures(tables: list) -> dict | None:
    rows = {line[0]: line[1] for table in tables for line in table if len(line) > 1}
    points = next((v for k, v in rows.items() if k.startswith("Net pts")), None)
    if "Trades" not in rows or points is None:
        return None
    gross, net = (float(x) for x in points.split("/")[:2])
    win = re.search(r"\(([\d.]+)%\)", rows.get("Win (>= +0.1R)", ""))
    return {"trades": int(rows["Trades"]), "win": float(win.group(1)) if win else 0.0, "gross": gross, "net": net}


def passes(f: dict | None) -> bool:
    return bool(f) and f["trades"] >= MIN_TRADES and f["net"] > 0


def line(name: str, f: dict | None) -> str:
    if not f:
        return f"  {name:<40} no result"
    mark = "  too few trades" if f["trades"] < MIN_TRADES else ""
    return f"  {name:<40} {f['trades']:>6} {f['win']:>6.1f}% {f['gross']:>8.0f} {f['net']:>8.0f}{mark}"


def compare(source: str, symbol: str, frame: str, rows: list, cost: float, run=pine_test.run) -> list[str]:
    """Print both halves; return the changes that passed."""
    half = len(rows) // 2
    head = f"  {'change':<40} {'trades':>6} {'wins':>7} {'before':>8} {'after':>8}"

    def measure(part: list, change: dict) -> dict | None:
        inputs = {pine_test.COST_INPUT: cost, pine_test.STATS_INPUT: True, **change}
        out = run(source, symbol, frame, part, inputs)
        if not out.get("ok"):
            print(f"  the script did not run: {out.get('error')}")
            return None
        return figures(out.get("tables", []))

    print(f"\nOlder half (picks), points before and after {cost:g} points cost a trade\n{head}")
    picked = []
    for name, change in VARIANTS.items():
        result = measure(rows[:half], change)
        print(line(name, result), flush=True)
        if passes(result):
            picked.append(name)
    if not picked:
        print("\nNothing made money after costs on the older half. Do not trade this script.")
        return []
    print(f"\nNewer half (checks), only what passed above\n{head}")
    kept = []
    for name in picked:
        result = measure(rows[half:], VARIANTS[name])
        print(line(name, result), flush=True)
        if passes(result):
            kept.append(name)
    print(f"\nPassed both halves: {', '.join(kept)}. Paper trade it for 3 months and 50 trades before anything more."
          if kept else "\nNothing passed both halves: the gains above did not repeat. Do not trade this script.")
    return kept


def main(argv: list | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--symbol", default="NIFTY50")
    parser.add_argument("--tf", choices=["5m", "15m"], default="5m")
    parser.add_argument("--months", type=int, default=12)
    parser.add_argument("--cost", type=float, default=15.0)
    args = parser.parse_args(argv)

    if missing := pine_watch.problems():
        print("Not ready:\n  " + "\n  ".join(missing))
        return 1
    source = pine_watch.config()["script"].read_text(encoding="utf-8-sig")
    if wrong := unknown_inputs(source):
        print("These inputs are not in your script, so nothing was run:\n  " + "\n  ".join(wrong))
        return 1
    try:
        rows = pine_test.candles(args.symbol.upper(), args.tf, args.months, False)
    except (RuntimeError, KeyError) as e:
        print(f"No candles: {e}")
        return 1
    print(f"{len(rows)} candles. {len(VARIANTS)} runs or more: this can take a long while.")
    compare(source, args.symbol.upper(), args.tf, rows, args.cost)
    return 0


if __name__ == "__main__":
    sys.exit(main())
