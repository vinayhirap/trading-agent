"""
How much can I buy without breaking my risk limit?

    python scripts/trade_plan.py --capital 25000 --entry 250 --stop 240
    python scripts/trade_plan.py --capital 25000 --entry 120 --stop 90 --product options --lot 65
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.risk.costs import PRODUCTS, round_trip
from src.risk.guard import max_quantity


def plan(capital, entry, stop, lot=1, product="delivery", risk_pct=0.02):
    qty = max_quantity(entry, stop, capital, capital, risk_pct, lot, product)
    size = qty or lot
    charges = round_trip(entry, stop, size, product)
    return {"qty": qty, "size": size, "cost": entry * size, "charges": charges,
            "loss_at_stop": (entry - stop) * size + charges, "budget": capital * risk_pct,
            "breakeven_move": round_trip(entry, entry, size, product) / size}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--capital", type=float, required=True)
    ap.add_argument("--entry", type=float, required=True, help="price (option premium for options)")
    ap.add_argument("--stop", type=float, required=True)
    ap.add_argument("--lot", type=int, default=1)
    ap.add_argument("--product", choices=PRODUCTS, default="delivery")
    ap.add_argument("--risk", type=float, default=0.02, help="fraction of capital risked, default 0.02")
    a = ap.parse_args()
    if not 0 < a.stop < a.entry:
        sys.exit("Stop must be above 0 and below entry.")
    p = plan(a.capital, a.entry, a.stop, a.lot, a.product, a.risk)
    if p["qty"]:
        print(f"BUY UP TO {p['qty']} units, cost Rs {p['cost']:,.0f}")
    else:
        print(f"DO NOT TAKE THIS TRADE. The smallest size ({p['size']}) costs Rs {p['cost']:,.0f}.")
    print(f"Loss if stop hits : Rs {p['loss_at_stop']:,.0f}  (your limit Rs {p['budget']:,.0f})")
    print(f"Charges           : Rs {p['charges']:,.0f}")
    print(f"Break-even move   : Rs {p['breakeven_move']:.2f} per unit")
    print("A gap or fast market can make the real loss bigger than this.")


if __name__ == "__main__":
    main()
