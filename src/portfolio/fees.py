"""
Estimated cost of selling a delivery holding on Groww (src/risk/costs.py is Angel One).
From Groww's help pages and fee summaries, checked 29 Dec 2026. Confirm with a contract note.
"""
from src.risk.costs import leg_charges

GST = 1.18


def sell_cost(price: float, quantity: float) -> float:
    value = price * quantity
    base = leg_charges(price, quantity, "SELL")
    # brokerage: 0.1% between Rs 5 and Rs 20, and never above 2.5% of the sale
    brokerage = min(max(5.0, min(20.0, value * 0.001)), value * 0.025)
    # Groww drops its own part of the depository charge on a sale under Rs 100; the depository's stays
    depository = 20.0 if value >= 100 else 3.5
    return round(base["total"] + (brokerage - base["brokerage"] + depository - 20.0) * GST, 2)
