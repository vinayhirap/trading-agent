"""
Indian trading costs for one order leg (Angel One, NSE).
Checked December 2026. Verify against your own contract notes; rates change.
"""

PRODUCTS = ("delivery", "intraday", "options")

_STT   = {"delivery": (0.001, 0.001), "intraday": (0.0, 0.00025), "options": (0.0, 0.0015)}  # (buy, sell)
_TXN   = {"delivery": 0.000030699, "intraday": 0.000030699, "options": 0.000355299}
_STAMP = {"delivery": 0.00015, "intraday": 0.00003, "options": 0.00003}                      # buy only
_SEBI  = 0.000001
_GST   = 0.18
_DP    = 20.0   # per scrip per day on delivery sells, plus GST


def leg_charges(price: float, qty: int, side: str, product: str = "delivery") -> dict:
    if product not in PRODUCTS:
        raise ValueError(f"unknown product {product}")
    buy       = side.upper() == "BUY"
    value     = price * qty
    brokerage = 20.0 if product == "options" else max(5.0, min(20.0, value * 0.001))
    stt       = value * _STT[product][0 if buy else 1]
    txn       = value * _TXN[product]
    sebi      = value * _SEBI
    stamp     = value * _STAMP[product] if buy else 0.0
    dp        = _DP if (product == "delivery" and not buy) else 0.0
    gst       = (brokerage + txn + sebi + dp) * _GST
    total     = brokerage + stt + txn + sebi + stamp + dp + gst
    return {"brokerage": round(brokerage, 2), "stt": round(stt, 2),
            "other": round(total - brokerage - stt, 2), "total": round(total, 2)}


def round_trip(entry: float, exit_: float, qty: int, product: str = "delivery") -> float:
    return (leg_charges(entry, qty, "BUY", product)["total"]
            + leg_charges(exit_, qty, "SELL", product)["total"])
