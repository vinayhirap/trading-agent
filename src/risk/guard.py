"""
Pre-trade risk gate. Every order from the web app must pass through check_order().
Exits are never blocked. Entries are refused unless the worst case is bounded.
"""
from src.risk.costs import round_trip


def check_order(*, side: str, qty: int, price: float, stop_loss: float,
                cash: float, capital: float, positions: dict, symbol: str,
                realized_today: float, max_risk_pct: float,
                max_daily_loss_pct: float, max_positions: int) -> tuple[bool, str]:
    side = side.upper()
    if side not in ("BUY", "SELL"):
        return False, "Side must be BUY or SELL."
    if qty < 1 or not price > 0:
        return False, "Quantity and price must be positive."

    if side == "SELL":
        held = positions.get(symbol, {}).get("quantity", 0)
        if qty > held:
            return False, f"You hold {held} of {symbol}. Short selling is disabled."
        return True, "exit"

    if not 0 < stop_loss < price:
        return False, "A stop-loss below the entry price is required."
    if realized_today <= -capital * max_daily_loss_pct:
        return False, "Daily loss limit reached. No new entries today."
    if symbol not in positions and len(positions) >= max_positions:
        return False, f"Already holding the maximum of {max_positions} positions."

    held     = positions.get(symbol)
    existing = (max(0.0, held["entry_price"] - held.get("stop_loss", 0)) * held["quantity"]
                if held else 0.0)
    risk   = (price - stop_loss) * qty + round_trip(price, stop_loss, qty) + existing
    budget = capital * max_risk_pct
    if risk > budget:
        return False, (f"Loss at stop would be Rs {risk:,.0f} including charges; "
                       f"your limit is Rs {budget:,.0f}. Reduce quantity or skip the trade.")
    if price * qty + round_trip(price, price, qty) > cash:
        return False, "Not enough cash."
    return True, "ok"


def max_quantity(price: float, stop_loss: float, capital: float, cash: float,
                 max_risk_pct: float, lot: int = 1, product: str = "delivery") -> int:
    """Largest quantity (in whole lots) whose worst case fits the risk budget and cash."""
    if not 0 < stop_loss < price or lot < 1:
        return 0
    qty = int(min(cash / price, capital * max_risk_pct / (price - stop_loss)) // lot) * lot
    while qty > 0:
        risk = (price - stop_loss) * qty + round_trip(price, stop_loss, qty, product)
        if risk <= capital * max_risk_pct and price * qty + round_trip(price, price, qty, product) <= cash:
            return qty
        qty -= lot
    return 0
