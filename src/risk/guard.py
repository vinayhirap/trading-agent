"""
Pre-trade risk gate. Every order from the web app must pass through check_order().
Exits are never blocked. Entries are refused unless the worst case is bounded.
"""
from src.risk.costs import leg_charges, round_trip

SLIPPAGE = 0.0005   # a market buy fills this much above the quote (same as PaperBroker)


def open_risk(positions: dict, exclude: str = "") -> float:
    """Rupees lost if every other holding hits its stop, including costs."""
    total = 0.0
    for symbol, pos in positions.items():
        if symbol == exclude:
            continue
        qty, stop = pos["quantity"], pos.get("stop_loss") or 0.0
        exit_cost = leg_charges(stop, qty, "SELL")["total"] if stop else 0.0
        total += max(0.0, (pos["entry_price"] - stop) * qty) + pos.get("entry_charges", 0.0) + exit_cost
    return total


def risk_capital(capital: float, cash: float, positions: dict, prices: dict | None = None) -> float:
    """The smaller of the starting capital and what the account is worth now. A holding without
    a price is counted at its stop, the cautious side."""
    held = sum(p["quantity"] * ((prices or {}).get(s) or p.get("stop_loss") or p["entry_price"])
               for s, p in positions.items())
    return min(capital, cash + held)


def day_loss(positions: dict, prices: dict, realized_today: float) -> float:
    """Today's realised result plus any open loss. Every holding must have a price."""
    open_pnl = sum((prices[s] - p["entry_price"]) * p["quantity"] - p.get("entry_charges", 0.0)
                   for s, p in positions.items())
    return realized_today + min(0.0, open_pnl)


def check_order(*, side: str, qty: int, price: float, stop_loss: float,
                cash: float, capital: float, positions: dict, symbol: str,
                realized_today: float, max_risk_pct: float,
                max_daily_loss_pct: float, max_positions: int,
                max_portfolio_risk: float | None = None,
                prices: dict | None = None) -> tuple[bool, str]:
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

    capital = risk_capital(capital, cash, positions, prices)
    if not 0 < stop_loss < price:
        return False, "A stop-loss below the entry price is required."
    if realized_today <= -capital * max_daily_loss_pct:
        return False, "Daily loss limit reached. No new entries today."
    if prices is not None:
        unpriced = sorted(s for s in positions if s not in prices)
        if unpriced:
            return False, f"No live price for {', '.join(unpriced)}, so the daily loss cannot be checked."
        if day_loss(positions, prices, realized_today) <= -capital * max_daily_loss_pct:
            return False, "Daily loss limit reached, counting open losses. No new entries today."
    if symbol not in positions and len(positions) >= max_positions:
        return False, f"Already holding the maximum of {max_positions} positions."

    held = positions.get(symbol) or {}
    held_qty = held.get("quantity", 0)
    if held_qty:
        if price < held["entry_price"]:
            return False, "No averaging down: this price is below your average entry."
        if stop_loss < held.get("stop_loss", 0):
            return False, f"You cannot lower the stop below Rs {held['stop_loss']:,.2f}."

    price = price * (1 + SLIPPAGE)
    # Worst case for the WHOLE position, because the new stop applies to all of it
    total = held_qty + qty
    avg = (held.get("entry_price", 0) * held_qty + price * qty) / total
    charges = (held.get("entry_charges", 0.0) + leg_charges(price, qty, "BUY")["total"]
               + leg_charges(stop_loss, total, "SELL")["total"])
    risk = max(0.0, (avg - stop_loss) * total) + charges
    budget = capital * max_risk_pct
    if risk > budget:
        return False, (f"Loss at stop would be Rs {risk:,.0f} including charges; "
                       f"your limit is Rs {budget:,.0f}. Reduce quantity or skip the trade.")
    if max_portfolio_risk is not None:
        combined = risk + open_risk(positions, exclude=symbol)
        if combined > capital * max_portfolio_risk:
            return False, (f"Total loss at all stops would be Rs {combined:,.0f}; "
                           f"your portfolio limit is Rs {capital * max_portfolio_risk:,.0f}.")
    if price * qty + round_trip(price, price, qty) > cash:
        return False, "Not enough cash."
    return True, "ok"


def max_quantity(price: float, stop_loss: float, capital: float, cash: float,
                 max_risk_pct: float, lot: int = 1, product: str = "delivery") -> int:
    """Largest quantity (in whole lots) whose worst case fits the risk budget and cash."""
    if not 0 < stop_loss < price or lot < 1:
        return 0
    if product == "delivery":
        price = price * (1 + SLIPPAGE)
    qty = int(min(cash / price, capital * max_risk_pct / (price - stop_loss)) // lot) * lot
    while qty > 0:
        risk = (price - stop_loss) * qty + round_trip(price, stop_loss, qty, product)
        if risk <= capital * max_risk_pct and price * qty + round_trip(price, price, qty, product) <= cash:
            return qty
        qty -= lot
    return 0
