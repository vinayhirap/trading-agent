"""
Entry blocks based on the paper record. Exits are never blocked.

The limits are choices, not tested optima:
  drawdown lock  equity, counting open losses, fell 10% from its realised peak; stays until the
                 owner reviews it
  cooldown       no re-entry in a share for 5 trading days after losing on it
  loss streak    no entries for 5 trading days after 3 losing trades in a row
"""
from datetime import date

import numpy as np

MAX_DRAWDOWN = 0.10
COOLDOWN_DAYS = 5
STREAK = 3


def max_drawdown(closed: list, capital: float, start: int = 0) -> float:
    """Largest fall from a peak of realised equity, over trades from position `start` on."""
    equity = peak = capital + sum(t["pnl"] for t in closed[:start])
    worst = 0.0
    for t in closed[start:]:
        equity += t["pnl"]
        peak = max(peak, equity)
        worst = max(worst, (peak - equity) / peak)
    return worst


def _days_since(day: str, today: date) -> int:
    return int(np.busday_count(date.fromisoformat(day), today))


def whole_trades(closed: list, open_positions: dict | None = None) -> list:
    """One entry per position, however many parts it was sold in, so that selling ten shares one
    at a time is not ten trades. A position still partly held is not closed yet. Records written
    before `opened_at` was stored count one each."""
    held = {(s, p.get("opened_at")) for s, p in (open_positions or {}).items()}
    groups: dict = {}
    for i, t in enumerate(closed):
        key = (t["symbol"], t["opened_at"]) if t.get("opened_at") else i
        if key in held:
            continue
        old = groups.pop(key, None)          # re-inserted so the order follows the last sale
        if old:
            qty = old["quantity"] + t["quantity"]
            t = {**t, "quantity": qty,
                 "pnl": round(old["pnl"] + t["pnl"], 2), "charges": round(old["charges"] + t["charges"], 2),
                 "exit_price": round((old["exit_price"] * old["quantity"] + t["exit_price"] * t["quantity"]) / qty, 2),
                 "risk_rs": round(old["risk_rs"] + t["risk_rs"], 2) if old.get("risk_rs") and t.get("risk_rs") else None}
            t["pnl_pct"] = round(t["pnl"] / (t["entry_price"] * qty) * 100, 2)
        groups[key] = t
    return list(groups.values())


def entry_block(closed: list, capital: float, symbol: str, today: date,
                reviewed: int = 0, lock: bool = True, locked: bool = False) -> str | None:
    """Why a new entry is refused, or None."""
    if lock and (locked or max_drawdown(closed, capital, reviewed) >= MAX_DRAWDOWN):
        return (f"Drawdown lock: account equity fell {MAX_DRAWDOWN:.0%} or more. "
                "Review the trades, then run win\\protections.ps1 --reviewed.")
    last = next((t for t in reversed(closed) if t["symbol"] == symbol), None)
    if last and last["pnl"] < 0 and _days_since(last["date"], today) < COOLDOWN_DAYS:
        return f"Cooldown: {symbol} closed at a loss on {last['date']}."
    recent = whole_trades(closed)[-STREAK:]
    if (len(recent) == STREAK and all(t["pnl"] < 0 for t in recent)
            and _days_since(recent[-1]["date"], today) < COOLDOWN_DAYS):
        return f"{STREAK} losses in a row. No new entries until {COOLDOWN_DAYS} trading days have passed."
    return None
