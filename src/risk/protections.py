"""
Entry blocks based on the paper record. Exits are never blocked.

The limits are choices, not tested optima:
  drawdown lock  realised equity fell 10% from its peak; stays until the owner reviews it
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


def entry_block(closed: list, capital: float, symbol: str, today: date,
                reviewed: int = 0, lock: bool = True) -> str | None:
    """Why a new entry is refused, or None."""
    if lock and max_drawdown(closed, capital, reviewed) >= MAX_DRAWDOWN:
        return (f"Drawdown lock: realised equity fell {MAX_DRAWDOWN:.0%} or more. "
                "Review the trades, then run win\\protections.ps1 --reviewed.")
    last = next((t for t in reversed(closed) if t["symbol"] == symbol), None)
    if last and last["pnl"] < 0 and _days_since(last["date"], today) < COOLDOWN_DAYS:
        return f"Cooldown: {symbol} closed at a loss on {last['date']}."
    recent = closed[-STREAK:]
    if (len(recent) == STREAK and all(t["pnl"] < 0 for t in recent)
            and _days_since(recent[-1]["date"], today) < COOLDOWN_DAYS):
        return f"{STREAK} losses in a row. No new entries until {COOLDOWN_DAYS} trading days have passed."
    return None
