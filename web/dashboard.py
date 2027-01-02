"""Numbers for the Dashboard page and the header's risk strip, from the paper ledger."""
import json
import threading
import time
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from loguru import logger

from src.research.today import journal
from src.risk.guard import day_loss, open_risk
from src.risk.protections import entry_block

IST = ZoneInfo("Asia/Kolkata")
REPORT = Path(__file__).resolve().parents[1] / "data" / "research" / "baselines.json"


def risk_state(broker, fresh: dict, today: date, settings) -> dict:
    """Whether a new position may be opened, and how much of today's loss limit is gone.
    `fresh` holds only recent prices; the same figures the order check uses."""
    p = broker.portfolio
    capital = settings.INITIAL_CAPITAL
    limit = capital * settings.MAX_DAILY_LOSS_PCT
    missing = sorted(s for s in p.positions if s not in fresh)
    used = None if missing else max(0.0, -day_loss(p.positions, fresh, broker.realized_today()))

    if broker.realized_today() <= -limit or (used is not None and used >= limit):
        reason = "Daily loss limit reached. No new entries today."
    elif block := entry_block(p.closed_trades, p.initial_capital, "", today, p.dd_reviewed, locked=p.dd_locked):
        reason = block
    elif missing:
        reason = f"No recent price for {', '.join(missing)}, so the daily loss cannot be checked."
    elif len(p.positions) >= settings.MAX_OPEN_POSITIONS:
        reason = f"Already holding {len(p.positions)} of {settings.MAX_OPEN_POSITIONS} positions."
    else:
        reason = ""
    return {"daily_loss_limit": round(limit, 2),
            "daily_loss_used": None if used is None else round(used, 2),
            "daily_loss_room": None if used is None else round(max(0.0, limit - used), 2),
            "blocked_reason": reason, "entries_blocked": bool(reason),
            "unchecked": used is None}


def _rule_passed() -> bool:
    try:
        report = json.loads(REPORT.read_text(encoding="utf-8"))
        return report["source"] == "nse" and any(r["passed"] for r in report["results"])
    except (OSError, ValueError, KeyError):
        return False


def view(broker, prices: dict, fresh: dict, today: date, settings) -> dict:
    p = broker.portfolio
    positions = []
    for symbol, pos in p.positions.items():
        opened = str(pos.get("opened_at", ""))
        days = (today - datetime.fromisoformat(opened).astimezone(IST).date()).days if opened else None
        positions.append({
            "symbol": symbol, "quantity": pos["quantity"], "entry": pos["entry_price"],
            "price": prices.get(symbol), "stale": symbol not in fresh,
            "stop": pos.get("stop_loss") or None, "target": pos.get("target_price") or None,
            "loss_at_stop": round(open_risk({symbol: pos}), 2), "days_held": days,
        })

    pnl = [t["pnl"] for t in p.closed_trades]
    gains, losses = sum(x for x in pnl if x > 0), -sum(x for x in pnl if x < 0)
    equity = [p.initial_capital]
    for x in pnl:
        equity.append(round(equity[-1] + x, 2))
    record = journal(p, today, _rule_passed())
    record.pop("recent")
    record.update(
        win_rate=round(100 * sum(x > 0 for x in pnl) / len(pnl), 1) if pnl else None,
        profit_factor=round(gains / losses, 2) if losses else None,
        charges=round(p.total_charges, 2), equity=equity)
    return {
        "account": {"capital": p.initial_capital, "cash": round(p.cash, 2),
                    "realized_today": round(broker.realized_today(), 2)},
        "positions": positions,
        "record": record,
        "risk": risk_state(broker, fresh, today, settings),
    }


# ── Previous close, for the day's change ────────────────────────────────────
QUOTE_TTL = 60.0
_quotes: dict = {"at": 0.0, "data": {}}
_quote_lock = threading.Lock()


def previous_closes() -> dict:
    """{symbol: {prev_close, high, low}} from Angel One's quote call, over the live feed's login.
    Empty without that login: a change figure is never guessed."""
    from src.data.adapters.angel_one_adapter import ANGEL_TOKENS
    from src.streaming.angel_one_ticker import angel_one_ticker

    with _quote_lock:
        if time.monotonic() - _quotes["at"] < QUOTE_TTL:
            return _quotes["data"]
        api = getattr(angel_one_ticker, "_smart_api", None)
        if api is None or not getattr(angel_one_ticker, "_auth_token", None):
            return {}
        names = {(exchange, str(token)): symbol for symbol, (exchange, token) in list(ANGEL_TOKENS.items())}
        keys, out = sorted(names), {}
        for i in range(0, len(keys), 50):          # the broker takes at most 50 tokens a call
            wanted: dict = {}
            for exchange, token in keys[i:i + 50]:
                wanted.setdefault(exchange, []).append(token)
            try:
                reply = api.getMarketData("OHLC", wanted)
                for row in (reply.get("data") or {}).get("fetched") or []:
                    symbol = names.get((row.get("exchange"), str(row.get("symbolToken"))))
                    if symbol and float(row.get("close") or 0) > 0:
                        out[symbol] = {"prev_close": float(row["close"]),
                                       "high": float(row.get("high") or 0), "low": float(row.get("low") or 0)}
            except Exception as e:      # the message can quote request headers
                logger.warning(f"previous close request failed ({type(e).__name__})")
        _quotes.update(at=time.monotonic(), data=out)
        return out
