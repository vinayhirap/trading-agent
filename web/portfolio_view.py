"""Everything the Paper portfolio page shows, worked out from the ledger."""
import csv
import io
from datetime import date, datetime
from zoneinfo import ZoneInfo

from src.risk import corporate
from src.risk.protections import max_drawdown, whole_trades

IST = ZoneInfo("Asia/Kolkata")
CSV_COLUMNS = ("date", "symbol", "quantity", "entry_price", "exit_price", "charges", "pnl",
               "pnl_pct", "risk_rs", "exit_reason", "opened_at")


def _day(stamp: str) -> date | None:
    try:
        return datetime.fromisoformat(stamp).astimezone(IST).date()
    except (TypeError, ValueError):
        return None


def _mean(values: list, places: int = 2):
    return round(sum(values) / len(values), places) if values else None


def view(broker, prices: dict, fresh: dict, today: date) -> dict:
    p = broker.portfolio
    positions = []
    for symbol, pos in p.positions.items():
        opened = _day(pos.get("opened_at"))
        price = prices.get(symbol)
        sold = broker.value_if_sold(symbol, price) if price else {"net_pnl": None, "exit_charges": None}
        positions.append({
            "symbol": symbol, "quantity": pos["quantity"], "entry": pos["entry_price"],
            "price": price, "stale": symbol not in fresh,
            "stop": pos.get("stop_loss") or None, "target": pos.get("target_price") or None,
            "entry_charges": round(pos.get("entry_charges", 0.0), 2),
            "days_held": (today - opened).days if opened else None, "note": pos.get("note", ""), **sold,
        })

    trades = []
    for t in whole_trades(p.closed_trades, p.positions):
        opened, closed = _day(t.get("opened_at")), date.fromisoformat(t["date"])
        trades.append({
            "symbol": t["symbol"], "date": t["date"], "quantity": t["quantity"],
            "entry": t["entry_price"], "exit": t["exit_price"], "charges": t["charges"],
            "pnl": t["pnl"], "pnl_pct": t["pnl_pct"],
            "r": round(t["pnl"] / t["risk_rs"], 2) if t.get("risk_rs") else None,
            "reason": t.get("exit_reason") or "", "days_held": (closed - opened).days if opened else None,
        })

    pnl = [t["pnl"] for t in trades]
    wins, losses = [x for x in pnl if x > 0], [x for x in pnl if x <= 0]
    months: dict = {}
    equity = [p.initial_capital]
    for t in p.closed_trades:            # every rupee booked, including part sales
        months[t["date"][:7]] = round(months.get(t["date"][:7], 0.0) + t["pnl"], 2)
        equity.append(round(equity[-1] + t["pnl"], 2))
    first = min((d for d in (_day(t.get("timestamp")) for t in p.trade_log) if d), default=None)
    return {
        "capital": p.initial_capital, "cash": round(p.cash, 2), "charges": round(p.total_charges, 2),
        "first_trade": first.isoformat() if first else None,
        "positions": positions, "trades": trades[::-1],
        "actions_stale": bool(positions) and corporate.stale(),
        "stats": {
            "closed": len(trades), "realised": round(equity[-1] - p.initial_capital, 2),
            "win_rate": round(100 * len(wins) / len(pnl), 1) if pnl else None,
            "expectancy": _mean(pnl), "avg_win": _mean(wins), "avg_loss": _mean(losses),
            "profit_factor": round(sum(wins) / -sum(losses), 2) if sum(losses) < 0 else None,
            "avg_r": _mean([t["r"] for t in trades if t["r"] is not None]),
            "avg_days": _mean([t["days_held"] for t in trades if t["days_held"] is not None], 1),
            "best": max(pnl, default=None), "worst": min(pnl, default=None),
            "max_drawdown_pct": round(100 * max_drawdown(p.closed_trades, p.initial_capital), 2),
        },
        "months": [{"month": m, "pnl": v} for m, v in sorted(months.items(), reverse=True)],
        "equity": equity,
        "orders": [{"time": t.get("timestamp"), "symbol": t["symbol"], "side": t["side"],
                    "quantity": t["quantity"], "fill": t["fill_price"], "charges": t["total_charges"]}
                   for t in p.trade_log[::-1][:100]],
    }


def trades_csv(broker) -> str:
    """Every sale in the ledger, one row each."""
    out = io.StringIO()
    writer = csv.DictWriter(out, CSV_COLUMNS, extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    writer.writerows(broker.portfolio.closed_trades)
    return out.getvalue()
