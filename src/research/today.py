"""What the Today page shows. Pure functions over data passed in, so they can be tested."""
from datetime import date, datetime, timedelta, timezone

import pandas as pd

from src.research.rules import GRID, STOP_ATR, features, pick
from src.risk.costs import leg_charges
from src.risk.guard import day_loss, max_quantity, open_risk
from src.risk.protections import MAX_DRAWDOWN, entry_block, max_drawdown, whole_trades

NEEDED_TRADES, NEEDED_DAYS = 50, 90


RANKED_KEPT = 15
AT_STOP_NOTE = "At or below the stop"


def regime(market: pd.Series) -> dict | None:
    """None with fewer than 200 closes: there is no 200-day average to compare with."""
    if len(market) < 200:
        return None
    avg = market.rolling(200).mean()
    return {"date": str(market.index[-1].date()), "nifty": round(float(market.iloc[-1]), 2),
            "avg200": round(float(avg.iloc[-1]), 2), "uptrend": bool(market.iloc[-1] > avg.iloc[-1])}


def ranked(data: dict, rule: str, held: set) -> list:
    """What the rule would buy, strongest first, before any money limit is applied."""
    market, day = data["market"], data["market"].index[-1]
    rows = {}
    for key, df in data["prices"].items():
        if df.index[-1] != day:
            continue
        rows[key] = features(df, market, rule, GRID[rule][0]).iloc[-1]
    allowed = set(rows) if data["eligible"] is None else data["eligible"](day)
    keys = pick(rows, {k for k, name in data["names"].items() if name in held}, allowed)
    out = []
    for key in keys[:RANKED_KEPT]:
        close = float(rows[key]["close"])
        stop = close - STOP_ATR * float(rows[key]["atr"])
        if 0 < stop < close:
            out.append({"symbol": data["names"][key], "close": round(close, 2), "stop": round(stop, 2),
                        "chart": [round(float(x), 2) for x in data["prices"][key]["close"].iloc[-120:]]})
    return out


def size(found: list, portfolio, capital: float, today: date,
         risk_pct: float, max_positions: int, max_portfolio_risk: float) -> list:
    """
    At most one per free slot (never more than 3). The limits apply to all of them TOGETHER: each one
    uses up cash and risk that the next cannot have.
    """
    slots = min(3, max_positions - len(portfolio.positions))
    cash = portfolio.cash
    room = capital * max_portfolio_risk - open_risk(portfolio.positions)
    out = []
    for c in found:
        if len(out) >= slots:
            break
        name, close, stop = c["symbol"], c["close"], c["stop"]
        if name in portfolio.positions or entry_block(
                portfolio.closed_trades, portfolio.initial_capital, name, today, portfolio.dd_reviewed,
                locked=portfolio.dd_locked):
            continue
        allowed = max(0.0, min(capital * risk_pct, room))
        qty = max_quantity(close, stop, capital, cash, allowed / capital)
        if qty < 1:
            continue
        loss = open_risk({name: {"quantity": qty, "entry_price": close, "stop_loss": stop}})
        cost = qty * close + leg_charges(close, qty, "BUY")["total"]
        cash -= cost
        room -= loss
        out.append({**c, "quantity": qty, "cost_rs": round(cost, 0), "loss_at_stop_rs": round(loss, 0)})
    return out


def candidates(data: dict, rule: str, portfolio, capital: float, today: date,
               risk_pct: float, max_positions: int, max_portfolio_risk: float) -> list:
    return size(ranked(data, rule, set(portfolio.positions)), portfolio, capital, today,
                risk_pct, max_positions, max_portfolio_risk)


def journal(portfolio, today: date, rule_passed: bool) -> dict:
    closed, capital = portfolio.closed_trades, portfolio.initial_capital
    trades = whole_trades(closed, getattr(portfolio, "positions", None))
    pnl = [t["pnl"] for t in trades]
    ist = timezone(timedelta(hours=5, minutes=30))      # stored in UTC: an early order is not "yesterday"
    first = min((datetime.fromisoformat(t["timestamp"]).astimezone(ist).date()
                 for t in portfolio.trade_log), default=None)
    days = (today - first).days if first else 0
    expectancy = round(sum(pnl) / len(pnl), 2) if pnl else None
    drawdown = max_drawdown(closed, capital)
    checks = {
        "A rule passed the backtest": rule_passed,
        f"{NEEDED_TRADES} closed paper trades": len(pnl) >= NEEDED_TRADES,
        "3 months of paper trading": days >= NEEDED_DAYS,
        "Expectancy after costs is positive": bool(expectancy and expectancy > 0),
        f"Drawdown stayed under {MAX_DRAWDOWN:.0%}": bool(pnl) and drawdown < MAX_DRAWDOWN,
    }
    wins, losses = [p for p in pnl if p > 0], [p for p in pnl if p <= 0]
    multiples = [t["pnl"] / t["risk_rs"] for t in trades if t.get("risk_rs")]

    def mean(values):
        return round(sum(values) / len(values), 2) if values else None

    return {"win_rate": round(100 * len(wins) / len(pnl), 1) if pnl else None,
            "avg_win": mean(wins), "avg_loss": mean(losses),
            "profit_factor": round(sum(wins) / -sum(losses), 2) if wins and sum(losses) < 0 else None,
            "avg_r": mean(multiples), "r_trades": len(multiples),
            "closed": len(pnl), "days": days, "expectancy_rs": expectancy, "net_rs": round(sum(pnl), 2),
            "max_drawdown_pct": round(drawdown * 100, 2), "checks": checks, "ready": all(checks.values()),
            "recent": closed[-15:][::-1]}


def position_rows(priced: list, portfolio, today: date) -> list:
    """`priced`: positions as the portfolio summary gives them, each with `priced` and `stale`."""
    out = []
    for p in priced:
        pos = portfolio.positions[p["symbol"]]
        stop, target = pos.get("stop_loss") or 0, pos.get("target_price") or 0
        now = p["current"] if p["priced"] else None
        entry_charges = pos.get("entry_charges", 0.0)
        net = None
        if now:   # what selling now would leave after both sides' charges
            net = (now - pos["entry_price"]) * pos["quantity"] - entry_charges \
                - leg_charges(now, pos["quantity"], "SELL")["total"]
        opened = pos.get("opened_at")
        out.append({
            "symbol": p["symbol"], "quantity": pos["quantity"], "entry": round(pos["entry_price"], 2),
            "price": now, "stale": bool(p["stale"]), "net": None if net is None else round(net, 2),
            "stop": stop or None, "target": target or None,
            "to_stop_pct": round((now - stop) / now * 100, 2) if now and stop else None,
            "loss_at_stop": round(open_risk({p["symbol"]: pos}), 2),
            "days": (today - date.fromisoformat(opened[:10])).days if opened else None,
            "note": AT_STOP_NOTE if now and stop and now <= stop else "" if stop else "No stop",
        })
    return out


def live(scan: dict | None, portfolio, priced: list, today: date, last_session: date,
         realized_today: float, *, capital: float, risk_pct: float, max_positions: int,
         max_portfolio_risk: float, max_daily_loss_pct: float) -> dict:
    """The whole page: the ledger as it is NOW, plus the last market scan."""
    scan = scan or {}
    positions = position_rows(priced, portfolio, today)
    warnings = []
    unpriced = [p["symbol"] for p in positions if p["price"] is None or p["stale"]]
    loss = day_loss(portfolio.positions, {p["symbol"]: p["price"] for p in positions}, realized_today) \
        if not unpriced else None
    limit = capital * max_daily_loss_pct

    blocked = entry_block(portfolio.closed_trades, portfolio.initial_capital, "", today, portfolio.dd_reviewed,
                          locked=portfolio.dd_locked)
    if not blocked and realized_today <= -limit:
        blocked = "Daily loss limit reached. No new entries today."
    if not blocked and loss is not None and loss <= -limit:
        blocked = "Daily loss limit reached, counting open losses. No new entries today."
    if not blocked and len(portfolio.positions) >= max_positions:
        blocked = f"Already holding the maximum of {max_positions} positions."
    if unpriced:
        warnings.append(f"No fresh price for {', '.join(unpriced)}: today's loss cannot be checked.")
    warnings += [f"{p['symbol']}: {p['note'].lower()}." for p in positions if p["note"] and not p["stale"]]

    market_date = (scan.get("market") or {}).get("date")
    old = not market_date or market_date < str(last_session)
    if scan and old:
        warnings.append(f"The market scan is out of date: it ends {market_date or 'nowhere'}, "
                        f"the last session was {last_session}. Scan again.")
    # a missed stop stops mattering once the position is gone
    warnings += [m["text"] for m in scan.get("missed", []) if m["symbol"] in portfolio.positions]
    warnings += scan.get("notes", [])

    found = [] if old or blocked else size(scan.get("ranked", []), portfolio, capital, today,
                                           risk_pct, max_positions, max_portfolio_risk)
    return {
        "scan": {"made": scan.get("made"), "old": old} if scan else None,
        "market": scan.get("market"), "rule": scan.get("rule"), "tested": scan.get("tested"),
        "warnings": warnings, "blocked": blocked, "candidates": found,
        "unchecked": bool(unpriced),      # the ticket refuses a buy until every holding has a price
        "limits": {
            "capital": capital, "cash": round(portfolio.cash, 2),
            "positions": len(portfolio.positions), "max_positions": max_positions,
            "open_risk": round(open_risk(portfolio.positions), 2),
            "max_open_risk": round(capital * max_portfolio_risk, 2),
            "risk_per_trade": round(capital * risk_pct, 2),
            "realized_today": round(realized_today, 2), "daily_loss_limit": round(limit, 2),
        },
        "positions": positions,
        "journal": journal(portfolio, today, bool(scan.get("rule"))),
    }
