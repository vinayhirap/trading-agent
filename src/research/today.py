"""What the Today page shows. Pure functions over data passed in, so they can be tested."""
from datetime import date

import pandas as pd

from src.research.rules import GRID, STOP_ATR, features, pick
from src.risk.guard import max_quantity, open_risk
from src.risk.protections import MAX_DRAWDOWN, entry_block, max_drawdown

NEEDED_TRADES, NEEDED_DAYS = 50, 90


def regime(market: pd.Series) -> dict:
    avg = market.rolling(200).mean()
    return {"date": str(market.index[-1].date()), "nifty": round(float(market.iloc[-1]), 2),
            "avg200": round(float(avg.iloc[-1]), 2), "uptrend": bool(market.iloc[-1] > avg.iloc[-1])}


def candidates(data: dict, rule: str, portfolio, capital: float, today: date,
               risk_pct: float, max_positions: int, max_portfolio_risk: float) -> list:
    """At most one per free slot (never more than 3), sized from the risk limit."""
    market, day = data["market"], data["market"].index[-1]
    rows = {}
    for key, df in data["prices"].items():
        if df.index[-1] != day:
            continue
        rows[key] = features(df, market, rule, GRID[rule][0]).iloc[-1]
    allowed = set(rows) if data["eligible"] is None else data["eligible"](day)
    held = {k for k, name in data["names"].items() if name in portfolio.positions}
    slots = min(3, max_positions - len(portfolio.positions))
    room = max_portfolio_risk - open_risk(portfolio.positions) / capital
    out = []
    for key in pick(rows, held, allowed):
        if len(out) >= slots:
            break
        name, row = data["names"][key], rows[key]
        if entry_block(portfolio.closed_trades, portfolio.initial_capital, name, today, portfolio.dd_reviewed):
            continue
        close, stop = float(row["close"]), float(row["close"] - STOP_ATR * row["atr"])
        qty = max_quantity(close, stop, capital, portfolio.cash, max(0.0, min(risk_pct, room)))
        if qty < 1:
            continue
        out.append({"symbol": name, "close": round(close, 2), "stop": round(stop, 2), "quantity": qty,
                    "loss_at_stop_rs": round(open_risk({name: {
                        "quantity": qty, "entry_price": close, "stop_loss": stop}}), 0),
                    "chart": [round(float(x), 2) for x in data["prices"][key]["close"].iloc[-120:]]})
    return out


def journal(portfolio, today: date, rule_passed: bool) -> dict:
    closed, capital = portfolio.closed_trades, portfolio.initial_capital
    pnl = [t["pnl"] for t in closed]
    first = min((t["timestamp"][:10] for t in portfolio.trade_log), default=None)
    days = (today - date.fromisoformat(first)).days if first else 0
    expectancy = round(sum(pnl) / len(pnl), 2) if pnl else None
    drawdown = max_drawdown(closed, capital)
    checks = {
        "A rule passed the backtest": rule_passed,
        f"{NEEDED_TRADES} closed paper trades": len(pnl) >= NEEDED_TRADES,
        "3 months of paper trading": days >= NEEDED_DAYS,
        "Expectancy after costs is positive": bool(expectancy and expectancy > 0),
        f"Drawdown stayed under {MAX_DRAWDOWN:.0%}": bool(pnl) and drawdown < MAX_DRAWDOWN,
    }
    return {"closed": len(pnl), "days": days, "expectancy_rs": expectancy, "net_rs": round(sum(pnl), 2),
            "max_drawdown_pct": round(drawdown * 100, 2), "checks": checks, "ready": all(checks.values()),
            "recent": closed[-15:][::-1]}
