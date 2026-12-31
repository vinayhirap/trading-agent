"""
Forward test: what would each TradingView strategy have earned on YOUR capital?

Rebuilt from the alert log and the local NSE daily store on every run, so there is no state to
corrupt. NSE cash shares, long only, one portfolio per strategy, the same risk gate and entry blocks as paper trades.

Fill rules (daily bars, deliberately pessimistic):
  entry   next trading day's open after the alert, plus slippage
  stop    at the stop, or at the open if the share opens below it
  both    if stop and target are both inside one day, the stop is assumed
  exit    an exit alert fills at the next day's open; otherwise close after MAX_DAYS sessions
"""
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.data.nse_store import DATA_DIR as NSE_DIR
from src.risk.costs import round_trip
from src.risk.guard import check_order, max_quantity
from src.risk.protections import entry_block

SLIPPAGE = 0.0005
MAX_DAYS = 20
MIN_TURNOVER = 5e7          # Rs 5 crore a day; below this, warn
STALE_SESSIONS = 10


@dataclass
class Limits:
    capital: float
    risk_pct: float = 0.02
    daily_loss_pct: float = 0.02
    positions: int = 3
    portfolio_risk: float = 0.05


def limits_from_settings() -> Limits:
    from config.settings import settings
    return Limits(settings.INITIAL_CAPITAL, settings.MAX_RISK_PER_TRADE, settings.MAX_DAILY_LOSS_PCT,
                  settings.MAX_OPEN_POSITIONS, settings.MAX_PORTFOLIO_RISK)


# ── prices ──────────────────────────────────────────────────────────────────
def candidates(symbol: str) -> list[str]:
    """TradingView writes M&M as M_M and BAJAJ-AUTO as BAJAJ_AUTO."""
    return list(dict.fromkeys([symbol, symbol.replace("_", "&"), symbol.replace("_", "-")]))


def load_history(symbols, nse_dir: Path = NSE_DIR) -> tuple[dict, list]:
    """({symbol: bars}, store trading days) for the asked symbols only, following renames."""
    path = Path(nse_dir) / "prices.parquet"
    if not path.exists():
        return {}, []
    wanted = {s: candidates(s) for s in symbols}
    names = sorted({n for c in wanted.values() for n in c})
    days = sorted(pd.read_parquet(path, columns=["date"])["date"].unique())
    if not names:
        return {}, days
    hits = pd.read_parquet(path, columns=["symbol", "sid", "date"], filters=[("symbol", "in", names)])
    if hits.empty:
        return {}, days
    bars = pd.read_parquet(path, filters=[("sid", "in", [int(s) for s in hits["sid"].unique()])])
    out = {}
    for symbol, options in wanted.items():
        for name in options:
            found = hits[hits["symbol"] == name]
            if len(found):
                sid = found.sort_values("date")["sid"].iloc[-1]     # a reused ticker: the latest company
                out[symbol] = bars[bars["sid"] == sid].sort_values("date").reset_index(drop=True)
                break
    return out, days


def in_terms_of(bars: pd.DataFrame, day: pd.Timestamp) -> pd.DataFrame:
    """Prices as they were quoted on `day`, so a later split or bonus does not look like a crash."""
    before = bars[bars["date"] <= day]
    base = before["adj_factor"].iloc[-1] if len(before) else bars["adj_factor"].iloc[0]
    out = bars.copy()
    for c in ("open", "high", "low", "close"):
        out[c] = out[c] * out["adj_factor"] / base
    return out


# ── the trade check sent to the phone ───────────────────────────────────────
def closed_record(trades: list, before=None) -> list:
    """Closed trades, oldest first, in the form the entry blocks read."""
    done = [t for t in trades if t["exit_date"] is not None and (before is None or t["exit_date"] < before)]
    return [{"symbol": t["symbol"], "pnl": t["net"], "date": t["exit_date"].date().isoformat()}
            for t in sorted(done, key=lambda t: t["exit_date"])]


def check_alert(alert: dict, bars: pd.DataFrame | None, limits: Limits, held: dict,
                closed: list | None = None) -> dict:
    """Size a buy alert and list reasons for care. `held` is this strategy's open positions."""
    known = alert.get("surveillance") or {}
    reject, warn = list(known.get("reject", [])), list(known.get("warn", []))
    product = alert.get("product", "delivery")
    qty, price, stop = 0, alert["price"], alert["stop"]
    if alert["exchange"] != "NSE":
        reject.append("Only NSE shares are checked.")
    if stop is None:
        reject.append("No stop. Every position needs one.")
    elif stop >= price:
        reject.append("The stop is not below the price.")
    if bars is None:
        warn.append("Symbol not found in the local NSE store.")
    else:
        last = bars.iloc[-1]
        if last["series"] != "EQ":
            reject.append(f"Trade-to-trade series {last['series']} (restricted by the exchange).")
        turnover = bars["turnover"].tail(126).median()
        if turnover < MIN_TURNOVER:
            warn.append(f"Thinly traded: median Rs {turnover / 1e7:.1f} crore a day.")
        if abs(price / last["close"] - 1) > 0.2:
            warn.append(f"Price is far from the stored close {last['close']:,.2f} "
                        f"({last['date']:%d %b %Y}). Check the symbol.")
    blocked = entry_block(closed or [], limits.capital, alert["symbol"],
                          pd.Timestamp(alert["day"]).date())
    if blocked:
        reject.append(blocked.split(" Review")[0])
    if alert["symbol"] in held:
        reject.append("This strategy already holds it. No adding.")
    if not reject:
        if product == "intraday":
            if len(held) < limits.positions:
                qty = max_quantity(price, stop * (1 - SLIPPAGE), limits.capital, limits.capital,
                                   limits.risk_pct, product=product)
        else:
            qty = _size(alert["symbol"], price, stop, limits, held, limits.capital, 0.0)
        if not qty:
            reject.append("Even 1 share breaks a risk, cash or position limit.")
    result = {"qty": qty, "reject": reject, "warn": warn}
    if qty:
        fill = stop * (1 - SLIPPAGE)
        charges = round_trip(price, fill, qty, product)
        result.update(cost=price * qty, loss_at_stop=(price - fill) * qty + charges,
                      charges=charges, breakeven=round_trip(price, price, qty, product) / qty)
    return result


def _size(symbol, price, stop, limits: Limits, held: dict, cash: float, realized_today: float,
          prices: dict | None = None) -> int:
    stop *= 1 - SLIPPAGE            # the stop fill slips too; size for what is really lost
    qty = max_quantity(price, stop, limits.capital, cash, limits.risk_pct)
    while qty > 0:
        ok, _ = check_order(side="BUY", qty=qty, price=price, stop_loss=stop, cash=cash,
                            capital=limits.capital, positions=held, symbol=symbol,
                            realized_today=realized_today, max_risk_pct=limits.risk_pct,
                            max_daily_loss_pct=limits.daily_loss_pct, max_positions=limits.positions,
                            max_portfolio_risk=limits.portfolio_risk, prices=prices)
        if ok:
            return qty
        qty -= 1
    return 0


def _close_before(trade: dict, date) -> float:
    seen = trade["closes"][trade["closes"].index < date]
    return float(seen.iloc[-1]) if len(seen) else trade["entry"]


# ── replay ──────────────────────────────────────────────────────────────────
def _walk(bars: pd.DataFrame, i: int, stop: float, target: float | None, exit_day, days: list) -> dict:
    """From entry bar i to the exit, or still open."""
    for j in range(i, len(bars)):
        b = bars.iloc[j]
        if j > i and b["open"] <= stop:
            price, why = b["open"], "gap below stop"
        elif exit_day is not None and b["date"] > exit_day and j > i:
            price, why = b["open"], "exit alert"
        elif b["low"] <= stop:
            price, why = stop, "stop"
        elif target and j > i and b["open"] >= target:
            price, why = b["open"], "target"
        elif target and b["high"] >= target:
            price, why = target, "target"
        elif j - i + 1 >= MAX_DAYS:
            price, why = b["close"], "time limit"
        else:
            continue
        return {"exit_date": b["date"], "exit": price * (1 - SLIPPAGE), "why": why}
    if sum(d > bars["date"].iloc[-1] for d in days) > STALE_SESSIONS:
        return {"exit_date": bars["date"].iloc[-1], "exit": bars["close"].iloc[-1] * (1 - SLIPPAGE),
                "why": "stopped trading"}
    return {"exit_date": None, "exit": None, "why": "open", "last": bars["close"].iloc[-1]}


def replay(alerts: list[dict], history: dict, days: list, limits: Limits, same_day: dict | None = None) -> dict:
    """{strategy: {"trades": [...], "skipped": [(alert, reason)]}}. `same_day` is {strategy: intraday trades}."""
    books: dict = {}
    # intraday alerts are scored on 5-minute candles, in intraday.py
    alerts = sorted((a for a in alerts if a.get("product") != "intraday"), key=lambda a: a["received"])
    for n, a in enumerate(alerts):
        book = books.setdefault(a["strategy"], {"trades": [], "skipped": []})
        if a["action"] != "buy":
            continue
        skip = book["skipped"].append
        bars = history.get(a["symbol"])
        if a["exchange"] != "NSE" or bars is None:
            skip((a, "not an NSE share in the local store"))
            continue
        if a["stop"] is None or a["stop"] >= a["price"]:
            skip((a, "no valid stop"))
            continue
        if a.get("surveillance", {}).get("reject"):
            skip((a, "under NSE surveillance"))
            continue
        day = pd.Timestamp(a["day"])
        bars = in_terms_of(bars, day)
        later = bars.index[bars["date"] > day]
        if not len(later):
            skip((a, "waiting for the next day's prices"))
            continue
        i = int(later[0])
        bar = bars.iloc[i]
        if bar["series"] != "EQ":
            skip((a, f"series {bar['series']}"))
            continue
        if bar["open"] <= a["stop"]:
            skip((a, "opened at or below the stop"))
            continue
        entry = bar["open"] * (1 + SLIPPAGE)
        date = bar["date"]
        exit_day = next((pd.Timestamp(x["day"]) for x in alerts[n + 1:]
                         if x["action"] == "exit" and x["strategy"] == a["strategy"]
                         and x["symbol"] == a["symbol"]), None)
        if exit_day is not None and exit_day < date:
            skip((a, "exit alert came before the fill (intraday signals are not scored)"))
            continue
        open_now = {t["symbol"]: t for t in book["trades"] if t["exit_date"] is None or t["exit_date"] >= date}
        closed = [t for t in book["trades"] if t["exit_date"] is not None and t["exit_date"] < date]
        if a["symbol"] in open_now:
            skip((a, "already held"))
            continue
        cash = limits.capital + sum(t["net"] for t in closed) - sum(t["entry"] * t["qty"] for t in open_now.values())
        other = (same_day or {}).get(a["strategy"], [])
        cash += sum(t["net"] for t in other if t["exit_date"].normalize() < date)
        held = {s: {"quantity": t["qty"], "entry_price": t["entry"], "stop_loss": t["stop"]}
                for s, t in open_now.items()}
        blocked = entry_block(closed_record(book["trades"], date), limits.capital, a["symbol"], date.date())
        if blocked:
            skip((a, blocked.split(":")[0] if ":" in blocked else "pause after 3 losses in a row"))
            continue
        # only what was known on the alert day: exits later on the entry day have not happened yet
        today = sum(t["net"] for t in book["trades"] if t["exit_date"] == day) \
            + sum(t["net"] for t in other if t["exit_date"].normalize() == day)
        marks = {s: _close_before(t, date) for s, t in open_now.items()}
        qty = _size(a["symbol"], entry, a["stop"], limits, held, max(0.0, cash), today, marks)
        if not qty:
            skip((a, "risk, cash or position limit"))
            continue
        result = _walk(bars, i, a["stop"], a["target"], exit_day, days)
        trade = {"symbol": a["symbol"], "entry_date": date, "entry": entry, "qty": qty,
                 "stop": a["stop"], "closes": bars.set_index("date")["close"], **result}
        price = result["exit"] if result["exit"] is not None else result["last"]
        trade["charges"] = round_trip(entry, price, qty)
        trade["net"] = (price - entry) * qty - trade["charges"]
        book["trades"].append(trade)
    return books


def _drawdown(trades: list, capital: float) -> float:
    """Largest fall from a peak, day by day, with open positions valued at that day's close."""
    days = {t["exit_date"].normalize() for t in trades if t["exit_date"] is not None}
    for t in trades:
        closes = t.get("closes")
        if closes is not None:
            end = closes.index[-1] if t["exit_date"] is None else t["exit_date"]
            days.update(closes.index[(closes.index >= t["entry_date"]) & (closes.index <= end)])
    peak, worst = capital, 0.0
    for day in sorted(days):
        equity = capital
        for t in trades:
            if t["exit_date"] is not None and t["exit_date"].normalize() <= day:
                equity += t["net"]
            elif t.get("closes") is not None and t["entry_date"] <= day:
                seen = t["closes"][t["closes"].index <= day]
                equity += (seen.iloc[-1] - t["entry"]) * t["qty"] - t["charges"]
        peak = max(peak, equity)
        worst = max(worst, (peak - equity) / peak)
    return float(worst)


def summary(book: dict, capital: float, market: pd.Series | None = None) -> dict:
    closed = sorted((t for t in book["trades"] if t["exit_date"] is not None), key=lambda t: t["exit_date"])
    drawdown = _drawdown(book["trades"], capital)
    n = len(closed)
    net = sum(t["net"] for t in closed)
    span = (max(t["exit_date"] for t in closed) - min(t["entry_date"] for t in closed)).days if n else 0
    gains = sum(t["net"] for t in closed if t["net"] > 0)
    losses = -sum(t["net"] for t in closed if t["net"] < 0)
    curve = [capital]
    for t in closed:
        curve.append(curve[-1] + t["net"])
    nifty = None
    if n:
        from src.integrations.benchmark import hold_return
        nifty = hold_return(market, min(t["entry_date"] for t in closed), closed[-1]["exit_date"], capital)
    if n < 50 or span < 90:
        verdict = f"NOT ENOUGH DATA ({n}/50 closed trades, {span}/90 days)"
    elif net <= 0:
        verdict = "FAILED: loses money after costs"
    elif nifty is None:
        verdict = "positive after costs; NIFTY 50 history is missing, so not compared"
    elif net / capital <= nifty:
        verdict = "FAILED: holding NIFTY 50 did better"
    else:
        verdict = "beats NIFTY 50 after costs on paper; not proof it will continue"
    return {"profit_factor": gains / losses if losses else None, "curve": curve,
            "open_net": sum(t["net"] for t in book["trades"] if t["exit_date"] is None),
            "return": net / capital, "nifty": nifty, "closed": n, "open": len(book["trades"]) - n, "skipped": len(book["skipped"]),
            "win_rate": sum(t["net"] > 0 for t in closed) / n if n else 0.0,
            "expectancy": net / n if n else 0.0, "net": net,
            "charges": sum(t["charges"] for t in closed), "max_drawdown": drawdown, "verdict": verdict}


def all_books(alerts: list[dict], limits: Limits, nse_dir: Path = NSE_DIR, data_dir: Path | None = None):
    """(books by name, last day in the daily store or None). Intraday books are named apart."""
    from src.integrations import intraday
    data_dir = data_dir or intraday.DATA_DIR
    swing = [a for a in alerts if not intraday.is_intraday(a)]
    history, days = load_history({a["symbol"] for a in swing}, nse_dir)
    books, same_day, before = {}, {}, None
    for _ in range(5):          # each side changes the other's money; repeat until the trades settle
        books = replay(swing, history, days, limits, same_day) if days else {}
        day_books = intraday.replay(alerts, limits, data_dir, {k: v["trades"] for k, v in books.items()})
        same_day = {k: v["trades"] for k, v in day_books.items()}
        now = [(k, t["symbol"], t["entry_date"], t["qty"])
               for group in (books, day_books) for k, v in group.items() for t in v["trades"]]
        if now == before:
            break
        before = now
    books.update({f"{k} (intraday)": v for k, v in day_books.items()})
    return books, (pd.Timestamp(days[-1]) if days else None)


def report(alerts: list[dict], limits: Limits, nse_dir: Path = NSE_DIR, data_dir: Path | None = None) -> str:
    if not alerts:
        return "No alerts received yet."
    books, as_of = all_books(alerts, limits, nse_dir, data_dir)
    if as_of is None and not books:
        return "No NSE daily store. Run win\\nse_sync.ps1 first."
    daily = f"daily prices to {as_of:%d %b %Y}" if as_of is not None else "no NSE daily store"
    lines = [f"Forward test, {daily}, capital Rs {limits.capital:,.0f}"]
    from src.integrations import benchmark
    market = benchmark.load(data_dir or benchmark.DATA_DIR)
    for name, book in sorted(books.items()):
        s = summary(book, limits.capital, market)
        against = "not compared" if s["nifty"] is None else f"{s['nifty']:+.1%}"
        lines += ["", name, f"  {s['verdict']}",
                  f"  return on capital {s['return']:+.1%}, NIFTY 50 same dates {against}",
                  f"  closed {s['closed']}, open {s['open']}, skipped {s['skipped']}",
                  f"  win rate {s['win_rate']:.0%}, expectancy Rs {s['expectancy']:,.2f}, "
                  f"net Rs {s['net']:,.0f}, charges Rs {s['charges']:,.0f}, "
                  f"max drawdown {s['max_drawdown']:.1%}"]
        reasons = pd.Series([r for _, r in book["skipped"]], dtype=str).value_counts()
        lines += [f"  skipped: {reason} ({count})" for reason, count in reasons.items()]
    lines += ["", "Past paper results do not promise future returns."]
    return "\n".join(lines)
