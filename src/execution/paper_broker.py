# trading-agent/src/execution/paper_broker.py
"""
Paper trading broker — simulates real execution with realistic fills.

Simulates:
- Market order slippage (0.05% by default)
- Brokerage fees (Zerodha flat ₹20/order or 0.03% whichever is lower)
- STT, exchange charges for equity delivery
- Order rejection if outside market hours (configurable)

This is your default execution engine. Switch to LiveBroker only after
3+ months of profitable paper trading.
"""
import time
import uuid
from contextlib import contextmanager
from datetime import date, datetime, timedelta, timezone
from dataclasses import dataclass, field
from functools import wraps
from pathlib import Path
import json
import os
import threading
from loguru import logger

from src.risk import corporate
from src.risk.costs import leg_charges
from src.risk.protections import MAX_DRAWDOWN, entry_block, max_drawdown, whole_trades
from src.risk.models import TradeOrder, OrderStatus, OrderSide


def _today_ist() -> str:
    return datetime.now(timezone(timedelta(hours=5, minutes=30))).date().isoformat()


_LOCK = threading.RLock()     # threads of this process; the lock file covers other processes
_depth = 0


def _lock_file(handle, timeout: float = 10.0) -> None:
    give_up = time.monotonic() + timeout
    while True:
        try:
            if os.name == "nt":
                import msvcrt
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return
        except OSError:
            if time.monotonic() > give_up:
                raise TimeoutError("The paper ledger is busy in another process. Try again.")
            time.sleep(0.05)


@contextmanager
def _ledger_lock(path: Path):
    """One reader or writer of the ledger at a time. Re-entrant: exits call execute()."""
    global _depth
    with _LOCK:
        if _depth:
            yield False
            return
        with open(path.with_name(path.name + ".lock"), "a+b") as handle:
            _lock_file(handle)          # closing the file releases it
            _depth = 1
            try:
                yield True
            finally:
                _depth = 0
                if os.name == "nt":
                    import msvcrt
                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)


def notify_exit(record, reason: str, pnl: float) -> None:
    """Telegram note for a paper position closed by its stop or target."""
    try:
        from src.alerts.daily_summary import NotificationPrefs
        if not NotificationPrefs.load().is_enabled("trade_executed"):
            return
        from src.alerts.telegram_sender import TelegramSender
        TelegramSender().send_auto_exit(record.symbol, f"Paper {reason} hit", record.fill_price, pnl)
    except Exception as e:
        logger.debug(f"Exit notification failed: {type(e).__name__}")


@dataclass
class ExecutionRecord:
    """Complete record of a paper trade execution."""
    execution_id:   str
    order_id:       str
    symbol:         str
    side:           str
    quantity:       int
    requested_price: float
    fill_price:     float          # after slippage
    slippage:       float          # ₹ slippage cost
    brokerage:      float
    stt:            float
    other_charges:  float
    total_charges:  float
    net_cost:       float          # total ₹ outflow including all charges
    timestamp:      datetime
    is_paper:       bool = True

    @property
    def charges_pct(self) -> float:
        return self.total_charges / (self.fill_price * self.quantity)


@dataclass
class PaperPortfolio:
    """Paper trading portfolio state — persisted to JSON."""
    cash:           float
    initial_capital: float
    positions:      dict = field(default_factory=dict)
    trade_log:      list = field(default_factory=list)
    closed_trades:  list = field(default_factory=list)
    daily_pnl:      dict = field(default_factory=dict)   # IST date -> realised net P&L
    total_charges:  float = 0.0
    dd_reviewed:    int = 0      # closed trades already reviewed after a drawdown lock
    dd_locked:      bool = False # set by open losses; only a review clears it
    dd_open_seen:   float = 0.0  # open loss last seen while locked
    dd_open_ack:    float = 0.0  # open loss the owner has already reviewed


def _writes(method):
    """Lock the ledger and re-read it, so a change made elsewhere is not overwritten."""
    @wraps(method)
    def run(self, *args, **kwargs):
        with _ledger_lock(self.LOG_PATH) as outer:
            # only when someone else has written since this copy last read or saved
            if outer and self.LOG_PATH.exists() and self.LOG_PATH.read_bytes() != self._seen:
                self.portfolio = self._load_or_create(self.portfolio.initial_capital)
            return method(self, *args, **kwargs)
    return run


class PaperBroker:
    """
    Realistic paper trading execution engine.

    Key realism features:
    - Slippage on market orders (worse fills at high volume or volatile stocks)
    - Full Indian brokerage cost stack (STT, GST, stamp duty, exchange charges)
    - Persistent trade log (survives restarts)
    - Position tracking with unrealised P&L

    Usage:
        broker = PaperBroker(initial_capital=100_000)
        record = broker.execute(approved_order, current_price=1350)
    """

    # in the project folder, whichever folder the app is started from
    LOG_PATH = Path(__file__).resolve().parents[2] / "data" / "paper_trades.json"
    BACKUPS_KEPT = 14

    def __init__(
        self,
        initial_capital: float = 100_000,
        slippage_pct:    float = 0.0005,    # 0.05% slippage on market orders
        is_intraday:     bool  = False,
    ):
        self.slippage_pct    = slippage_pct
        self.is_intraday     = is_intraday
        self.LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with _ledger_lock(self.LOG_PATH):
            self.portfolio = self._load_or_create(initial_capital)
        logger.debug(
            f"PaperBroker ready | "
            f"cash=₹{self.portfolio.cash:,.0f} | "
            f"positions={len(self.portfolio.positions)}"
        )

    # ── Main execute method ───────────────────────────────────────────────────

    @_writes
    def execute(self, order: TradeOrder, current_price: float, on: str | None = None,
                reason: str = "manual") -> ExecutionRecord:
        """
        Simulate execution of an approved TradeOrder.
        Returns an ExecutionRecord with full cost breakdown.
        """
        if order.status != OrderStatus.APPROVED:
            raise ValueError(f"Cannot execute non-approved order: {order.status}")

        if order.side == OrderSide.BUY:
            blocked = entry_block(self.portfolio.closed_trades, self.portfolio.initial_capital,
                                  order.symbol, date.fromisoformat(_today_ist()),
                                  self.portfolio.dd_reviewed, locked=self.portfolio.dd_locked)
            if blocked:
                raise ValueError(blocked)
            if order.target_price and order.target_price <= current_price * (1 + self.slippage_pct):
                raise ValueError("The target must be above the buy price, or left empty.")

        # Simulate slippage — buy fills slightly higher, sell slightly lower
        if order.side == OrderSide.BUY:
            fill_price = current_price * (1 + self.slippage_pct)
        else:
            fill_price = current_price * (1 - self.slippage_pct)

        fill_price = round(fill_price, 2)
        trade_value = order.quantity * fill_price
        slippage_cost = abs(fill_price - current_price) * order.quantity

        # Calculate charges
        charges = self._calculate_charges(
            trade_value, order.side, order.quantity, fill_price
        )

        # Total cost (BUY = outflow, SELL = reduces inflow)
        if order.side == OrderSide.BUY:
            net_cost = trade_value + charges["total"]
            if net_cost > self.portfolio.cash:
                raise ValueError(
                    f"Insufficient paper cash: need ₹{net_cost:,.0f} "
                    f"have ₹{self.portfolio.cash:,.0f}"
                )
            self.portfolio.cash -= net_cost
            self._open_position(order, fill_price, charges["total"])
        else:
            held = self.portfolio.positions.get(order.symbol, {}).get("quantity", 0)
            if order.quantity > held:
                raise ValueError(f"Cannot sell {order.quantity} {order.symbol}: holding {held}")
            net_cost = trade_value - charges["total"]
            self.portfolio.cash += net_cost
            self._close_position(order.symbol, order.quantity, fill_price, charges["total"], on, reason)

        record = ExecutionRecord(
            execution_id    = str(uuid.uuid4())[:8],
            order_id        = order.order_id,
            symbol          = order.symbol,
            side            = order.side.value,
            quantity        = order.quantity,
            requested_price = current_price,
            fill_price      = fill_price,
            slippage        = round(slippage_cost, 2),
            brokerage       = charges["brokerage"],
            stt             = charges["stt"],
            other_charges   = charges["other"],
            total_charges   = charges["total"],
            net_cost        = round(net_cost, 2),
            timestamp       = datetime.now(timezone.utc),
        )

        self.portfolio.total_charges += charges["total"]
        self.portfolio.trade_log.append(self._record_to_dict(record))
        self._save()

        logger.info(
            f"PAPER FILL: {order.side.value} {order.quantity}x {order.symbol} "
            f"@ ₹{fill_price:.2f} (slippage=₹{slippage_cost:.0f} "
            f"charges=₹{charges['total']:.0f}) | "
            f"cash=₹{self.portfolio.cash:,.0f}"
        )
        return record

    @_writes
    def check_exits(self, prices: dict[str, float]) -> list[ExecutionRecord]:
        """Sell any holding whose stop or target the given prices have reached."""
        done = []
        for symbol, pos in list(self.portfolio.positions.items()):
            price = prices.get(symbol)
            stop, target = pos.get("stop_loss") or 0, pos.get("target_price") or 0
            if not price or price <= 0:
                continue
            if not self._after_actions(symbol, pos, price):
                continue
            stop, target = pos.get("stop_loss") or 0, pos.get("target_price") or 0
            if stop and price <= stop:
                fill_at = price       # a gap through the stop fills at the worse price
            elif target and price >= target:
                fill_at = target      # a limit order, so no better than the target
            else:
                continue
            order = TradeOrder(
                order_id=str(uuid.uuid4())[:8], symbol=symbol,
                created_at=datetime.now(timezone.utc), side=OrderSide.SELL,
                quantity=pos["quantity"], entry_price=fill_at, stop_loss=stop,
                target_price=target, status=OrderStatus.APPROVED, confidence=0.0,
            )
            why = "stop-loss" if fill_at <= stop else "target"
            record = self.execute(order, current_price=fill_at, reason=why)
            done.append(record)
            # in a thread: the caller runs on the web server's event loop
            threading.Thread(target=notify_exit, daemon=True, args=(
                record, why, self.portfolio.closed_trades[-1]["pnl"])).start()
        self.update_lock(prices)
        return done

    @_writes
    def update_lock(self, prices: dict[str, float]) -> None:
        """Set the drawdown lock if realised plus open losses reach the limit. Never clears it."""
        p = self.portfolio
        priced = {s: x for s, x in p.positions.items() if (prices.get(s) or 0) > 0}
        loss = max(0.0, -sum((prices[s] - x["entry_price"]) * x["quantity"] - x.get("entry_charges", 0.0)
                             for s, x in priced.items()))
        before = (p.dd_locked, p.dd_open_seen, p.dd_open_ack)
        if len(priced) == len(p.positions):
            p.dd_open_ack = min(p.dd_open_ack, loss)       # a recovered loss can count again
        counted = [{"pnl": -max(0.0, loss - p.dd_open_ack)}]
        if max_drawdown(p.closed_trades + counted, p.initial_capital, p.dd_reviewed) >= MAX_DRAWDOWN:
            p.dd_locked = True
        if p.dd_locked:
            p.dd_open_seen = round(loss, 2)
        if before != (p.dd_locked, p.dd_open_seen, p.dd_open_ack):
            self._save()

    def _after_actions(self, symbol: str, pos: dict, price: float) -> bool:
        """Apply any split or bonus first. False: do not sell automatically, a person has to look."""
        opened = datetime.fromisoformat(pos["opened_at"]).astimezone(
            timezone(timedelta(hours=5, minutes=30))).date().isoformat() if pos.get("opened_at") else None
        after = pos.get("adjusted_through") or opened
        factor, ex_date = corporate.pending(symbol, after, _today_ist()) if after else (1.0, None)
        if factor is None:
            return self._hold(symbol, pos, f"Corporate action on {ex_date}: check quantity and stop by hand.")
        if factor != 1.0:
            exact = pos["quantity"] / factor
            quantity = int(exact + 1e-6)
            if quantity < 1:
                return self._hold(symbol, pos, f"Corporate action on {ex_date} leaves under one share.")
            self.portfolio.cash += max(exact - quantity, 0) * price          # fraction is paid out
            for key in ("entry_price", "stop_loss", "initial_stop", "target_price"):
                if pos.get(key):
                    pos[key] = round(pos[key] * factor, 4)
            pos.update(quantity=quantity, adjusted_through=ex_date)
            pos.pop("note", None)
            self._save()
            logger.warning(f"{symbol}: adjusted for a corporate action on {ex_date} (factor {factor:.4f})")
        stop = pos.get("stop_loss") or 0
        floor = corporate.UNEXPLAINED_STALE if corporate.stale() else corporate.UNEXPLAINED
        if stop and price < floor * stop:
            return self._hold(symbol, pos, "Price is far below the stop: check for a split or bonus, "
                                           "then sell by hand if the fall is real.")
        if pos.pop("note", None):
            self._save()
        return True

    def _hold(self, symbol: str, pos: dict, note: str) -> bool:
        if pos.get("note") != note:
            pos["note"] = note
            self._save()
            logger.warning(f"{symbol}: not sold automatically. {note}")
        return False

    @_writes
    def missed_exits(self, bars: dict, apply: bool = False) -> list[dict]:
        """
        Stops and targets reached while the dashboard was closed, from daily candles.
        Only days AFTER the entry day count: the order of prices within that day is unknown.
        """
        found = []
        for symbol, pos in list(self.portfolio.positions.items()):
            df = bars.get(symbol)
            stop, target = pos.get("stop_loss") or 0, pos.get("target_price") or 0
            if df is None or df.empty:
                continue
            opened = datetime.fromisoformat(pos["opened_at"]).astimezone(
                timezone(timedelta(hours=5, minutes=30))).date()
            for day, bar in df.iterrows():
                if day.date() <= opened:
                    continue
                since = pos.get("adjusted_through") or str(opened)
                if corporate.pending(symbol, since, str(day.date()))[1]:
                    found.append({"symbol": symbol, "date": str(day.date()), "price": None,
                                  "note": "corporate action: check by hand"})
                    break
                if stop and bar["low"] < (corporate.UNEXPLAINED_STALE if corporate.stale() else 0.7) * stop:
                    found.append({"symbol": symbol, "date": str(day.date()), "price": None,
                                  "note": "price far below the stop: check for a split or bonus by hand"})
                    break
                if stop and bar["low"] <= stop:          # stop first: pessimistic
                    price, note = min(bar["open"], stop), "stop"
                elif target and bar["high"] >= target:
                    price, note = target, "target"
                else:
                    continue
                found.append({"symbol": symbol, "date": str(day.date()),
                              "price": round(float(price), 2), "note": note})
                if apply:
                    self.execute(TradeOrder(
                        order_id=str(uuid.uuid4())[:8], symbol=symbol,
                        created_at=datetime.now(timezone.utc), side=OrderSide.SELL,
                        quantity=pos["quantity"], entry_price=float(price), stop_loss=stop,
                        target_price=target, status=OrderStatus.APPROVED, confidence=0.0,
                    ), current_price=float(price), on=str(day.date()),
                        reason="stop-loss" if note == "stop" else note)
                break
        return found

    @_writes
    def raise_stop(self, symbol: str, stop: float, price: float) -> None:
        """Move a stop up. Never down: that would add risk to a trade already taken."""
        pos = self.portfolio.positions.get(symbol)
        if not pos:
            raise ValueError(f"No open position in {symbol}.")
        old = pos.get("stop_loss") or 0
        if not stop > old:
            raise ValueError(f"A stop can only be raised. It is now {old:.2f}.")
        if not stop < price:
            raise ValueError(f"The stop must be below the current price, {price:.2f}.")
        pos["stop_loss"] = round(stop, 2)
        self._save()

    def value_if_sold(self, symbol: str, price: float) -> dict:
        """What selling the whole position now would leave, after slippage and every charge."""
        pos = self.portfolio.positions[symbol]
        fill = price * (1 - self.slippage_pct)
        charges = self._calculate_charges(fill * pos["quantity"], OrderSide.SELL, pos["quantity"], fill)["total"]
        net = (fill - pos["entry_price"]) * pos["quantity"] - charges - pos.get("entry_charges", 0.0)
        return {"net_pnl": round(net, 2), "exit_charges": round(charges, 2)}

    @_writes
    def mark_reviewed(self) -> None:
        """Lift a drawdown lock after the owner has looked at the trades."""
        p = self.portfolio
        p.dd_reviewed = len(p.closed_trades)
        if p.dd_locked:
            p.dd_open_ack, p.dd_locked = p.dd_open_seen, False
        self._save()

    # ── Portfolio queries ─────────────────────────────────────────────────────

    def get_portfolio_summary(self, prices: dict[str, float] = None) -> dict:
        """Get current portfolio value and P&L."""
        prices = prices or {}
        positions_value = 0.0
        position_details = []

        for sym, pos in self.portfolio.positions.items():
            current = prices.get(sym, pos["entry_price"])
            mkt_val = pos["quantity"] * current
            cost    = pos["quantity"] * pos["entry_price"]
            pnl     = mkt_val - cost
            positions_value += mkt_val
            position_details.append({
                "symbol":       sym,
                "quantity":     pos["quantity"],
                "entry":        pos["entry_price"],
                "current":      current,
                "market_value": round(mkt_val, 2),
                "pnl":          round(pnl, 2),
                "pnl_pct":      round(pnl / cost * 100, 2) if cost > 0 else 0,
                "note":         pos.get("note", ""),
                "stop_loss":    pos.get("stop_loss", 0),
                "target":       pos.get("target_price", 0),
            })

        total_value = self.portfolio.cash + positions_value
        total_pnl   = total_value - self.portfolio.initial_capital
        pnls   = [t["pnl"] for t in whole_trades(self.portfolio.closed_trades, self.portfolio.positions)]
        wins   = [p for p in pnls if p > 0]
        losses = [p for p in pnls if p <= 0]

        def avg(xs):
            return round(sum(xs) / len(xs), 2) if xs else None

        return {
            "cash":            round(self.portfolio.cash, 2),
            "positions_value": round(positions_value, 2),
            "total_value":     round(total_value, 2),
            "total_pnl":       round(total_pnl, 2),
            "total_pnl_pct":   round(total_pnl / self.portfolio.initial_capital * 100, 2),
            "total_charges":   round(self.portfolio.total_charges, 2),
            "n_trades":        len(self.portfolio.trade_log),
            "n_positions":     len(self.portfolio.positions),
            "positions":       position_details,
            "capital":         self.portfolio.initial_capital,
            "closed_trades":   self.portfolio.closed_trades[-50:][::-1],
            "n_closed":        len(pnls),
            "win_rate":        round(len(wins) / len(pnls) * 100, 1) if pnls else None,
            "avg_win":         avg(wins),
            "avg_loss":        avg(losses),
            "expectancy":      avg(pnls),
            "best_trade":      max(pnls, default=None),
            "worst_trade":     min(pnls, default=None),
        }

    def get_trade_history(self) -> list[dict]:
        return self.portfolio.trade_log.copy()

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _calculate_charges(self, trade_value: float, side: OrderSide, quantity: int, price: float) -> dict:
        product = "intraday" if self.is_intraday else "delivery"
        return leg_charges(price, quantity, side.value, product)

    def realized_today(self) -> float:
        return float(self.portfolio.daily_pnl.get(_today_ist(), 0.0))

    def _open_position(self, order: TradeOrder, fill_price: float, charges: float) -> None:
        old = self.portfolio.positions.get(order.symbol)
        qty, price = order.quantity, fill_price
        if old:  # adding to a position: average the price, never overwrite the holding
            qty   = old["quantity"] + order.quantity
            price = (old["quantity"] * old["entry_price"] + order.quantity * fill_price) / qty
        self.portfolio.positions[order.symbol] = {
            "quantity":      qty,
            "entry_price":   round(price, 4),
            "stop_loss":     order.stop_loss,
            "initial_stop":  (old or {}).get("initial_stop", order.stop_loss),
            "target_price":  order.target_price or (old or {}).get("target_price", 0),
            "side":          "BUY",
            "entry_charges": charges + (old or {}).get("entry_charges", 0.0),
            "opened_at":     (old or {}).get("opened_at", datetime.now(timezone.utc).isoformat()),
            **({"adjusted_through": old["adjusted_through"]} if (old or {}).get("adjusted_through") else {}),
        }

    def _close_position(self, symbol: str, quantity: int, fill_price: float, charges: float,
                        on: str | None = None, reason: str = "manual") -> None:
        pos = self.portfolio.positions[symbol]
        share = quantity / pos["quantity"]
        entry_charges = pos.get("entry_charges", 0.0) * share
        pnl = (fill_price - pos["entry_price"]) * quantity - charges - entry_charges
        # rupees put at risk when bought, so a result can be read as a multiple of it (R)
        first_stop = pos.get("initial_stop") or 0
        risk = (pos["entry_price"] - first_stop) * quantity + entry_charges \
            + leg_charges(first_stop, quantity, "SELL")["total"] if 0 < first_stop < pos["entry_price"] else None
        self.portfolio.closed_trades.append({
            "risk_rs": None if risk is None else round(risk, 2),
            "symbol": symbol, "side": "BUY", "quantity": quantity,
            "entry_price": pos["entry_price"], "exit_price": fill_price,
            "pnl": round(pnl, 2), "pnl_pct": round(pnl / (pos["entry_price"] * quantity) * 100, 2),
            "charges": round(charges + entry_charges, 2), "date": on or _today_ist(),
            "opened_at": pos.get("opened_at"), "exit_reason": reason,
        })
        pos["quantity"]     -= quantity
        pos["entry_charges"] = pos.get("entry_charges", 0.0) - entry_charges
        if pos["quantity"] <= 0:
            del self.portfolio.positions[symbol]
        day = on or _today_ist()
        self.portfolio.daily_pnl[day] = self.portfolio.daily_pnl.get(day, 0.0) + pnl
        logger.info(f"Position reduced: {symbol} net PnL=₹{pnl:+.2f}")

    def _load_or_create(self, initial_capital: float) -> PaperPortfolio:
        self._seen = None
        if self.LOG_PATH.exists():
            self._seen = self.LOG_PATH.read_bytes()
            data = json.loads(self._seen)
            p = PaperPortfolio(
                cash=data["cash"],
                initial_capital=data["initial_capital"],
                positions=data.get("positions", {}),
                trade_log=data.get("trade_log", []),
                closed_trades=data.get("closed_trades", []),
                daily_pnl=data.get("daily_pnl") if isinstance(data.get("daily_pnl"), dict) else {},
                total_charges=data.get("total_charges", 0),
                dd_reviewed=data.get("dd_reviewed", 0),
                dd_locked=data.get("dd_locked", False),
                dd_open_seen=data.get("dd_open_seen", 0.0),
                dd_open_ack=data.get("dd_open_ack", 0.0),
            )
            logger.debug(f"Loaded paper portfolio: ₹{p.cash:,.0f} cash, "
                        f"{len(p.positions)} positions")
            return p
        return PaperPortfolio(cash=initial_capital, initial_capital=initial_capital)

    def _save(self) -> None:
        # write beside, then swap: a crash mid-write must not destroy the ledger
        self._backup()
        part = self.LOG_PATH.with_name(self.LOG_PATH.name + ".part")
        with open(part, "w") as f:
            json.dump({
                "cash":            self.portfolio.cash,
                "initial_capital": self.portfolio.initial_capital,
                "positions":       self.portfolio.positions,
                "trade_log":       self.portfolio.trade_log,
                "closed_trades":   self.portfolio.closed_trades,
                "daily_pnl":       self.portfolio.daily_pnl,
                "total_charges":   self.portfolio.total_charges,
                "dd_reviewed":     self.portfolio.dd_reviewed,
                "dd_locked":       self.portfolio.dd_locked,
                "dd_open_seen":    self.portfolio.dd_open_seen,
                "dd_open_ack":     self.portfolio.dd_open_ack,
            }, f, indent=2, default=str)
            f.flush()
            os.fsync(f.fileno())
        os.replace(part, self.LOG_PATH)
        self._seen = self.LOG_PATH.read_bytes()

    def _backup(self) -> None:
        """Keep the ledger as it was before the first change of each day."""
        if not self.LOG_PATH.exists():
            return
        stem = self.LOG_PATH.stem
        copy = self.LOG_PATH.with_name(f"{stem}.backup-{_today_ist()}.json")
        try:
            if not copy.exists():
                copy.write_bytes(self.LOG_PATH.read_bytes())
                for old in sorted(self.LOG_PATH.parent.glob(f"{stem}.backup-*.json"))[:-self.BACKUPS_KEPT]:
                    old.unlink()
        except OSError as e:          # a failed copy must not block the trade
            logger.warning(f"Ledger backup failed: {type(e).__name__}")

    def _record_to_dict(self, r: ExecutionRecord) -> dict:
        return {
            "execution_id": r.execution_id, "order_id": r.order_id,
            "symbol": r.symbol, "side": r.side, "quantity": r.quantity,
            "fill_price": r.fill_price, "slippage": r.slippage,
            "total_charges": r.total_charges, "net_cost": r.net_cost,
            "timestamp": r.timestamp.isoformat(),
        }

    @_writes
    def reset(self, initial_capital: float = None) -> None:
        """Reset paper portfolio to initial state."""
        capital = initial_capital or self.portfolio.initial_capital
        self.portfolio = PaperPortfolio(cash=capital, initial_capital=capital)
        self._save()
        logger.warning(f"Paper portfolio RESET to ₹{capital:,.0f}")