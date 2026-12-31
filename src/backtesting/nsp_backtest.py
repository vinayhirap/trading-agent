"""
NSP backtest on 5-minute candles, using the live engine's own signal code.

Rules: signal on a closed bar, entry at the next bar's open, stop or T1 exit (stop first
if one bar touches both), square-off from 15:15, one position, intraday charges, slippage.
NSP has no fitted parameters here, so monthly results are the stability check.
Changing its settings after seeing this report makes the report meaningless.
"""
import pandas as pd

from src.nsp.nsp_signal_engine import IST, NSPSignalEngine, _SymbolState, _ema, _rsi
from src.risk.costs import leg_charges
from src.risk.guard import max_quantity

SLIPPAGE   = 0.0005
RISK_PCT   = 0.01
DAILY_LOSS = 0.02
SQUARE_OFF = (15, 15)


def htf_bias(df: pd.DataFrame):
    """Per 5m bar: (bull, bear, rsi) from 15m candles already finished at that bar's close."""
    c = df["close"].resample("15min").last().dropna()
    e9, e21, rsi = _ema(c, 9), _ema(c, 21), _rsi(c, 14)
    ready = pd.Series(range(1, len(c) + 1), index=c.index) >= 25
    htf = pd.DataFrame({"bull": (c > e21) & (e9 > e21) & (rsi > 50) & ready,
                        "bear": (c < e21) & (e9 < e21) & (rsi < 50) & ready,
                        "rsi": rsi.where(ready, 50.0)})
    htf.index = htf.index + pd.Timedelta(minutes=15)              # when it becomes known
    out = htf.reindex(df.index + pd.Timedelta(minutes=5), method="ffill")
    out.index = df.index
    return (out["bull"].eq(True), out["bear"].eq(True), out["rsi"].fillna(50.0).astype(float))


def signals(df: pd.DataFrame, min_conf: int | None = None) -> list:
    """(bar_position, 'BUY'|'SELL', stop, target1) for every signal."""
    engine = NSPSignalEngine.__new__(NSPSignalEngine)             # no broker or Telegram
    ind = engine._compute_indicators(df, *htf_bias(df))
    if not ind:
        return []
    state, out = _SymbolState(), []
    for i in range(54, len(df)):
        window = {k: v.iloc[max(0, i - 3): i + 1] for k, v in ind.items()}
        buy, sell, ctx = engine._eval_last_bar(window, state, min_conf)
        if buy:
            out.append((i, "BUY", ctx["b_sl"], ctx["b_t1"]))
        elif sell:
            out.append((i, "SELL", ctx["s_sl"], ctx["s_t1"]))
    return out


def simulate(df: pd.DataFrame, sigs: list, capital: float, scale: float = 1.0,
             exits: dict | None = None) -> dict:
    """scale converts signal prices to the traded instrument (about 0.01 for a Nifty ETF)."""
    by_bar = {s[0]: s for s in sigs}
    exits = exits or {}                 # {bar: side}: close that side at the next open
    o, h, low, c = (df[k].to_numpy(float) * scale for k in ("open", "high", "low", "close"))
    times = df.index
    equity, pos, pending, trades, skipped = float(capital), None, None, [], 0
    day, day_start, peak, max_dd = None, equity, equity, 0.0

    for i, ts in enumerate(times):
        if ts.date() != day:
            day, day_start, pending = ts.date(), equity, None
        late = (ts.hour, ts.minute) >= SQUARE_OFF
        last_of_day = i + 1 == len(times) or times[i + 1].date() != day

        if pending and not pos and not late:
            _, side, stop, target = pending
            d = 1 if side == "BUY" else -1
            stop, target = stop * scale, target * scale
            fill = o[i] * (1 + d * SLIPPAGE)
            if d * (fill - stop) > 0 and d * (target - fill) > 0:
                mirrored = fill - abs(fill - stop)
                qty = max_quantity(fill, mirrored, equity, equity, RISK_PCT, product="intraday")
                if qty:
                    pos = dict(d=d, side=side, qty=qty, entry=fill, stop=stop, target=target, time=ts)
                else:
                    skipped += 1
        pending = None

        if pos:
            d, price, reason = pos["d"], None, None
            worst, best = (low[i], h[i]) if d == 1 else (h[i], low[i])
            if late:
                price, reason = o[i], "SQUARE_OFF"
            elif i and exits.get(i - 1) == pos["side"] and pos["time"] < ts:
                price, reason = o[i], "RULE_EXIT"
            elif d * (worst - pos["stop"]) <= 0:
                price = min(o[i], pos["stop"]) if d == 1 else max(o[i], pos["stop"])
                reason = "STOP"
            elif d * (best - pos["target"]) >= 0:
                price, reason = pos["target"], "TARGET"
            elif last_of_day:
                price, reason = c[i], "SQUARE_OFF"
            if reason:
                if reason != "TARGET":
                    price *= 1 - d * SLIPPAGE
                buy, sell = (pos["entry"], price) if d == 1 else (price, pos["entry"])
                charges = (leg_charges(buy, pos["qty"], "BUY", "intraday")["total"]
                           + leg_charges(sell, pos["qty"], "SELL", "intraday")["total"])
                net = d * (price - pos["entry"]) * pos["qty"] - charges
                equity += net
                trades.append(dict(side=pos["side"], entry_time=pos["time"], exit_time=ts,
                                   qty=pos["qty"], entry=pos["entry"], exit=price,
                                   reason=reason, charges=charges, net=net))
                pos = None
                peak = max(peak, equity)
                max_dd = max(max_dd, (peak - equity) / peak)

        halted = day_start - equity >= day_start * DAILY_LOSS
        if i in by_bar and not pos and not halted and not last_of_day:
            pending = by_bar[i]

    nets = [t["net"] for t in trades]
    monthly = {}
    for t in trades:
        key = t["exit_time"].strftime("%Y-%m")
        monthly[key] = round(monthly.get(key, 0) + float(t["net"]), 2)
    # Benchmark: buy at the first open, sell at the last close, delivery costs
    units = int(capital // o[0])
    hold = 0.0
    if units:
        hold = ((c[-1] - o[0]) * units - leg_charges(o[0], units, "BUY")["total"]
                - leg_charges(c[-1], units, "SELL")["total"]) / capital * 100
    wins = [n for n in nets if n > 0]
    return {"from": str(times[0].date()), "to": str(times[-1].date()), "trades": len(trades),
            "signals": len(sigs), "skipped_too_expensive": skipped,
            "win_rate_pct": round(100 * len(wins) / len(nets), 1) if nets else 0.0,
            "expectancy_rs": round(sum(nets) / len(nets), 2) if nets else 0.0,
            "net_pnl_rs": round(sum(nets), 2), "charges_rs": round(sum(t["charges"] for t in trades), 2),
            "return_pct": round((equity / capital - 1) * 100, 2), "max_drawdown_pct": round(max_dd * 100, 2),
            "buy_and_hold_pct": round(hold, 2), "monthly_net_rs": monthly, "trade_list": trades}


def prepare(raw: pd.DataFrame) -> pd.DataFrame:
    """IST, regular session only, sorted, unique."""
    df = raw.copy()
    df.columns = [str(col).lower() for col in df.columns]
    df.index = pd.DatetimeIndex(df.index)
    if df.index.tz is None:
        df.index = df.index.tz_localize(IST)
    df.index = df.index.tz_convert(IST)
    df = df[~df.index.duplicated()].sort_index()
    return df.between_time("09:15", "15:25").dropna(subset=["open", "high", "low", "close"])
