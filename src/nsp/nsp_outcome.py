"""How a recorded signal turned out, by the backtest's exit rules. Before charges and slippage.

Entry at the next candle's open, stop or T1 (stop first if one candle touches both),
otherwise square-off at 15:15. Each signal is judged alone.
"""
import pandas as pd

SQUARE_OFF = (15, 15)


def outcome(signal: dict, df: pd.DataFrame) -> dict | None:
    """{"result", "r"} once decided; None while still open or if the candles do not cover it."""
    bar = signal.get("bar")
    side = "b" if signal.get("kind") == "BUY" else "s"
    stop, target = signal.get(f"{side}_sl"), signal.get(f"{side}_t1")
    if not bar or stop is None or target is None or df.empty:
        return None
    start = pd.Timestamp(bar)
    if df.index[0] > start:
        return None
    later = df[df.index > start]
    day = later[[t.date() == start.date() for t in later.index]]
    if day.empty:
        return None
    d = 1 if side == "b" else -1
    entry = float(day["open"].iloc[0])
    if (day.index[0].hour, day.index[0].minute) >= SQUARE_OFF or d * (entry - stop) <= 0 or d * (target - entry) <= 0:
        return {"result": "No entry", "r": 0.0}

    def done(result, price):
        return {"result": result, "r": round(d * (price - entry) / abs(entry - stop), 2)}

    for ts, row in day.iterrows():
        if (ts.hour, ts.minute) >= SQUARE_OFF:
            return done("Square-off", float(row["open"]))
        if d * ((row["low"] if d == 1 else row["high"]) - stop) <= 0:
            return done("Stop", min(row["open"], stop) if d == 1 else max(row["open"], stop))
        if d * ((row["high"] if d == 1 else row["low"]) - target) >= 0:
            return done("T1", target)
    if later.index[-1].date() > start.date():          # that day is over
        return done("Square-off", float(day["close"].iloc[-1]))
    return None
