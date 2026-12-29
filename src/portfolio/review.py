"""
Long-term review of shares already held. Fixed, readable rules that say what needs
your attention. They are NOT backtested and are not a forecast.
"""
import pandas as pd

MAX_WEIGHT = 0.25      # one share above this share of the portfolio is concentration risk
ADD_WEIGHT = 0.15
LAG = -0.10            # 12-month return this far behind NIFTY counts as lagging
GOOD_SCORE, WEAK_SCORE = 7, 4   # out of 11, from scripts/screener.py


def review(symbol: str, close: pd.Series, index_close: pd.Series, avg_price: float | None,
           weight: float, score: int | None = None) -> dict:
    """score: fundamentals score, or None when there is too little data to judge."""
    out = {"symbol": symbol, "weight_pct": round(weight * 100, 1), "score": score}
    close = close.dropna()
    if len(close) < 253:        # trend rules cannot run, but concentration still counts
        why = f"only {len(close)} days of price history, so the 12-month comparison is not possible"
        if len(close) >= 200:
            side = "above" if close.iloc[-1] > close.tail(200).mean() else "below"
            why = f"{side} 200-day average; {why}"
        if len(close):
            out.update(price=round(float(close.iloc[-1]), 2),
                       pnl_pct=round(float(close.iloc[-1] / avg_price - 1) * 100, 1) if avg_price else None)
        if weight > MAX_WEIGHT:
            return {**out, "action": "TRIM REVIEW", "why": f"over {MAX_WEIGHT:.0%} of the portfolio; {why}"}
        return {**out, "action": "NO DATA", "why": why}
    market = index_close.reindex(close.index).ffill()
    price = close.iloc[-1]
    uptrend = price > close.tail(200).mean()
    relative = (price / close.iloc[-253]) - (market.iloc[-1] / market.iloc[-253])
    lagging = relative < LAG
    off_high = price / close.tail(252).max() - 1

    why = [f"{'above' if uptrend else 'below'} 200-day average",
           f"{round(relative * 100):+d} points vs NIFTY over 12 months",
           f"{round(off_high * 100)}% from 1-year high"]
    if score is None:
        why.append("fundamentals not available")
    else:
        why.append(f"fundamentals {score}/11")

    if not uptrend and lagging and score is not None and score <= WEAK_SCORE:
        action = "EXIT REVIEW"
    elif weight > MAX_WEIGHT:
        action = "TRIM REVIEW"
        why.append(f"over {MAX_WEIGHT:.0%} of the portfolio")
    elif not uptrend or lagging:
        action = "HOLD, DO NOT ADD"
    elif score is not None and score >= GOOD_SCORE and weight < ADD_WEIGHT and avg_price and price >= avg_price:
        action = "ADD CANDIDATE"
    else:
        action = "HOLD"
    return {**out, "action": action, "price": round(float(price), 2),
            "pnl_pct": round(float(price / avg_price - 1) * 100, 1) if avg_price else None, "why": "; ".join(why)}
