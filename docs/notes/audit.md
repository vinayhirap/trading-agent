# Session notes: audit fixes

2 Jan 2027, branch `chat/audit`.

## Fixed
- Paper exits apply splits and bonuses from `data/nse/actions.csv` first. An unclear action, or a price
  more than 25% under the stop, is held with a note instead of sold.
- Risk limits use min(starting capital, current account value).
- ATR and ADX use Wilder smoothing. `FEATURE_SCHEMA` is 3, so old models are ignored: retrain.
- Sortino uses downside deviation. The old backtester applies cooldown and loss-streak blocks.
- Removed unused live-order method, unused `risk_manager.py`, and the future-reading `chikou` column.
- pydantic-settings 2.14.2, pytest 9.0.3. Three failing tests fixed.

## Still open
- Split protection needs an up-to-date `win\nse_sync.ps1`. Without it, a fall under 25% below the stop
  (a small bonus, say 1:4) is still sold as a stop. The held note is in the portfolio data and log, not
  shown on a page.
- curl-cffi 0.13.0 (comes with yfinance) and lightgbm are still flagged by pip-audit.
- A paper SELL can fill at an old last price. The drawdown lock counts closed trades only.
- Broad exception handlers not cleaned up. Page code, alerts, news, F&O and streaming not reviewed.
