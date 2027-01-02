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

## Second session, 2 Jan 2027 (`chat/audit`)
- High: the drawdown lock now counts open losses and stays until reviewed.
- High: a paper SELL needs a live Angel One price, like a buy.
- Medium: held positions show their reason on the portfolio page. With split data missing or older than
  4 days, a fall of more than 10% below the stop is held (25% when current).
- yfinance 1.2.1 and curl_cffi 0.15.0 clear PYSEC-2026-2431.
- A failed price download and a failed instant price push are now logged.

## Still open
- Medium: a bonus smaller than about 1:9 can still be sold as a stop when split data is old.
- Medium: lightgbm CVE-2026-92786 has no fixed release (checked 2 Jan 2027). Load only model files
  trained on this PC.
- Low: the lock's peak is realised equity; unrealised highs are not tracked. Selling a reviewed losing
  position can set the lock again.
- Low: 246 broad exception handlers remain; only the two above were changed.
- Alerts manager read, no fault found. Angel ticker, news page and holdings news reviewed (below).
  F&O logic, news fetching and the other pages not reviewed.

## Third session, 2 Jan 2027
- High: headlines and links from news feeds could run script in the News and My holdings pages. Escaped.
- Medium: single Yahoo lookups now carry a quote time, so a delayed NSE price is not counted as fresh.
- Medium: the Angel ticker waits before logging in again after a socket closes without an error.
- Lot sizes checked 2 Jan 2027 against secondary sources: NIFTY 65, BANKNIFTY 30, FINNIFTY 60,
  MIDCPNIFTY 120, SENSEX 25, HDFCBANK 750, TCS 250, INFY 500 match. Other shares not rechecked.
- High: a flagged headline was also copied unescaped into the My holdings warning box. Fixed, with sector
  and symbol names. NSP symbols are whitelisted; events and alerts already escape their text.
