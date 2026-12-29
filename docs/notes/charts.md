# Charts page notes

## 2026-12-29 (branch chat/charts)

Fixed (High): unlisted symbols showed NIFTY50; BTC/ETH signal lines were scaled by USDINR; one failed refresh blanked the chart for good.
Fixed (Medium): Yahoo stand-in kept too long; closed paper positions stayed drawn; live price moved candles with the market shut; chart cut off at laptop height; impossible bars accepted; unspaced broker requests; one global fetch lock.
Added: interval buttons, OHLC readout, VWAP, RSI, indicator toggles, paper fill markers, level distances, full screen, saved choices.

Fixed (Medium): the chart library rewrites "YYYY-MM-DD" on the objects it is given, so daily and weekly candles never updated live and their readout said "Invalid Date". Pass it copies only.
Merged with the parallel live-candle work (ba63178): countdown, live candle kept when history lags.
Changed outside the page: one selector in qa/test_4_frontend.py (`#tf-sel` became `#tf-seg` buttons).

Rules to keep:
- Signal and position levels are drawn in the candles' own unit. Never apply `levels()` from app.js here (it converts to rupees).
- `GROUPS` in charts.html must equal `candles.symbols()` (tested).

Not verified: live Angel One feed, Windows, real market hours. Browser checks used synthetic data.

Open, outside this area:
- Low: `verdict()` in app.js matches BUY before PUT, so "BUY PUT" shows as a buy (option suggestions off by default).
- Medium, unconfirmed: the Angel One session may not renew after expiry; charts would then use Yahoo.
- Low: trade markers come from `recent_trades` (last 20 fills across all symbols).

Next: check against the live feed in market hours; consider caching candles to disk.
