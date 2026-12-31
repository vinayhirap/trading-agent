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

## 2026-12-29, open items
- Medium, fixed: candle requests did not log in again after Angel One rejected the token (AG8001/AB1010). One re-login per 10 minutes at most. Not tried against the real service.
- Low, fixed (`web/static/js/app.js`, shared by all pages): "BUY PUT" showed as a buy.
- Low, fixed: trade markers now use `/api/paper` (last 100 orders, not 20).

Still open: the other candle callers (`src/data/angel_history.py`, `src/integrations/intraday.py`) do not log in again.
Next: check against the live feed in market hours.

## 2026-12-30
- Added 1 min candles (5 days of history).
- Intraday NSE/BSE candles from 15:30 are labelled as the closing auction. Trading hours checked 30 Dec 2026 (secondary sources, not the NSE circular): continuous to 15:30, auction 15:30-15:40, derivatives to 15:45.
- Open: a 15:30 NIFTY50 5 min candle with a 25,623 high on 29 Dec is unexplained; compare with TradingView.
- Pine "Confluence Pro v4.5": not ported. Proposal: keep Pine as the signal source and receive its alerts by webhook (integrations area, needs owner approval).

## 2026-12-31
- "Load .pine file" on the Charts page runs the person's script in a Web Worker with PineTS 0.13.1 (AGPL-3.0, fetched from jsDelivr with an integrity hash, not vendored). The script is kept in the browser only; never commit it (public repo, third-party code inside).
- Higher timeframes are built in `pine-run.js`. Without them PineTS returned wrong `request.security` values with no error. 15m, D, lower-tf volume, EMA and crossover matched independent references on synthetic data.
- History raised: 1m 6 days, 5m 30, 15m 55.
- Not verified: the owner's actual script, parity with TradingView, the live jsDelivr download. Boxes and structure labels are not drawn.
