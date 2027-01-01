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

## 2026-12-31, the owner's script running
- Owner screenshots: SELL, TP, TSL, BE, SL on 29-30 Dec look aligned with TradingView (by eye, not exported data).
- PineTS 0.13.1 differences corrected in `pine-run.js` `prepare()`: conditional `table.new` lost its cells; `session.islastbar_regular` was true on the newest candle (forced EOD exit, blocked new signals).
- Script now sees 09:15-15:30 candles only. Boxes, lines, labels and level paths are drawn by `pine-draw.js`. Daily signal lines only on 1d/1wk.

## 2026-12-31, evening
- Fixed: the script's `na` placeholder drawings crashed the run ("reading 'time'").
- Intraday NSE/BSE charts no longer show 15:30-15:45 candles (the owner's chart had a 400 point auction spike).
- A candle request that gets no data back is repeated once after 1.5 s. The cause on the owner's PC is assumed to be the rate limit, not confirmed.

## 2026-12-31, alerts
- Fixed: PineTS lost a `box` passed by position into a user type, so deleted zones stayed. `prepare()` now names the arguments of `Type.new()`.
- `web/pine_watch.py`: Telegram alerts from `data/pine/*.pine` (ignored by git). Entries, exits and labels at candle close; live price against SL/TP in between. Obeys the "Signal Alerts" switch. Starts on the first chart request, so no change to main.py.
- Not verified: real Telegram delivery, live Angel One timing, run time of the owner's script.
- Strategy not tuned. Owner's stats at 15 points cost were negative on 1m and 5m.

## 2026-12-31, long-history test
- `python -m web.pine_test`: months of Angel One candles through the owner's script, saved in data/cache for repeatable comparisons; `--until/--since` keep months unseen; `--set` changes inputs.
- Request-limit failures are named and retried twice. Pine panel warns when the candles are Yahoo's or old. Labels and mark text are hidden when zoomed far out.
- Not verified: the download against the real service, run time of the owner's script on months of candles.

## 2027-01-01
- Fixed (High): intraday "on previous close" used the previous day's last candle, so it differed by timeframe. It now uses the daily candle close (`prev_close`).
- Missing candles inside a day are counted and said. `python -m web.chart_check` measures how far 5m and 15m agree with 1m on the live feed (not run on it yet).
- Decided against caching candles to disk: the Yahoo fallback is now warned in red and the request limit is retried.
- The owner's script failed its long-history test: not for real money.
- Owner's first `chart_check` run got only refusals (AB1021 style "Too many requests"), although the app was stopped. Others report the same on the SmartAPI forum. The check now waits and never uses Yahoo; the app pauses 60 s after a refusal.

## 2027-01-01, alerts and drawings
- Fixed (High): a candle was marked checked before its data arrived, so a refused request lost its signal. Now retried; up to 3 missed candles are reported late.
- Fixed (Low): script zones and lines drew over the RSI panel.
- Open (Medium): alerts start only on the first chart request (needs main.py); one timeframe per watcher; no holiday check.
- Not verified: real Telegram, live Angel One, browser rendering of the clip. Full Charts page audit and comparison with other tools not done.
- `python -m web.pine_tune`: fixed list of 13 variants, picked on the older half, checked on the newer half. Passing needs points after cost in both and 30 trades each.

## 2027-01-01, verdict on "Confluence Pro v4.5" (owner's runs, NIFTY50, 15 points cost)
Do not trade it and do not tune it further. Alerts are a study aid only.
- `pine_tune` 15m (older half of 12 months): all 13 variants negative; as it is -606 points, 37 trades.
- `pine_tune` 5m (older half of 12 months): all 13 variants negative; as it is -1638 points, 122 trades. Best gross about 3 points a trade.
- `pine_test` 1m (2 months): -4867 points, 354 trades, 15.3% wins, no green day.
