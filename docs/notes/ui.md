# UI session notes

## 26 Dec 2026
Base: `origin/main` at be849dc. Checked on Linux, Python 3.12, Chromium with synthetic data, no live feed.

Fixed: stale prices shown as live; open paper positions not marked to market; Portfolio page
(undefined entry, NaN P&L, no closed trades, losses without minus sign); Backtest results never
rendering and describing a method the engine does not use; NSE expiry shown as last Thursday;
FII/DII wrong key; unsupported accuracy claims; no data shown as HOLD 50%; NSP page had no
warning about its failed backtest. Added a header risk strip and `/api/risk`.
Closed paper trades are journalled from this change onwards.

Touches outside `web/templates/`: `web/main.py` (shared), `src/execution/paper_broker.py`,
`src/utils/market_hours.py`, `tests/test_ui.py`.

Open (Medium): System Health and Status report hard-coded results; Crude contract details and
Events RBI dates are unverified; 3 positions at 2% is 6% open risk and `MAX_PORTFOLIO_RISK` is not
enforced; daily loss limit counts realised losses only.

Not tested: Windows, live feeds, `.ps1` scripts, network tests. Charts, Options OI, Regime and NSP
need a review with live data.

## 26 Dec 2026, second pass: front-end rebuild (branch `chat/ui`, base 7d64e6b)
Checked in Chromium with synthetic prices and signals, no live feed.

Fixed (each of the first five reproduced in the browser first):
| Severity | Flaw |
|---|---|
| Critical | Scanner SELL link crashed the ticket: side stayed BUY and another share's stop was filled in |
| Critical | Charts showed "HOLD 50%" for every signal (read the wrong field) |
| High | One-symbol ticks replaced the price map, so prices blanked to "Loading" |
| High | Scanner sorted lowest score first |
| High | Order ticket asked for charges 61 times in 3 s (now about 1 a second) |
| High | Scanner printed US dollar prices with a rupee sign |
| High | Invented content: Brent = WTI x 1.03, "Powered by Claude" chat, event dampening, Bank Nifty weekly statistic |
| High | Regime page and dashboard expected different regime names and fields than the server sends |

New: `web/static/js/app.js` (merged price snapshot, pushed signals, redraw at most 5 times a second),
`web/static/css/app.css`. Removed pages (they redirect): AI chat, News heatmap, System health, Crude oil,
Market timing. Routes and APIs in `web/main.py` are untouched.

Open, needs `web/main.py` (shared, not edited):
- High: `/api/fii-dii`, `/api/news`, `/api/events` do network calls inside async routes, which can stall
  the price stream (from code reading, not measured).
- Medium: no candle endpoint, so charts depend on TradingView's embed.
Open elsewhere: signals for gold, silver and crude are computed on US dollar candles (signal engine).

Not tested: Windows, live Angel One feed, TradingView widget loading, news with real articles, `.ps1` scripts.

## 27 Dec 2026: layout pass (branch `chat/ui`, base aab5d34)
The owner's screen showed `<<<<<<< HEAD` markers and both old and new layouts. They are not on GitHub, so
they are in the local copy. `tests/test_ui_front.py` now fails on unresolved markers.
Fixed: header price cut in half, holes in wrapped number rows, heading spacing, split "Signal for" title,
ticket showing hard-coded limits, old FII/DII figures shown without a warning, unsupported FII/DII advice,
UTC dates before 05:30, "live" and "No data" wording. Checked at 1280x660 with synthetic data.
Not tested: the TradingView chart, real news, options chain, astrology data.

## 27 Dec 2026: web/main.py (approved by the owner)
- High, fixed: news, FII/DII, events and regime ran network calls on the event loop. With each call slowed
  to 3 s, `/api/prices` waited 2.7 to 5.7 s before and 0.00 s after. Groww and the Telegram test now run
  in a thread too.
- Added `/api/candles` (`web/candles.py`): Angel One through the live feed's session, Yahoo as a labelled
  fallback, never Yahoo for MCX. Charts page draws these with lightweight-charts 4.2.3 (vendored,
  Apache-2.0, `web/static/vendor/`). The TradingView embed is now a link.
- Tested with a stand-in for the Angel session only. Real candle requests are not tested.
Left for other areas: MCX signals use US dollar candles; the Today page has no side menu.

## 27 Dec 2026: MCX signals and Today page (owner asked)
- Critical, fixed (`src/analysis/realtime_advisor.py`, signals area): the live rupee MCX price was pasted
  onto Yahoo's US dollar candles. Reproduced: the rule said SELL (RSI 28) on the dollar candles and BUY
  (RSI 100) with the rupee price added. MCX now uses Angel One candles (`src/data/angel_candles.py`) or
  gives no signal. No ML model is applied to MCX. A live price more than 25% from the last close is not
  added to any symbol's candles. Old MCX entries in the signal record were made from the mixed data.
- Today is now a normal page at `/today`; the old static address forwards to it.
- Not tested: real Angel MCX candles. The near-month contract may have fewer than 60 days, in which case
  there is no signal.

## 27 Dec 2026: Dashboard audit (branch `chat/ui`)
| Severity | Flaw, now fixed |
|---|---|
| High | "Daily loss room" ignored open losses, so it showed more room than the order check allows |
| High | A stale price showed as "used up, no new entries" |
| High | Drawdown lock, loss streak and position limit were not shown until an order was refused |
| Medium | Rows outside the signal engine's 8 symbols showed "No signal", as if analysed |
| Medium | "Signals received" showed when the page got them, not when they were worked out |
| Medium | No day change, stop distance or paper-record progress |

New: `web/dashboard.py`, `/api/dashboard`, `/api/quotes` (Angel `getMarketData` OHLC, 60 s cache), editable
watchlist (browser storage). Ideas taken from FreqUI (open trades, profit, drawdown, win rate, profit
curve, entry locks); no code copied. Readiness uses `src/research/today.journal`.
Not tested: real Angel quote reply, Windows. Seen, not changed: `/api/trade/execute` sends Telegram on the
event loop.

## 27 Dec 2026: closed market and regime text
Prices from a shut exchange read "last close" and are not marked stale (crypto and forex keep their age).
The regime description ("Buy dips", "Trade RSI extremes") is no longer shown: no test supports it. It is
still in `src/analysis/regime_detector.py`. Checked with synthetic data only.

## 28 Dec 2026: Paper portfolio audit (branch `chat/ui`)
| Severity | Flaw, now fixed |
|---|---|
| High | Each part sale counted as a trade: it inflated the 50-trade test and could fire "3 losses in a row" (reproduced) |
| High | After a failed read, the next price tick repainted old figures |
| Medium | Open profit left out every charge |
| Medium | Ledger path depended on the start folder; no backup of the ledger |
| Low | Paper days counted on UTC dates |

Changed outside the UI: `paper_broker.py` (absolute path, daily backup, keeps 14; `opened_at` and
`exit_reason` on sales; `raise_stop`), `protections.whole_trades`, `research/today.journal`.
New: `/api/paper`, `/api/paper/stop` (up only), `/api/paper/trades.csv`, NIFTY 50 comparison.
Sales recorded before this change have no `opened_at`, so each still counts as one trade.
Not tested: Windows, real NIFTY candles, your existing ledger.

## 29 Dec 2026: live chart
The chart now starts a new candle from the live price (it only stretched the last one, so new candles waited
for the 30 s history reload), keeps it when history lags, updates the averages, and shows a countdown.
Candle high and low come from prices sampled about once a second; the reload corrects them from Angel One.
Fixed: an exact `raw === display` test stopped live updates when a price had more than 2 decimals.
