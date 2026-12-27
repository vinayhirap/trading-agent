# Session notes: QA

Branch `chat/qa`, from `origin/main` at 757295f. 27 Dec 2026. Linux, Python 3.12, headless Chromium.

## Added
- `win/qa.ps1`: unit tests, then the functional suite in `qa/`. Report in `logs/qa/report.md`.
- Runs on a temporary copy with fake prices and no network. `--live` checks real feeds, `--headed` shows the browser.
- Layers: routes and WebSockets, storage, accuracy against independent formulas, browser, your data files, live feeds.
- No app code changed. `playwright` is listed in `qa/requirements.txt` only.
- A new page or API route needs an entry in `qa/test_1_backend.py` (the route check fails without one).

## Result
Unit tests: 320 passed, 6 skipped, 7 warnings in 22.76s
Functional: 242 passed, 10 failed, 21 skipped (live feeds, personal data files).

## Open (each has a failing test)
| Severity | Flaw | Where |
|---|---|---|
| High | Add Alert always fails: page sends `price_above`, server accepts `ABOVE` | alerts.html, price_alert_manager.py |
| High | Saved alerts are not listed: page reads `type`, server sends `alert_type` | alerts.html |
| Medium | Signals cover 8 indices, commodities and coins, no shares: Dashboard says "No data", Scanner offers no ticket | realtime_advisor.py |
| Medium | Max pain on Options page has call and put payouts swapped (the F&O engine's copy is correct) | options_oi.py |
| Medium | ATR is not Wilder's: differs from charting platforms (4% average, 14% worst on test data) | indicators.py |
| Medium | Notification ON/OFF switch toggles twice, so nothing changes | alerts.html |
| Medium | Page says Telegram is connected when no token is set | alerts.html |
| Low | NSP add ignores the confidence typed for a listed symbol | nsp_manager.py |
| Low | Open mobile menu covers its own close button (tapping outside closes it) | app.css |

Noted, no failing test: adding to a winning position offsets profit on the old shares against risk on the new
ones, because the limit is measured against cost.

## Not tested
Windows and Python 3.13, `win/qa.ps1` itself, real Angel One, Yahoo, NSE, Telegram and Groww, a real TradingView
alert, the TradingView extension, full runs of command-line scripts other than the Research jobs (they are only
imported), model prediction accuracy. Today and ML pages only in their "not run yet" state.
The offline prices are synthetic, so no result here says anything about trading performance.
