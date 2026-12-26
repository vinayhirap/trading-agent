# Session notes: QA

Branch `chat/qa`, from `origin/main` at 7d64e6b. 27 Dec 2026. Linux, Python 3.12, headless Chromium.

## Added
- `win/qa.ps1`: unit tests, then the functional suite in `qa/`. Report in `logs/qa/report.md`.
- Runs on a temporary copy with fake prices and no network. `--live` checks real feeds, `--headed` shows the browser.
- Layers: routes and WebSockets, storage, accuracy against independent formulas, browser, your data files, live feeds.
- No app code changed. `playwright` is listed in `qa/requirements.txt` only.

## Result on this commit
Unit tests 225 passed, 6 skipped. Functional: 236 passed, 18 failed, 22 skipped (live feeds, personal data).

## Open (each has a failing test)
| Severity | Flaw | Where |
|---|---|---|
| High | Add Alert always fails: page sends `price_above`, server accepts `ABOVE` | alerts.html, price_alert_manager.py |
| High | Saved alerts are never listed: page reads `type`, server sends `alert_type` | alerts.html |
| High | Scanner Buy/Sell opens Trade with a script error and nothing filled in (`mode-buy` id does not exist) | trade.html |
| High | Regime page shows the wrong multipliers and no description (different regime names) | regime.html |
| High | Paper account file is written in place; an interrupted save corrupts it | paper_broker.py |
| Medium | Max pain on Options page has call and put payouts swapped (the F&O engine's copy is correct) | options_oi.py |
| Medium | ATR is not Wilder's: differs from charting platforms (4% average, 14% worst on test data) | indicators.py |
| Medium | Notification ON/OFF switch toggles twice, so nothing changes | alerts.html |
| Medium | Page says Telegram is connected when no token is set | alerts.html |
| Medium | AI quick question with an apostrophe throws a script error | ai.html |
| Low | NSP add ignores the confidence typed for a listed symbol | nsp_manager.py |
| Low | `data/price_alerts.json` is not in `.gitignore` | .gitignore |
| Low | Headline scoring matches parts of words ("up" in "supplier") | nerve_center.html |
| Low | Open mobile menu covers its own close button | base.html |

Not a failing test, noted: an order that adds to a winning position may offset profit on the old shares against
risk on the new ones (limit is measured against cost).

## Not tested
Windows and Python 3.13, `win/qa.ps1` itself, real Angel One, Yahoo, NSE, Telegram and Groww, the TradingView
extension, the command-line scripts other than the four Research jobs, model prediction accuracy.
The offline prices are synthetic, so no result here says anything about trading performance.
