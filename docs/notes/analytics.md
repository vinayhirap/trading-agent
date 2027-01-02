# Session notes: analytics

Branch `chat/analytics`. 2 Jan 2027. Linux. New files only; no existing file changed.

## Added
| Command (`.\win\analytics.ps1 ...`) | What it answers |
|---|---|
| `score` | Do the closed paper trades meet the CLAUDE.md success rules? |
| `risk` | 1-day value at risk and expected shortfall of open paper positions |
| `vol SYMBOL` | Volatility now against the share's own history (Yang-Zhang cones) |
| `rotation` | Leading / weakening / lagging / improving against NIFTYBEES |
| `rotation --test` | Did each quadrant beat NIFTY afterwards? Universe chosen date by date |

`src/analytics/stats.py` also has alpha/beta, correct Sortino, Omega, probabilistic and deflated Sharpe
(for counting every setting tried). These two are library functions, not yet wired into Research.

## Rotation result on real history
NSEDATA4ME snapshot (third party, to 30 Dec 2026), top 200 by turnover on each date, excess over the
NIFTY 50 **price** index (flatters by the dividend yield), before charges, % per holding period.

| Holding | Years | leading | all (control) | leading t |
|---|---|---|---|---|
| 21 sessions | 2012-2019 | 0.34 | -0.11 | 0.99 |
| 21 sessions | 2020-2026 | 0.60 | 0.53 | 1.75 |
| 63 sessions | 2012-2019 | 0.57 | -0.68 | 0.65 |
| 63 sessions | 2020-2026 | 3.33 | 2.25 | 2.89 |

12 sector indices, 21 sessions: nothing (leading -0.27 in 2012-2019, 0.78 in 2020-2026, t below 2).

Verdict: **not a buy signal**. `leading` at 63 sessions is about 1.1-1.25% a quarter above the control in
both periods; the difference was not tested for significance and a round trip costs 0.7-1%. It is momentum
under another name. Four rows x two holdings x two universes were looked at, so treat one good cell as luck.

## Port map
OpenBB (`openbq-org/OpenBB`, 97d575e, Apache-2.0). No OpenBB code is copied or imported.

| OpenBB part | Decision |
|---|---|
| quantitative (performance, risk) | Standard measures rewritten in `stats.py` |
| technical: volatility estimators, cones | Rewritten in `volatility.py` |
| technical: relative rotation | Own simpler version in `rotation.py` |
| econometrics | Skipped: no tested use for it here yet |
| providers (FRED, SEC, CBOE, Nasdaq, TMX and others) | Skipped: no NSE, BSE or MCX provider in the list |
| derivatives, fixedincome, crypto, currency, commodity, economy, equity, etf, index, news | Skipped: data routes that need those providers |
| platform_api, mcp_server, charting, devtools | Skipped: the app already has its own server and charts |

The indicator list in `technical` was not compared one by one with `src/features/indicators.py`.

MarketLens (`monitoring_old`, b8c1ce0)

| Part | Decision |
|---|---|
| risk_analytics (VaR) | Idea rewritten as `portfolio_risk` |
| astrology, gann, numerology, hora, nakshatra | Skipped: no tested evidence |
| calibration, weight refit, online learner, outcome tracker | Not ported: needs a long log of real outcomes |
| price_sanity, tape_consistency, brokerage_estimator, risk_guard, broker session | Not compared line by line |
| auth, razorpay, twitter, local LLM | Skipped: product features, not trading |

Only a few MarketLens modules were opened; the rest were judged by name. That is not an audit of it.

## Found outside this area (not changed)
| Severity | Flaw | Where |
|---|---|---|
| Medium | ATR is not Wilder's: 13.6% worst gap on test data, so stops differ from the chart. Still failing `qa/test_3_accuracy.py`. Fixing it changes ML features, so rerun the backtests and retrain | src/features/indicators.py:259 |
| Medium | Sortino uses the spread of losing days only, not downside deviation (from reading the code) | src/backtesting/backtest_report.py |
| Low | `test_records_survive_a_restart` fails because its FII/DII date (2026-12-01) is now older than the history window (cause read from code) | qa/test_2_storage.py |
| Low | Four new routes have no functional test: alert/update, fii-dii/delete, today/context, today/journal | qa/test_1_backend.py |

## Not tested
Windows, Python 3.13, `win/analytics.ps1`, the owner's NSE store and paper ledger (CLI run on made-up data
only), browser tests, live feeds. There is no web page for these reports (`web/main.py` is shared).

## Analytics page (2 Jan 2027, second session)
`/analytics`: share against NIFTY, volatility cones, correlation, rotation, paper scorecard and open risk.
Read-only. Code: `src/analytics/report.py`, `src/analytics/web.py`, `web/templates/analytics.html`.
Shared file touched: `web/main.py` (router, page route, page list). Also a menu link in `base.html`.

Fixed: rotation listed cash ETFs such as LIQUIDCASE; funds are now left out by ISIN.

Tests: 907 passed, 28 skipped (tests and qa). Browser tests: 94 passed, 4 failed (backtest button, research
page, options tabs, status feed); the same four fail on unchanged main in the offline test machine.
Page checked with made-up prices only.

## Charts (2 Jan 2027)
Analytics page now draws growth against NIFTY, falls from peak, a volatility cone, a correlation heatmap and a
rotation graph with eight weekly points. Uses the vendored lightweight-charts and inline SVG; no new package.
Checked in headless Chromium at 1400 and 390 px with made-up prices.

## Heatmap and theme (2 Jan 2027)
Heatmap on /analytics (`/api/analytics/heatmap`) and darker panel theme in `web/static/css/app.css` (all pages).
OpenBB Workspace (Apache-2.0, React) was looked at; no code copied. Not viewed in a browser. qa tests not run.
