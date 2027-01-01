# Research page notes

## 26 Dec 2026 (base origin/main 8685be1)
- `/research` runs the screen, swing test, NSP test and price check with buttons, and shows saved reports.
- Lenders are not scored on debt/equity or margin here. The holdings review still uses the old 11-point score.
- Shared files touched with the owner's request: `web/main.py`, `web/templates/base.html`, `.gitignore`.

## 28 Dec 2026 (branch chat/research-ui, base origin/main 7fb39b5)
Fixed, each reproduced first:
- High: the page showed only the survivor-list swing test; the point-in-time swing, momentum and factor reports were not shown.
- High: an offline or empty screen run overwrote the last good report.
- High: NSP on about 55 days of fallback data could show PASSED under a one-year heading.
- High: the swing test gave a verdict with 1 of 25 shares loaded.
- Medium: a text P/E dropped the share; failed shares were not listed; a failed run left old results unmarked;
  polling stopped for good after one failed request; a half-written report read as "Not run yet".
- Low: the screen used today's forming candle.

Added: verdict table, three test cards, swing profit factor, exit reasons and curve, screen search and sort, report age.

Edited outside this area (signals, nsp, data): `scripts/screener.py`, `swing.py`, `nsp_backtest.py`,
`swing_nse.py`, `momentum_nse.py`. No rule or pass condition was loosened. Shared files: none.

Not tested: real Yahoo, Angel One or NSE data, the factor download, Windows.

Open:
- Medium: the price check opens its own Angel One session; effect on the live price stream not checked.
- Medium: NSP does not report holes inside the year if one download chunk fails.
- Medium: screen rules are not backtested and there is no record of past shortlists to judge them by.
- Low: the job status is lost when the server restarts.

Follow-up, 28 Dec 2026, from the owner's real reports:
- High (mine): `full10` rows were labelled "2% risk", and the verdict table counted only monthly momentum.
- Low (mine): "Data to" was blank for monthly momentum.

Second follow-up, 28 Dec 2026:
- High: NSP skipped a failed Angel download chunk silently (380 trades one run, 570 the next, same dates).
  It now retries, refuses data with a hole over 10 days, and saves the number of days with candles.
  This replaces the "holes inside the year" item above.

29 Dec 2026: Medium (mine): symbols Angel One refused were counted as price mismatches. They now show as not checked.
Critical: `swing_nse.py` and `momentum_nse.py` did not check that `universe.csv` matches the price store.
Ids are renumbered on every rebuild, so results after any rebuild could use the wrong companies
(win rate 8.7% one day, 26% the next). Both now stop, and older reports show as not valid.
Open: every NSE-store figure since `universe.csv` was made (26 Dec) needs a rerun, including in other notes.

Later 29 Dec:
- `win/swing_audit.ps1` (new, read-only): trades across price jumps, and the swing test without charges. Not yet run on real data.
- `compare_data.py` waits and retries shares Angel One refused (twice).

31 Dec:
- Price check excuses dividend ex-dates whose gap matches the dividend (ONGC, COALINDIA, POWERGRID were false
  alarms; Yahoo also repeats the previous close on 18 Mar 2025 for ONGC and POWERGRID).
- The swing test's doubtful list now includes every unconfirmed or unreadable action in the store.
- The swing audit ran on 29 Dec: no trade held across a price jump; with no charges the rule still trails NIFTY.

Still open: screen rules not backtested; price check opens its own Angel One session (effect on live prices
not checked); job status lost on restart. Regime: switching its ADX to Wilder needs a test first; ML not
retrained on the new regime labels.

## Verdict, 1 Jan 2027 (owner's runs, NSE store to 31 Dec 2026, 497 shares)
Swing: 172 trades, 8.7% won, -11.06% / -7.61% a year against NIFTY 14.74% / 7.66%. Momentum (2% risk):
126 trades, 31.0% won, -0.41% / -8.04%. Quarterly and monthly rules 0 of 4, NSP failed a full year.
**Retired. Do not retune these on the same history.**

Before testing any new idea:
1. Write the rule, sizing, costs and pass conditions, and commit them before the first run.
2. One run decides. A changed setting is a new trial: count it and record it.
3. It must beat NIFTY 50 after costs in both halves, inside the 2% risk and 3 position limits.
4. A pass earns paper trading only: 3 months and 50 closed trades with positive expectancy.

1 Jan 2027: the screen scores its saved shortlists once they are 30 days old (top 5 against all), and the
last run's status survives a restart.

## Automatic runs (1 Jan 2027)
`src/research_auto.py`, started by `run.py`. Weekly: price check, screen. Monthly: swing, momentum, large-cap
swing, NSP. Quarterly rules only when missing. Angel One jobs skip 08:45-16:00 on trading days. A failed run
is retried after 6 hours. The NSE-store tests run `nse_sync` and `nse_universe` first. `RESEARCH_AUTO=0` stops it.

1 Jan 2027, closing points: a second Angel One login is not new (ticker, NSP and holdings already log in) and
the ticker signs in again after a dropped socket; not observed live. The screen cannot be backtested without
past financials; its saved lists are scored from 30 days old.
