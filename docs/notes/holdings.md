# Holdings page (chat/holdings)

## Fixed (28 Dec 2026)
- Critical: a share with no price showed its cost as the price and P&L 0.
- High: under 21 days of history also showed cost as price.
- High: two rows of one symbol overwrote each other's weight.
- High: CSV names mapped to wrong tickers (ICICI AMC, Nykaa, HUDCO, Ola Electric, Akash).
- High: Groww rows with average 0 (bonus, transfer) were silently dropped.
- Medium: stale prices not flagged; age of the holdings list not shown; non-atomic saves;
  saved-list path depended on the start folder; Tata group missed TMPV and TMCV.

## Added
Totals, last-session change, P&L after selling costs, risk spread check, sector split, sort, filter,
hide amounts, CSV download. Ideas taken from Ghostfolio (X-ray, allocation); no code copied.

## Closed (29 Dec 2026)
- T1 shares are reconciled from Groww's settled counts; the page asks you only when they do not add up.
- Returns, holding period and tax from an imported Groww order history (stored in `data/cache/`, git-ignored).
  Column layout taken from a third-party tool (downloaddoctor/tradefolio), not yet tried on a real file.
- BSE-only shares are priced through `.BO`.
- `/api/portfolio?source=groww` no longer shows cost as price.
- Also fixed outside this page: max pain (call and put payouts swapped), NSP confidence ignored for a listed
  symbol, phone menu could not be closed by its button, regime description not shown, outdated QA checks.
- Touched outside the holdings area: `scripts/_data.py` (suffix argument), `src/analysis/options_oi.py`,
  `src/nsp/nsp_manager.py`, `web/static/css/app.css`, `web/templates/regime.html`, `requirements-core.txt`, `qa/`.

## Open
- ATR (`src/features/indicators.py`) uses span smoothing, not Wilder's, so stops differ from TradingView
  (`qa` check fails). Changing it changes model inputs, so the models must be retrained in the same change.
- Tax leaves out surcharge, carried-forward losses, 2018 grandfathering and bonus or split lots.
- Tax rates and Groww charges come from secondary sources. Confirm with a contract note or an adviser.
- Verdict rules are still not backtested.
- `qa` Backtest button check needs internet access to cdn.jsdelivr.net.

## Not tested
Live Groww, Yahoo or Google News calls; a real order history file; your real holdings.

## From the first live run (29 Dec 2026)
- High: 4 of 14 shares (57% weight) used an older close with no notice. Now topped up from BSE, else named.
- Medium: selling cost overstated on small holdings (`src/portfolio/fees.py`).
- Low: "-0 points", "-₹0", "1 shares". ML scores hidden on this page while every ML test fails (`badge.js`).
- The BSE top-up did not help on the live run (the same 4 shares stayed on 24 Dec). Missing days now come from
  NSE's bhavcopy (`data/cache/bhav/`), BSE as backup; the page says why if NSE refuses. Not yet seen live.
