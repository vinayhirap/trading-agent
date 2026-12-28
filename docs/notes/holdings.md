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

## Open
- Groww docs do not say whether `quantity` includes `t1_quantity`. The page warns when T1 is above 0.
  Compare with the app after a buy.
- No buy dates from Groww: no XIRR, holding period or tax. Needs a tradebook import.
- BSE-only shares get no price (only `.NS` is tried).
- `/api/portfolio?source=groww` (web/main.py) still shows cost as price when Yahoo fails. No page was found using it.
- Verdict rules are still not backtested.
- Groww charges taken from secondary sites (checked 28 Dec 2026), same formula as `src/risk/costs.py`.
  Confirm with a contract note.

## Not tested
Live Groww, Yahoo or Google News calls; Windows; your real holdings.
