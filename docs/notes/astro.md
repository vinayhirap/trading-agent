# Astrology notes

## 26 Dec 2026 (base origin/main 2c35447)
- Added `src/astro/`, `scripts/astro_backtest.py`, `/astro` page, `tests/test_astro.py`, `requirements-astro.txt`.
- Wiring into shared `web/main.py` and `web/templates/base.html` is NOT applied: `docs/notes/astro_wiring.patch`.
- Result: **FAILED**. NIFTY 50, 1-minute data (github.com/technovusin/nifty50-historical-data), Apr 2017 to 24 Dec 2026.
  Rules fixed in advance: hit 47.0% before 2023 (p 0.95), 49.3% from 2023 (p 0.55). From 2023, long/flat after
  delivery charges and 0.05% slippage lost 24.1% a year; buy and hold made 8.8%.
- Single-factor search: 7 of 143 passed |t|>2 (6.6 expected by luck); 3 kept their sign later.
- Hora and Rahu Kaal: largest |t| is 2.1 across 8 tests, consistent with chance.
- Limits: approximate Lahiri ayanamsa, mean Rahu, sky read at 09:15, index prices with delivery costs on Rs 25,000
  as a stand-in for an ETF, buy and hold excludes dividends. Charges are those in `src/risk/costs.py` (not re-verified).
- Other projects looked at: financial-astrology-research/jesse-astrology-trading-strategy (112 stars, crypto, AGPL),
  its machine-learning repo (51 stars), and the hermetic-alpha package. No code copied; none of their claims checked.

## Next
- Run the script on Yahoo daily data from 2007 for a longer check. Do not tune the rules on the result.

## 26 Dec 2026, later
- Owner ran Yahoo ^NSEI from 18 Sep 2007: also FAILED (hit 48.9% before and after 2023; 4 of 146 single factors, 6.7 expected by luck).
- Open: `/astro` showed "Could not load" on the owner's PC. Not reproduced here. The page now shows the status.
