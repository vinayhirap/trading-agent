# Session notes: ML

Branch `chat/ml`. 26 Dec 2026.

## Added
- `src/ml/`: ranks the 500 most traded NSE shares over 10, 65 and 250 market days (LightGBM, one model per test year).
- `scripts/ml.py`, `win/ml.ps1`: test, then write `web/static/ml/predictions.json`. `--resume` carries on a stopped run.
- `/static/ml/index.html`, panels on Dashboard, Trade, Holdings, Scanner and Charts. `web/main.py` not touched.
- Live record of top-20 calls in `data/ml/ledger.csv`.

## Results (history to 26 Oct 2026, tests 2012-2026, Rs 8,000 a trade, 0.95% a round trip)
| Horizon | Rank IC (t) | Top 3 / top 20 a year | NIFTY with dividends | Worst daily fall top 3 | Verdict |
|---|---|---|---|---|---|
| 2 weeks | 0.095 (10.0) | 2.4% / 3.3% | 11.8% | 61.5% | FAILED |
| 3 months | 0.13 (5.9) | 25.7% / 25.3% | 12.5% | 50% | FAILED |
| 1 year | 0.156 (5.0) | 13.2% / 21.0% | 13.2% | 73% | FAILED |

Scores can differ very slightly between runs; returns moved by up to 0.4 points.

## Automation
`win/setup_auto.ps1` (run once) adds a weekday 20:00 task for `scripts/auto_ml.py` and a Startup shortcut for the
dashboard. Failures show on the ML panels. Live calls are recorded at most once a week.

## Open
| Severity | Flaw |
|---|---|
| High | No horizon passes. Do not trade on these ranks |
| High | History is a third-party snapshot (`ancap97/NSEDATA4ME`), not checked against NSE or Angel One |
| Medium | Days added from the local NSE store have no delivery % or trade count (shown as a warning) |
| Medium | The daily-fall check was added after the first results were seen. It is stricter, not looser |
| Medium | A delisted share exits at its last close, which is optimistic. Dividends are not adjusted |
| Medium | No fundamentals, news or intraday inputs |
| Low | Shares listed after the snapshot (26 Oct 2026) are not covered until it is fetched again |
| Low | Indices, MCX, crypto, currencies and less traded shares have no model |
| Low | Live record uses the next close as entry; the backtest uses the next open |

## Next
1. Cross-check the history (`scripts/nse_crosscheck.py`).
2. Reduce the 3-month fall (market filter, more holdings). Fix the rule first, then judge it on the live record.
3. Add delivery % to the local store.
4. Paper trade the 3-month ranks only as an experiment.

## Not tested
Windows, the `.ps1` file, real files from NSE after the snapshot, Angel One data, holdings chips with real holdings.

## Holding rules (history to 26 Oct 2026, Rs 25,000, 3 positions, chosen on 2012-2019 only)
| Horizon | Chosen rule | To 2019: a year / worst fall | From 2020: a year / worst fall |
|---|---|---|---|
| 2 weeks | keep while in best tenth | 24.7% / 41.3% | 15.5% / 47.5% (plain top 3: 3.5% / 53.9%) |
| 3 months | skip most volatile third | 22.5% / 43.6% | 15.7% / 61.4% (worse than plain) |
| 1 year | skip most volatile third | 13.6% / 64.6% | 10.2% / 45.0% |

Seven rules were tried. A cash-in-weak-market rule did not help. NIFTY itself fell 38% from 2020, so no verdict changed.
Ideas taken from Qlib (hold and replace few) and public NSE momentum repos (market filter); no code copied.
The page is `web/templates/ml.html`, saved by `scripts/build_ml_page.py`; run it after changing the layout.

## Missed demergers (27 Dec 2026)
`src/ml/data.py` corrects 58 demergers (26 in universe stocks) listed in `data/nse/snapshot_check.csv`,
only where the snapshot fell more than the store and NSE lists a scheme. No verdict changed.

| Top 3 / top 20 a year | before | after |
|---|---|---|
| 2 weeks | 2.4 / 3.3% | 3.9 / 3.2% |
| 3 months | 25.7 / 25.3% | 21.4 / 25.7% |
| 1 year | 13.2 / 21.0% | 11.9 / 19.9% |

Open, High, data area: most of the other 47 disagreements are splits or bonuses that the NSE store failed to apply
(e.g. SINTEX 2017-05-25, CGPOWER 2016-03-15, several ETFs). Re-run `scripts/nse_snapshot_check.py` after fixing.
Skipped as unconfirmed (no scheme listed): GATECH 2017-01-10, HEGAM 2026-09-07, VERTOZ 2025-07-11.

## Live test of the keep rule (27 Dec 2026)
`data/ml/rules.csv` records holdings for "top 3" and "top 3, keep while in best tenth" each time a period ends,
on all horizons. Entry is the next close (the backtest uses the next open). Keep this file; it is not on GitHub.

## Delivery data for recent days (27 Dec 2026)
`src/ml/delivery.py` fetches NSE `sec_bhavdata_full` for days after the snapshot into `data/ml/delivery/` and fills
delivery % and trade counts, which closes the "newest days lack inputs" flaw once the files arrive.
Format taken from `ancap97/NSEDATA4ME` (checked 27 Dec 2026). Not tried against a live NSE file.

## Risk-rule version (27 Dec 2026)
Top 3 by the keep rule, 10% stop (sold at the next close), 20% of capital each. Added after the other results had been
seen, so it changes no verdict and is never auto-selected. It is tracked in `data/ml/rules.csv` from its first run.

| Horizon | A year, 2012 on | Worst daily fall | NIFTY with dividends |
|---|---|---|---|
| 2 weeks | 10.4% | 36.8% | about 11.6% |
| 3 months | 16.4% | 35.9% (limit 35) | about 11.6% |
| 1 year | 3.7% | 38.6% | about 11.6% |

Do not tune the stop until a horizon passes: that would fit the rule to the answer.

## Model comparison (27 Dec 2026, history to 26 Oct 2026)
`research/model_compare.py`; rule fixed before running: winner = highest mean rank IC on 2012-2019.

| Horizon | Winner | IC to 2019 / from 2020 | LightGBM (current) |
|---|---|---|---|
| 2 weeks | LightGBM | 0.109 / 0.071 | same |
| 3 months | LightGBM | 0.167 / 0.085 | same |
| 1 year | XGBoost | 0.202 / 0.091 | 0.200 / 0.095 |

Ridge, LambdaRank and a small neural net ranked worse on the rule. XGBoost's 1-year edge did not hold from 2020.
No model was changed. DoubleEnsemble, sequence models and new inputs were not tested.

## DoubleEnsemble (27 Dec 2026)
`research/double_ensemble.py`, a compact three-member version, same rule and data as the comparison above.

| Horizon | IC to 2019 / from 2020 | LightGBM (current) | Outcome |
|---|---|---|---|
| 2 weeks | 0.103 / 0.066 | 0.109 / 0.071 | LightGBM |
| 3 months | 0.163 / 0.082 | 0.167 / 0.085 | LightGBM |
| 1 year | 0.201 / 0.087 | 0.200 / 0.095 | ahead by 0.001 to 2019, behind from 2020 |

No model was changed. Still untested: sequence models, and dated quarterly results as inputs.

## ML page audit (29 Dec 2026)
Fixed: non-atomic writes of ledger.csv, rules.csv and predictions.json (High); risk-rule live costs used the wrong
position size, and the page compared its return with a NIFTY figure measured differently (Medium); saved page out of
date, bad status.json blanked the page (Medium). Added: ranking detail (idea from Alphalens tear sheets), symbol
suggestions, tab kept in the address, yearly numbers.
Needs one `python scripts/ml.py` run to fill the new NIFTY figure.
Open: turnover and decile-spread charts (Low); keep rule ignores rebalancing costs of kept shares (Low); a live pick
that stops trading stays "open" for ever (Low).

## Start days (29 Dec 2026)
Sample dates were counted back from the newest day, so one new day moved all past dates (High). The grid now counts from
2006-01-01, all 5 weekly grids are trained and every start day is tested. Headline return is the median, the fall check
uses the worst. Still single-grid: the holding-rules table and the live record. A run does about 5 times the model work.
Also open: strategy.compare crashes if either side of 2020 has under 250 days (Low, not reachable with real data).

## Entry price and rules table (29 Dec 2026)
Live record and live rules measured from the next day's close; the backtest buys at the next open (Medium). Fixed.
Holding-rules table now uses all start days too (median return, worst fall). Supersedes "still single-grid" above.
