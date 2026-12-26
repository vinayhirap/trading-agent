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
