# Session notes: data

Branch `chat/data`, based on `origin/main` at c826bcf. Updated 26 Dec 2026.

## Done
- `win/nse_snapshot_check.ps1`: compares the ML history snapshot with the NSE store (not yet run on real data).
- Month-end universe (`win/nse_universe.ps1`, `nse_universe.members(u, day)`): top 200 by 6-month median turnover, delisted kept. For the model and backtest area to use.
- Angel One cross-check of the most traded stocks: `win/nse_crosscheck.ps1` (not yet run on real data).
- Full download 2016 to 24 Dec 2026: 5.27 million rows, 3,710 securities. Some splits are cut short or absent in the daily files; NSE website exports in `data/nse/manual/` fill them.
- First real download (1-24 Dec 2026) worked. Fixed: ISO ex-dates were dropped, so no action was applied.
- NSE daily store: `src/data/nse_store.py`, `scripts/nse_sync.py`, `win/nse_sync.ps1`, data in `data/nse/` (ignored).
  Keeps delisted stocks, adjusts splits and bonuses, writes `actions.csv` and `quality.csv`.
- The cache fix, its test and the research doc are already on `main`.
- Fixed: `DataManager.get_ohlcv` returned a short cache for a long request (`tests/test_data_cache.py`).
  A symbol listed after the requested start is now downloaded on every call (Low).
- Research and change list: `docs/RESEARCH_AND_ROADMAP.md`.

## Open
| Severity | Flaw |
|---|---|
| High | Model history is Yahoo only; Angel One candles are not used by `DataManager` |
| High | Model universe is today's large caps (survivorship bias). Owned by the model or backtest area |
| High | Model gate does not compare with NIFTY 50. Owned by the model or backtest area |
| Medium | Live model threshold differs from the tested selection rule. Owned by the model area |

## Next
1. Run the download on the owner's PC and review `quality.csv`; compare a few stocks with Angel One.
2. Point-in-time universe by liquidity.
3. NIFTY 50 Total Return series.

## Not tested
Real NSE files (NSE was not reachable from the build machine; URLs and columns follow the layouts used by
`ancap97/NSEDATA4ME`, read 26 Dec 2026), Windows, live Angel One data.

## Limits
- Dividends and rights are not adjusted. Demergers are estimated from the opening price gap.
- Nothing in the app reads this store yet, so signals are unchanged.
- A download that fails is retried only if the day is within the last week or `--from` covers it.

## For the shared overview (not edited from this branch)
Add the two High data and model flaws above and link this file.

## Ticker lookup fix (26 Dec 2026, base c4c2ad8)
- Critical, fixed: partial name matching made ITC load Bitcoin and LT.NS load TCS. Matching is now exact.
- Backtest download fallback no longer tries `SYMBOL-USD` for a share.
- Owner: run `python scripts/clear_bad_cache.py` once (renames spoiled cache files to `.bad`).
- Any backtest or model made earlier with an affected symbol should be rerun.

## Angel One (26 Dec 2026)
- Critical, fixed: `smartapi-python` logged the API key, and on a failed login the password and one-time
  code, to the console and `logs/`. Requests details are now removed (`src/utils/safe_smartapi.py`).
  Owner: check old files under `logs/` and change the password if it appears there.
- Added `.\win\compare_data.ps1`: Angel One against Yahoo daily returns, plus a check of hard-coded tokens.
  The app still uses Yahoo for history. Switch only after reading the comparison.
