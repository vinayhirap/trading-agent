# Session notes: data

Branch `chat/data`, based on `origin/main` at be849dc. Updated 26 Dec 2026.

## Done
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
NSE daily store: bhavcopy including delisted stocks, corporate actions, quality checks.

## Not tested
Windows, live Angel One data, network tests.

## For the shared overview (not edited from this branch)
Add the two High data and model flaws above and link this file.
