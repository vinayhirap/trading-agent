# Options OI

## 30 Dec 2026 (chat/oi)
- High, fixed: the page asked NSE for `option-chain-indices`, which NSE has retired (public reports). It now uses
  `option-chain-contract-info` and `option-chain-v3`. Not run against NSE: the build machine cannot reach it.
- High, fixed: a failed fetch served an old cached chain stamped with the current time.
- Low, fixed: unused signal code with untested BULLISH/BEARISH labels removed, and an Angel One fallback that
  called methods not expected in SmartAPI (not verified against the SDK).
- Max pain (saves.md T1) was already fixed on main in 188faae.
- Added: `scripts/oi_log.py` and `win/oi_log.ps1` (T2). Data in `data/options/`, not in git.

## Rules fixed before any data exists (score after 60 logged sessions, against "always up")
NIFTY, reading to that day's close. 09:30 reading; expiry days skipped for R31 and R45.
- R31: five strikes each side of ATM, ATM excluded: call OI > put OI = down, else up.
- R45: the same with ATM included.
- R58: strikes above spot only, next expiry: call OI > put OI = down, else up.
- R47: how often the close is beyond the strike with the most call OI or the most put OI.
- Straddle: how often the close stays within spot +/- ATM call plus put price.

## Next
- Scoring script once 60 sessions exist.
- `web/main.py`: days to expiry reads -1 on expiry day if computed from midnight (seen in code, not reproduced).
