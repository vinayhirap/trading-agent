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
- Score with `win\score_readings.ps1`; no verdict before 60 logged days.

## 1 Jan 2027 (chat/oi): page review
- High, fixed: PCR and max pain used only 10 strikes each side of ATM. They now use the whole chain.
- High, avoided: new CSV columns would misalign an existing month's log; the logger keeps the file's header.
- Medium, fixed: days to expiry was one short (-1 on expiry day); "Updated" showed the click time, not NSE's;
  a slow reply could show one index under the other's name.
- Low, fixed: "resistance/support/new shorts" labels claimed who opened positions; bars did not fill the width;
  the empty IV Rank card is gone.
- Added: expiry selector, ATM IV, straddle range, OI walls, buildup labels, and an Action card (paper only).
  The action uses R31, NIFTY only, NOT scored. Risk 2%; the "stop at least 20% of premium" floor is a
  rule of thumb, not tested.
- Lot sizes 65 (NIFTY) and 30 (BANKNIFTY) match secondary sources, checked 1 Jan 2027.
- Not run against live NSE.
- Next: score R31 after 60 sessions; PCR and max pain history from `data/options/`.

## 1 Jan 2027 (chat/oi): live ticks
- The page now uses `/ws/options`. Premium, OI and volume for 30 strikes each side of ATM tick from Angel
  SnapQuote on the app's existing socket; IV and farther strikes stay on the NSE snapshot (re-read every 60s).
- OI and volume units are measured against NSE (contracts or units). If neither fits, NSE's figures are kept.
- Medium, fixed: the action allowed a paper entry at any time of day; now 09:30 to 09:45 only.
- Low, fixed: "-0.00L", flat-looking IV bars, uneven KPI cards, "Rs" and rupee signs mixed.
- NOT run against the live Angel feed. Check the units and the "Live" label on the next trading day.
- High, fixed (found from after-close screenshots): ticks older than the NSE snapshot replaced it. They are
  now ignored, and no ticks are applied when the market is closed.
- Low, fixed: buildup labels on OI moves under 1% (a display choice); "Market closed" on the Feed card.
