# Angel One index codes, 28 Dec 2026

## Fixed (Critical)
NIFTYIT used `99926037`, which is Nifty Financial Services: the live price read 28,372 while Nifty IT traded
31,397 to 31,872, and its scanner signal (SELL), stop and target were wrong. FINNIFTY used `99926025`
(Nifty PSU Bank). Now 99926008 and 99926037.

Signals, predictions or price alerts recorded for NIFTYIT or FINNIFTY while Angel One was connected used
the wrong prices: ignore them.

## Not tested
Against a live Angel One login. Check that NIFTY IT on the dashboard matches NSE after the restart.
MCX and currency codes are picked from the instrument list and were not checked here.
