# UI session notes

## 26 Dec 2026
Base: `origin/main` at be849dc. Checked on Linux, Python 3.12, Chromium with synthetic data, no live feed.

Fixed: stale prices shown as live; open paper positions not marked to market; Portfolio page
(undefined entry, NaN P&L, no closed trades, losses without minus sign); Backtest results never
rendering and describing a method the engine does not use; NSE expiry shown as last Thursday;
FII/DII wrong key; unsupported accuracy claims; no data shown as HOLD 50%; NSP page had no
warning about its failed backtest. Added a header risk strip and `/api/risk`.
Closed paper trades are journalled from this change onwards.

Touches outside `web/templates/`: `web/main.py` (shared), `src/execution/paper_broker.py`,
`src/utils/market_hours.py`, `tests/test_ui.py`.

Open (Medium): System Health and Status report hard-coded results; Crude contract details and
Events RBI dates are unverified; 3 positions at 2% is 6% open risk and `MAX_PORTFOLIO_RISK` is not
enforced; daily loss limit counts realised losses only.

Not tested: Windows, live feeds, `.ps1` scripts, network tests. Charts, Options OI, Regime and NSP
need a review with live data.
