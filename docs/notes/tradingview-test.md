# TradingView test page (2026-12-31)

Fixed: damaged alerts/NIFTY/account file broke the page (High); old NSE lists and account looked current (High);
half-day candles cached for good (High); failed refresh shown as success (Medium); non-atomic writes (Medium);
refused alerts invisible (Medium); unescaped HTML, column alignment, no auto-refresh (Low).
Added: refused-request log, profit factor, open-trade net, equity curve, last alert received.

Open:
- Medium: drawdown counts closed trades only, so it understates open-position losses.
- Medium: swing and intraday books of one strategy each assume the full capital and position limit.
- Low: alerts.jsonl is re-read for every new alert.

Not done: browser view, live NSE/Angel One/TradingView calls, re-check of charges or TradingView IPs.
