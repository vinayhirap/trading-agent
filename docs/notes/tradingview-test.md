# TradingView test page (2026-12-31)

Fixed: damaged alerts/NIFTY/account file broke the page (High); old NSE lists and account looked current (High);
half-day candles cached for good (High); failed refresh shown as success (Medium); non-atomic writes (Medium);
refused alerts invisible (Medium); unescaped HTML, column alignment, no auto-refresh (Low).
Added: refused-request log, profit factor, open-trade net, equity curve, last alert received.

Open:
- Fixed later: drawdown includes open positions at daily closes; intraday entries share cash, slots and
  risk with swing positions; test alerts are labelled apart.
- Low: swing sizing ignores earlier intraday profit or loss; daily loss limit is counted per book.
- Low: alerts.jsonl is re-read for every new alert.

Not done: browser view, live NSE/Angel One/TradingView calls, re-check of charges or TradingView IPs.
