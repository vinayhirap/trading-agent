# TradingView test page (2026-12-31)

Fixed: damaged alerts/NIFTY/account file broke the page (High); old NSE lists and account looked current (High);
half-day candles cached for good (High); failed refresh shown as success (Medium); non-atomic writes (Medium);
refused alerts invisible (Medium); unescaped HTML, column alignment, no auto-refresh (Low).
Added: refused-request log, profit factor, open-trade net, equity curve, last alert received.

Open:
- Fixed later: drawdown includes open positions at daily closes; intraday entries share cash, slots and
  risk with swing positions; test alerts are labelled apart.
- Fixed later: swing and intraday now share realised profit and daily loss.
- Low: a swing stop hit during the day does not count toward that day's intraday loss limit (no time on daily bars).
- Medium: today's daily loss cannot be checked when an alert arrives; the phone message now says so.
- Left as is: alerts.jsonl is re-read for every new alert (small file, 30 a minute at most).

Not done: browser view, live NSE/Angel One/TradingView calls, re-check of charges or TradingView IPs.
