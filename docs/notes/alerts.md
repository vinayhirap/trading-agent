# Telegram alerts: no stale, no duplicate (27 Dec 2026)

One sent-history (`data/alerts/sent.db`, not in git) is shared by the dashboard and the NSP runner and
survives restarts.

| Message | Sent | Not sent when |
|---|---|---|
| Price / RSI alert | when at or past the level; repeating alerts at most hourly | price older than 2 min, market closed, MCX without the Angel feed |
| Model signal | once per symbol, direction, day | market closed, stale price or candles, "signal_alert" switched off |
| Regime change | once per symbol, new regime, day | stale price |
| FII/DII extreme | once per data date | figures older than 4 days |
| Daily summary | once per day, 15:35 to 20:00 | holiday; figures not dated today are left out |
| Paper stop/target exit | once, when it closes | "trade_executed" switched off |
| NSP | once per bar and side | `NSP_ALERTS` is not 1 |

A message Telegram did not receive is retried. A timeout after sending is not retried: it may have
arrived, so it can occasionally be lost.

Untested rule signals are no longer in the daily summary. `$env:SUMMARY_SIGNALS="1"` before `python run.py` brings them back.

Not changed: the manual test button and your own trade confirmations always send. Two copies of the
project on two PCs keep separate histories.

TradingView messages are tried 3 times (0, 5, 30 s) unless the send timed out.
Removed the unused `RiskHandler` and `AlertHandler` from `event_bus.py`; the latter sent to Telegram with no history.

## Alerts page audit (28 Dec 2026, from 7fb39b5)

Fixed:
- Critical: the page sent `price_above` etc., the server accepts `ABOVE` etc., so no alert could be created from the page.
- High: a one-time alert was deleted from view even when nothing was sent (no token, or switch off).
- High: % alerts made while the market was shut had no reference and never fired.
- High: RSI used cached daily candles, so it did not move with the price.
- Medium: page said Telegram was connected without a token; duplicates, RSI above 100 and very long notes
  were accepted; a damaged alerts file was overwritten; "System Alerts" switch controlled nothing;
  wrong currency sign and precision for index and currency values.
- Low: chat id written to the log; preferences file not written atomically; unused `data/alerts.json`
  removed from git (it remains in history).

Added: triggered and expired list with delivery result, "Set again", distance to level, reason an alert
is waiting, 365-day expiry, 50-alert limit.

Open:
- Medium (prices): `price_store.update_batch` can replace a fresh Angel price with a fallback one, and a
  delayed fallback quote counts as fresh because age is measured from the fetch. Read in code, not reproduced.
- Medium: NSP and TradingView messages ignore the page switches.
- Low (`web/main.py`): `/api/config-status` checks the token only, not the chat id.
- Not built (need routes in `web/main.py`): pause, edit, day-change % alerts.
- No check for splits or bonuses.

