# Telegram alerts: no stale, no duplicate (27 Dec 2026)

One sent-history (`data/alerts/sent.db`, not in git) is shared by the dashboard and the NSP runner and
survives restarts.

| Message | Sent | Not sent when |
|---|---|---|
| Price / RSI alert | once per crossing; repeating alerts at most hourly | price older than 2 min, market closed, MCX without the Angel feed |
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
