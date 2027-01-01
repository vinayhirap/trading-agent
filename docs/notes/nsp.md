# NSP notes

## 26 Dec 2026
- Base: origin/main c826bcf.
- NSP failed the owner-run backtest (see the overview), so Telegram BUY/SELL alerts are now off by default.
  Signals still show on the NSP page and in the log. `$env:NSP_ALERTS="1"` turns alerts on for paper testing.
- Checked: all 10 weekday holidays for 2027 match NSE circular CMTR78111 (22 Dec 2026).
- Checked on synthetic candles: backtest signals do not change when later candles are removed.
- Do not tune NSP on the same year and call it a pass.
\n## 29 Dec 2026\n- NSP messages now obey the Signal Alerts switch on the Alerts page (NSP_ALERTS=1 is still required).\n
## 31 Dec 2026
- Fixed: rounded-to-rupee stops; Yahoo fallback missing today; MCX priced from US futures; cooldown state lost on
  restart (now replayed like the backtest); login not renewed daily; holidays ignored; 14:55 candle never checked;
  damaged watchlist overwritten.
- Page: engine heartbeat, per-symbol last check, signal history with stop and targets.
- Stops are now kept to 2 decimals, so the recorded backtest was not re-run on exactly this code.
- Not changed: strategy rules and thresholds. NSP is still a failed strategy.
- TATAMOTORS became TMPV on 24 Oct 2025 (NSE circular, checked 31 Dec 2026): Yahoo fallback now asks for TMPV.
- Warm-up check (from freqtrade's recursive analysis): on synthetic candles the 200-bar replay gave the same
  137 signals as full history. Not checked on real candles.
- The dashboard now runs the engine (NSP ON + page opened), using the price feed's Angel One login.
  With the market closed it shows preview scores only. `python run_nsp.py` still works when the dashboard engine is not running.
- Signal results (T1 / Stop / Square-off, in R, before costs) are worked out from later candles, like a dry run.
  A signal older than the candle window when the engine next runs stays blank.

## 1 Jan 2027: backtest re-run by the owner (stops now kept to 2 decimals)
NIFTY50 5m, 1 Jan 2026 to 1 Jan 2027, Rs 25,000, scale 0.01: 568 trades, win 11.8%, expectancy -Rs 36.78,
net -Rs 20,893 (charges Rs 17,673), return -83.57%, max drawdown 83.57%, buy-and-hold -3.78%, every month negative.
FAILED. Banner updated. docs/PROJECT_OVERVIEW.md still has the earlier run (shared file, not edited).
