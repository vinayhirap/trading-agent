# NSP notes

## 26 Dec 2026
- Base: origin/main c826bcf.
- NSP failed the owner-run backtest (see the overview), so Telegram BUY/SELL alerts are now off by default.
  Signals still show on the NSP page and in the log. `$env:NSP_ALERTS="1"` turns alerts on for paper testing.
- Checked: all 10 weekday holidays for 2027 match NSE circular CMTR78111 (22 Dec 2026).
- Checked on synthetic candles: backtest signals do not change when later candles are removed.
- Do not tune NSP on the same year and call it a pass.
\n## 29 Dec 2026\n- NSP messages now obey the Signal Alerts switch on the Alerts page (NSP_ALERTS=1 is still required).\n