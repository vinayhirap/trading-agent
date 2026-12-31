# Rule lab (saves.md T3, T4)

Fixed on 31 Dec 2026, before any run on real data. Do not change a definition after seeing its result.

## Intraday, NIFTY 5-minute, `win\rule_lab.ps1`
Fill next open, stop first, square off 15:15, intraday charges and slippage, traded at 0.01 of the index with
Rs 25,000, 1% risk. Definitions: docstrings in `src/backtesting/intraday_rules.py`.
Pass: 100+ trades, positive expectancy in both halves, return above holding over the same candles.
R7 assumes Tuesday expiry for the whole period, which is wrong before that change: read it as indicative only.
R2 (09:25 share breakout) is not built: it needs 5-minute candles for F&O shares.

## Daily, all main-board shares, `win\rule_lab_daily.ps1`
S1: gap up over 5% on an up day; within 10 sessions a green candle touching the 15 EMA and closing above it.
S2: close above the previous 20-day high (first day) with delivery 50% or more. S2_all: same without the filter.
Both: buy next open, stop at the signal low, leave after a close under the 9 EMA or 60 days.
Liquidity: median traded value of Rs 5 crore over the previous 60 days.

## Forward test of named indicators (T9)
Use the TradingView bridge (`integrations.md`): one strategy tag per indicator, alert on bar close, with a stop.

## Results
31 Dec 2026, daily, run on the owner's PC (2005 to 2026), net per trade:

| Rule | Trades | All | First half | Second half | Verdict |
|---|---|---|---|---|---|
| S1 | 3,330 | -0.14% | -0.79% | +0.51% | FAIL |
| S2 | 13,865 | -0.98% | -0.94% | -1.02% | FAIL |
| S2_all | 46,889 | -0.92% | -0.82% | -1.02% | FAIL (the delivery filter added nothing) |

Failed rules are not tuned on the same data. Intraday: not run yet (Angel One rate limit, fixed in the download).
