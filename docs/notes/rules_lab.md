# Rule lab (saves.md T3, T4)

Fixed on 31 Dec 2026, before any run on real data. Do not change a definition after seeing its result.

## Intraday, NIFTY 5-minute, `win\rule_lab.ps1`
Fill next open, stop first, square off 15:15, intraday charges and slippage, traded at 0.01 of the index with
Rs 25,000, 1% risk. Definitions: docstrings in `src/backtesting/intraday_rules.py`.
Pass: 100+ trades, positive expectancy in both halves, return above holding over the same candles.
R7 assumes Tuesday expiry for the whole period, which is wrong before that change: read it as indicative only.
R2 is in its own script (below).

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

Failed rules are not tuned on the same data.

31 Dec 2026, intraday, run on the owner's PC: NIFTY 5-minute, 2025-01-01 to 2026-12-31, Rs 25,000, holding +6.3%.

| Rule | Trades | Per trade | Return | Verdict |
|---|---|---|---|---|
| R1 | 493 | Rs -41 | -82% | FAIL |
| R3 | 346 | Rs -52 | -72% | FAIL |
| R4 | 123 | Rs -72 | -35% | FAIL |
| R5 | 690 | Rs -35 | -95% | FAIL |
| R6 | 115 | Rs -73 | -33% | FAIL |
| R7 | 66 | Rs -78 | -21% | FAIL |
| R8 | 87 | Rs -79 | -28% | FAIL |

Item 22: 52.0% of 404 days kept going after 09:30. R3 and R8 failed, so their variants are not built.

## R2 (item 2), `win\rule_lab_stocks.ps1`, fixed before any run
25 large F&O shares, one year. 09:15 candle green with body 60% or more of its range; 09:20 range smaller; both
close above the previous day's high. Buy a break of the 09:20 high (up to 15:00), stop 0.7%, leave after a close
under the 5 EMA or at 15:15. Rs 25,000 a trade. Pass: 100+ trades, positive in both halves.

1 Jan 2027, R2 (25 shares, 2026-01-02 to 2027-01-01): 254 trades, -0.28% per trade, halves -0.21% / -0.36%, win rate 21.7%. FAIL.
