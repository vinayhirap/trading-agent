# Holding less when the portfolio is turbulent. Fixed on 2 Jan 2027, before any run. Do not change after seeing results.

- Measure: yearly volatility of the portfolio's own daily returns over the last 63 market days.
- Every 21 market days set the share invested to min(1, 20% / volatility), using data up to the day before.
  The rest is cash earning nothing. No borrowing.
- Each change costs half a round trip on the part moved.
- Tried on: top 3, top 3 keep, 10 shares. All three horizons. No other settings.
- To count: beat NIFTY 50 (median start and worst start), stay ahead from 2020, worst daily fall 35% or less.

Added after the model's results were known, so a pass changes no verdict. It only earns a paper record.
Idea: volatility-managed momentum (for example github.com/murtaza15/momentum_crashes); no code copied.

Run, after win\ml.ps1: `python research/vol_managed.py`
