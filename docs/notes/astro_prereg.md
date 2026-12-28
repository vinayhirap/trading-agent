# Pre-registered tests, written 28 Dec 2026 before any run

No direction rules: enough have failed on this data that a new pass would likely be luck.

Data: NIFTY 50 daily open, high, low, close and India VIX close (2010 on). Weekdays only.
Periods: up to 2022-12-31 ("old") and 2023-01-01 on ("new").
Band: +-w around today's close, meant to hold 8 closes in 10. w = q x s, where q is the 0.8 quantile of
|move| / s over windows already finished (at least 500), so it never sees the window it is judged on.
Score (lower is better): 2w + 10 x max(|move| - w, 0), averaged.

## Test 1: a sharper range, 1 day and 1 week (5 sessions)
s is one of:
- current: EWMA (alpha 0.06) of close-to-close returns, as the page uses now
- range: the same EWMA of Garman-Klass variance plus squared opening gap
- vix: India VIX close / sqrt(252)
- blend: least squares of the coming variance on 1, 5 and 22 day range variance and VIX^2, refitted each year
  on earlier years only

A method replaces "current" only if its score is at least 3% lower in BOTH periods and it holds 75% to 85%
of closes in both. If several pass, the one with the lowest OLD score is used.

## Test 2: does the sky say anything about the SIZE of the next move?
Start from the best of test 1 (by old score). Ridge regression (penalty 10), refitted yearly on earlier years,
predicts a multiplier for w from the next session's weekday (both arms) plus sky: tithi, nakshatra, Moon sign,
retrogrades and Moon and planet aspects. All are known in advance.
Control: 20 made-up skies (the real features moved by 400 to 3000 days).

The sky passes only if it lowers the score against weekday alone in BOTH periods AND beats at least 19 of
the 20 made-up skies in both.
