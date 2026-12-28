# Astrology notes

## 26 Dec 2026 (base origin/main 2c35447)
- Added `src/astro/`, `scripts/astro_backtest.py`, `/astro` page, `tests/test_astro.py`, `requirements-astro.txt`.
- Wiring into shared `web/main.py` and `web/templates/base.html` is NOT applied: `docs/notes/astro_wiring.patch`.
- Result: **FAILED**. NIFTY 50, 1-minute data (github.com/technovusin/nifty50-historical-data), Apr 2017 to 24 Dec 2026.
  Rules fixed in advance: hit 47.0% before 2023 (p 0.95), 49.3% from 2023 (p 0.55). From 2023, long/flat after
  delivery charges and 0.05% slippage lost 24.1% a year; buy and hold made 8.8%.
- Single-factor search: 7 of 143 passed |t|>2 (6.6 expected by luck); 3 kept their sign later.
- Hora and Rahu Kaal: largest |t| is 2.1 across 8 tests, consistent with chance.
- Limits: approximate Lahiri ayanamsa, mean Rahu, sky read at 09:15, index prices with delivery costs on Rs 25,000
  as a stand-in for an ETF, buy and hold excludes dividends. Charges are those in `src/risk/costs.py` (not re-verified).
- Other projects looked at: financial-astrology-research/jesse-astrology-trading-strategy (112 stars, crypto, AGPL),
  its machine-learning repo (51 stars), and the hermetic-alpha package. No code copied; none of their claims checked.

## Next
- Run the script on Yahoo daily data from 2007 for a longer check. Do not tune the rules on the result.

## 26 Dec 2026, later
- Owner ran Yahoo ^NSEI from 18 Sep 2007: also FAILED (hit 48.9% before and after 2023; 4 of 146 single factors, 6.7 expected by luck).
- Open: `/astro` showed "Could not load" on the owner's PC. Not reproduced here. The page now shows the status.

## 26 Dec 2026, accuracy work (base origin/main 4018569)
- Added `src/astro/ml.py`: planet angles and pair angles into logistic regression and random forest.
- NIFTY Apr 2017 to Dec 2026, walk-forward, 1,475 days: real planets 50.2% and 50.9%, made-up planets 52.1% and 51.9%,
  always UP 52.2%. **No improvement.** Random 70/30 split: real 50.4% and 52.6%, made-up 48.5% and 52.8%.
- financial-astrology-machine-learning uses `createDataPartition` (random split) in its training scripts.
- financial-astrology-stats `phase4` monthly report (Oct 2020 to Dec 2022, 23,735 day-predictions) averages 54.1%
  accuracy against 53.6% in its prevalence column. How those predictions were generated was not audited.
- Stop here unless there is a new hypothesis written down first. More variants tried on the same data will produce a
  lucky one.

## 26 Dec 2026, after the merge (base origin/main b9eaa75)
- Page wiring is in `main`. The load failure was the app running outside the project `venv`.
- Owner's Yahoo run of the ML test (3,919 walk-forward days): real planets 51.2% and 51.1%, made-up planets 51.2% and
  50.3%, always UP 53.0%. Random split scored made-up planets up to 54.2%. **No improvement.**
- `data/astro_report.json` added to `.gitignore` at the owner's request.

## 26 Dec 2026, dated signals (base origin/main 7c9b1e6)
- `src/astro/outlook.py`: 1 day, 1 week, 1 month; 200-day trend, momentum, astrology; live record in `data/astro_report.json`.
- On 2017 to 24 Dec 2026 data no method beat both always-UP and buy-and-hold in both periods. **No proven edge.**
- Owner asked for 90%+ accuracy. Not achieved and not promised; the best hit rate since 2023 was 58.7% (1-month momentum, 46 windows, against 63.0% for always UP).

## 26 Dec 2026, automation (base 3145ffa)
- `win/astro_auto.ps1` schedules `scripts/astro_backtest.py` on weekdays at 16:00 and 08:00. Log: `logs/astro.log`.
- A run made after the covered session opened no longer records that signal as live.
- The PowerShell script has not been run on Windows.

## 27 Dec 2026, overnight US markets (base 3565149)
- `src/astro/drivers.py`: S&P 500, Nasdaq and VIX daily changes, logistic regression, walk-forward by year.
- Fixed before any real-data run: inputs, model, three targets (opening gap, open to close, close to close).
- **Not yet run on real data** (no Yahoo access in the build machine). Only checked on made-up series.
- An accurate opening-gap call would not be a tradable edge for cash equity: the move happens at the open.

## 27 Dec 2026, final results and handover
Owner's Yahoo run of the US-markets test (hit rate against always UP):
- Opening gap: 71.8% against 64.6%. Real skill, not tradable for cash equity.
- Open to close: 51.4% against 46.9% (always DOWN would score 53.1%); -25.4% a year after costs.
- Close to close: 52.5% against 53.0%. No skill.

Current state: `/astro` is live, `win/astro_auto.ps1` is installed, tests were 316 passed, 6 skipped on the owner's PC.
No method tested has a tradable edge. The wiring patch was removed: `web/main.py` and `base.html` already have it.

Next: after 50 or more finished live signals, compare them with always UP after costs. No further tuning on the same data.

## 27 Dec 2026, hour-by-hour calls
- `src/astro/slots.py`: six hourly slots, logistic regression on hora, nakshatra, tithi, Moon sign, weekday, Rahu Kaal and
  Moon aspects. Method fixed before testing. Frozen model in `slots_model.json` (rebuild: `scripts/astro_slots.py`).
- Walk-forward, 10,332 calls: 50.4% right against 51.4% for each hour's usual direction. **No edge.**
- Calls after 24 Dec 2026 are scored by the daily script from Yahoo hourly bars.

## 27 Dec 2026, planetary windows replace clock hours (owner's request)
- Windows end at planetary-hour changes, Rahu Kaal edges and Moon nakshatra or tithi changes. Second method tried on
  the same intraday history. Live scoring uses Yahoo 5-minute bars.

## 27 Dec 2026, expected range
- `outlook.ranges`: 80% band for 1 day, 1 week, 1 month from recent volatility; past prices only. How far, not which way.

## 28 Dec 2026, page review
Fixed:
- Medium: a live signal whose target date had no session (a holiday declared late) stayed "waiting" for ever.
  It now settles on the N-th session that did trade.
- Low: two signs on the wheel were both labelled "Vris"; empty live table had no message; two runs shared a temp file.
- Layout: next session first, long tables folded away.
Added: review of the last finished session (daily calls, expected range, time windows), live score per method,
almanac for the next session, model chance beside each window call, warning when the report is out of date.
No method or rule was changed or tuned.

28 Dec (TradingView, not the official NSE file): open 25280.8, close 25352.0, +0.28% on 25280.4.
Daily astrology reading DOWN (score -1.5): wrong. Momentum DOWN: wrong. 200-day UP: right. Close inside 25011-25549.
Window calls were all UP: 5 of 8 right on TradingView 5-minute bars. One day says nothing about skill.
Tithi, nakshatra, Moon sign and Rahu Kaal matched published almanacs.

Not tested: Windows, real Yahoo data for the new review.

## 28 Dec 2026, range and move-size tests (rules: astro_prereg.md, committed before the run)
TradingView NSE:NIFTY from 2006-10-06 and INDIAVIX from 2010-07-23, to 28 Dec 2026.
Interval score, lower is better (old / new):
- 1 day: current 3.513 / 2.837, range 3.491 / 2.811, vix 3.441 / 2.752, blend 3.436 / 2.865. None passed.
- 1 week: current 8.183 / 6.713, range 8.176 / 6.591, vix 7.917 / 6.432, blend 7.983 / 6.494. **vix passed.**
- Sky and size of the next move: **failed.** Score with sky 3.535 / 2.884 against weekday only 3.446 / 2.852;
  beat 18 of 20 made-up skies before 2023 and 8 of 20 after.
Used: India VIX for the 1-week range only. After the run (not part of the rule): block-bootstrap 90% interval
of the gain 1.4% to 5.4% before 2023, 1.8% to 6.9% after; better in 11 of 13 years.
The margin over the 3% bar is small before 2023. Re-run `scripts/astro_vol.py` on Yahoo data to confirm.

### Re-run on Yahoo data, 28 Dec (owner's PC): VIX not used
`scripts/astro_vol.py`, NIFTY 2007-09-17 to 2026-12-24. 1 week, current / vix: old 8.204 / 7.963 (2.9% better,
under the 3% bar), new 6.714 / 6.433 (4.2%). **Not passed**, so the 1-week range is from recent price swings again.
The sky failed here too (beat 20 of 20 made-up skies before 2023, 7 of 20 after, and scored worse than weekday only).
Do not move the bar. A new VIX test needs data after 28 Dec 2026.
