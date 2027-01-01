# Market regime page (branch chat/regime)

29 Dec 2026, base origin/main aba7339. Each fault reproduced first.
- Critical, fixed: trend strength counted only toward "up", so a strong fall (ADX above 30) read as
  "sideways, mean reversion works". A fall is now scored as the mirror of a rise. Bull labels are unchanged.
- High, fixed: an untrained-state HMM probability was mixed into the score and shown as confidence.
- High, fixed: the daily summary passed closing prices to the detector and expected labels that do not exist
  (edited `src/alerts/daily_summary.py`, alerts area).
- Medium, fixed: evidence for and against was mixed; advice the rule was never tested for is removed;
  signal and stop multipliers are no longer shown; the size factor is marked as unused (`qa/` reads it).

Behaviour that changes elsewhere: more BEAR_TREND readings, so `event_bus` turns more BUY signals into HOLD,
and ML training that uses `get_regime_series` sees different labels. Not retrained or re-measured.

Open
- Medium: the label has never been tested as a signal.
- Medium: ADX uses a span-14 EMA, not Wilder smoothing (shared with the ML features, so not changed).
- Medium: cached prices can be up to 24 h old (the page now shows the candle date).

Follow-up (owner agreed to the `web/main.py` edit; regime route only):
- `src/analysis/regime_history.py`: timeline, sessions in a row, moves 5 and 20 sessions after each label,
  from the next close, about five years. A test checks that no label uses later candles.
- Candle dates are converted from UTC. Unused `trade_verdict` ("TRADE SHORT") and `method` removed.
- Medium, fixed: bear and ranging-high descriptions no longer give advice the history does not support.

30 Dec: the page refetches candles older than 15 minutes (was up to 24 h) and says when it falls back to
saved prices. It shows the standard Wilder ADX beside the faster one. Labels still use the faster one,
because switching would change the live BUY gate; that needs a test first. (`web/main.py`: regime route only.)

1 Jan 2027, closing points:
- The label stays on the fast ADX (no evidence either version predicts anything). The page now names it "fast",
  drops "strong" from the description, and says so when the standard ADX is below 25.
- No retraining needed for this change: `src/ml` does not use regimes.
- For the ML chat (Low): `run_pipeline_v3._regime_code` passes closing prices to the detector, so every
  training row is RANGING_LOW and the per-regime models never train.
