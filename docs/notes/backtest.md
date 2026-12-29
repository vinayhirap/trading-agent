# Backtest page notes

## 29 Dec 2026
Fixed: High: old date ranges got only recent candles; buy-and-hold covered a different period than the rule
and paid no costs; US-dollar commodity and crypto candles were sized in rupees (removed from the page).
Medium: trade dates a day early (UTC); indicators warmed up inside the range; no input limits; today's
forming candle used; page broke without the chart library. Low: trailing exits labelled as stop losses.

Open: one symbol and one fixed rule, so no out-of-sample test; symbols are picked with hindsight;
fills assume the stop or target price is available; no DP fee netting for same-day sells.
