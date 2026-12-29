# Session notes: live prices and predictions

Branch `chat/prices`. 26 Dec 2026. Linux, Python 3.12. Not run with a live Angel One feed.

## Fixed
- High: the 10-second Yahoo refresh overwrote Angel One ticks, so prices shown could be delayed.
- Medium: paper buys accept Angel One prices only.
- Medium: predictions and regime alerts were produced while the market was closed.

## Open
- Predictions already recorded on closed markets remain in `data/learning_v2.json`.
- The pages do not show each price's source.
- A stock with no tick for 60 s can show a Yahoo price until the next tick, and a paper buy then refuses it.

## 26 Dec, header showed USDINR 1.99
- High: ticks were matched by token number alone, although numbers repeat across exchanges. Now
  matched by (exchange, token). Likely cause of the bad value, not confirmed on a live feed.
- The range check on rates comes from the other fix (3decaba).
\n## 29 Dec 2026\n- Fixed (Medium): a delayed Yahoo 1-minute bar for NSE shares and indices was stamped with the fetch time,\n  so it counted as fresh. Age now runs from the bar. Without Angel One, a delayed feed now shows as stale.\n- Open: Single-symbol fallback lookups (`fast_info`) carry no quote time; a changed value counts as new.\n