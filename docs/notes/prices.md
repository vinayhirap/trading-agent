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
