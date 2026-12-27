# Order ticket, 27 Dec 2026
## Fixed
Hidden controls showed (Follow live; stop and target in Sell mode); double-click skipped the review;
target below the buy price accepted; adding without a target erased the old one; slippage missing from the
risk limit; uneven columns. Added: stop % and R buttons, net gain, reward to risk, break-even, cash, holding.

## Open, needs web/main.py (shared file)
- High: paper fills use the price the browser sends (within 2%), not the server's live price.
- High: a sell with no last price is accepted at any price.
- Medium: /api/size ignores the share already held.
- Low: fractional quantity is truncated; raw exception text reaches the page.

## Not tested
Windows, real Angel One prices, phone screenshot by eye.
