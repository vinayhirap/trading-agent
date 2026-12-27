# Order ticket, 27 Dec 2026
## Fixed
Hidden controls showed (Follow live; stop and target in Sell mode); double-click skipped the review;
target below the buy price accepted; adding without a target erased the old one; slippage missing from the
risk limit; uneven columns. Added: stop % and R buttons, net gain, reward to risk, break-even, cash, holding.

## web/main.py (changed with the owner's go-ahead)
- Fixed: fills use the server price; a sell with no price is refused; size counts shares held; whole quantities only.

## Not tested
Windows, real Angel One prices, phone screenshot by eye.
