# Dip rule (S3), fixed on 1 Jan 2027 before any run on real data. Do not change it after seeing a result.

A widely published idea: a share in a long uptrend that drops sharply for a day or two tends to bounce.

- Shares: all main-board, delisted included. Median traded value Rs 5 crore over the previous 60 days, price up to Rs 8,000.
- Setup, on the close: close above its 200-day average and 2-day RSI below 10.
- Buy the next open. Stop 6% below entry (Rs 480 on Rs 8,000, under 2% of Rs 25,000).
- Sell at the next open after a close above the 5-day average, or after 10 sessions.
- Charges, DP fee and 0.1% slippage each way. One open trade per share.
- Control: the same shares on any uptrend day, bought the next open and sold 5 sessions later.

PASS needs all of: 100+ trades, money made per trade in both halves, and more per trade than the control in both halves.
A pass earns a 3-position portfolio test against NIFTY 50, then paper trading. It is not permission to use money.

Run: `win\dip_rule.ps1`

## Results
1 Jan 2027, owner's PC, 2005 to 2027, 70,003 trades: **FAIL**. Net -0.74% a trade (halves -0.84% / -0.65%), win rate 50.2%.
Control: -0.58% / -0.66%. The dip added nothing over any uptrend day. Do not adjust this rule.
