# Signals session notes

Branch `chat/signals`. 26 Dec 2026.

## Done
- `scripts/swing.py`: fixed swing rule, 3-position backtest with charges and slippage against
  NIFTY 50 in two halves, then today's candidates. Candidates are watch-only unless it passes.
- `scripts/review_portfolio.py`: imports a holdings CSV and prints an action per share.
- `data/groww_portfolio.json` and the new reports are now in `.gitignore`.

## Open
| Severity | Flaw |
|---|---|
| High | No result on real data yet: accuracy of the swing rule is unknown |
| High | Universe is today's large caps (survivorship bias) |
| Medium | Benchmark is the NIFTY 50 price index, not total return |
| Medium | Holdings review rules are not backtested; fundamentals come from Yahoo and are unverified |
| Medium | Not on the dashboard (needs `web/main.py`, a shared file) |

## Not tested
Real market data, Yahoo fundamentals, a real Groww export, Windows, the `.ps1` files.
