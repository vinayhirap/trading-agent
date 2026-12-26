# Signals session notes

Branch `chat/signals`. 26 Dec 2026.

## Done
- `scripts/swing.py`: fixed swing rule, 3-position backtest with charges and slippage against
  NIFTY 50 in two halves, then today's candidates. Candidates are watch-only unless it passes.
- `scripts/review_portfolio.py`: imports a holdings CSV and prints an action per share.
- `data/groww_portfolio.json` and the new reports are now in `.gitignore`.

First real run (owner, data to 24 Dec 2026): swing rule FAILED. 122 trades, expectancy
Rs -15.74, behind NIFTY in both halves. That run used TCS data for LT (bug below); rerun.

## Groww sync (26 Dec)
`src/portfolio/groww_api.py` reads holdings from the official Trade API (two calls, no orders).
Not tested against a real account. The dashboard shows the last synced file only.

## My holdings page (26 Dec)
`/holdings`: syncs Groww, shows verdict, evidence, chart, results, headlines and a check-again date.
Shared files touched at the owner's request: `web/main.py` (page and router), `base.html` (menu link).

## Open
| Severity | Flaw |
|---|---|
| Critical | Data area: `_resolve_symbol` in `yfinance_adapter.py` substring-matches names (LT.NS gives TCS, ITC.NS gives BTC). Affects dashboard, backtest and training; cached `LT_NS` files are wrong. These scripts bypass it |
| High | The swing rule has no edge on the one real run: do not trade it |
| High | Universe is today's large caps (survivorship bias) |
| Medium | Benchmark is the NIFTY 50 price index, not total return |
| Medium | Holdings review rules are not backtested; fundamentals come from Yahoo and are unverified |
| Medium | Not on the dashboard (needs `web/main.py`, a shared file) |

## Not tested
Real market data, Yahoo fundamentals, a real Groww export, Windows, the `.ps1` files.

## Swing rule on the point-in-time universe (26 Dec)
`win/swing_nse.ps1`: same rule and costs, NSE store with delisted shares, members by month. Shown
with and without ABIRLANUVO, KPIT, IDEA, BCG (corporate actions unconfirmed). Added: exit after 20
sessions without a price. Not yet run on the real store.

## Real result, 27 Dec: swing rule on the universe FAILED
225 trades, expectancy Rs -3; 2.96% then -2.69% a year against NIFTY 14.21% and 8.17%.

## Monthly momentum (pre-registered 27 Dec)
Settings and pass conditions are in `src/strategy/momentum.py` and `swing.judge`, fixed before any
real run. Only the 2% risk version decides. Run `win/momentum_nse.ps1`. Do not tune it afterwards.

## 27 Dec: results on screen, faster refresh
Both tests failed on real data; a notice on the scanner and holdings pages says so (`_tested.html`).
Holdings refresh now downloads 4 shares at a time. `scanner.html` is UI area: one include line added.
