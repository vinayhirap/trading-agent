# Session notes: robust

Branch `chat/robust`, from `origin/main` at 2c35447. 26 Dec 2026. Linux, Python 3.13.

## Run
    .\win\nse_sync.ps1
    .\win\nse_universe.ps1
    .\win\baselines.ps1
    .\win\today.ps1        # page: http://127.0.0.1:8010/static/today/index.html

## Added
- Entry blocks in the paper broker (`src/risk/protections.py`): 10% realised drawdown lock, 5-day cooldown
  after a loss on a share, pause after 3 losses in a row. These limits are choices, not tested optima.
- `today.py` reports stops and targets hit while the dashboard was closed; `--apply-missed` books them.
- Baseline rules (momentum, breakout, 200-day) on the point-in-time universe, against NIFTY 50 with
  dividends, with neighbouring settings, rank IC and a log of every setting tried (`data/research/`).
- Today page: trend, candidates only from a passed rule, positions, journal, readiness checklist.

## Fixed
| Severity | Flaw |
|---|---|
| High | An interrupted save left the paper ledger unreadable (reproduced) |
| High | Model gate ignored NIFTY 50 (change list 3) |
| Medium | Model test used a daily top 10% rank, live used a threshold (change list 4). Rerun `win\train.ps1` |

## Open
| Severity | Flaw |
|---|---|
| High | Owner's real run (26 Dec, 495 shares): all three rules FAILED. Do not trade them |
| High | At Rs 10,000 capital and 1% risk (Rs 100 a trade), fixed charges take a large share of each trade's risk |
| Medium | The store has 817 unexplained price jumps (`data/nse/quality.csv`); baseline results may include some |
| Medium | A previously saved model stays in use until `train.ps1` is run again |
| Medium | Dividends and rights not adjusted; a share that stops trading is sold 20% below its last price (assumption) |
| Medium | The drawdown lock counts realised results only and is not simulated in the backtest |
| Medium | Missed-exit check uses Yahoo daily candles; entry day is not checked |
| Low | `RiskHandler.on_signal` in `event_bus.py` treats every decision as approved (not this area) |
| Low | No menu link to the Today page (`web/templates/base.html`) |

## Not done
- TradingView webhook (change list 10): needs `web/main.py` and a public tunnel to a localhost app.
- Angel One history in `DataManager`: needs the owner's comparison run first.

## Not tested
Real NSE, Yahoo or Angel One data, Windows, the `.ps1` files, the page in a real browser.
