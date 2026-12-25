# Upgrade guide (Windows 11, VS Code)

All commands are for the VS Code terminal (PowerShell), from:

    cd D:\Project\trading-agent\trading-agent

## Daily commands

| Job | Command |
|---|---|
| Install packages (once) | `powershell -ExecutionPolicy Bypass -File .\win\setup.ps1` |
| Run tests | `powershell -ExecutionPolicy Bypass -File .\win\test.ps1` |
| Test the model honestly | `powershell -ExecutionPolicy Bypass -File .\win\train.ps1 --trade-value 8000` |
| Start the dashboard | `powershell -ExecutionPolicy Bypass -File .\win\run.ps1` |
| Size a share trade | `powershell -ExecutionPolicy Bypass -File .\win\plan.ps1 --capital 25000 --entry 250 --stop 238` |
| Size an option trade | `powershell -ExecutionPolicy Bypass -File .\win\plan.ps1 --capital 25000 --entry 100 --stop 70 --product options --lot 65` |
| Long-term shortlist | `powershell -ExecutionPolicy Bypass -File .\win\screen.ps1` |
| Reset paper account | `powershell -ExecutionPolicy Bypass -File .\win\reset_paper.ps1` |

Put your capital in `.env`: `INITIAL_CAPITAL=25000`, then reset the paper account.

## Rules before real money
1. Live orders are disabled in the app. Place real orders yourself in Angel One, with a stop-loss order (GTT for delivery).
2. ML signals appear only if `train.ps1` prints PASSED. FAILED is a normal, useful answer.
3. After a pass, paper trade for 2 to 3 months (at least 30 closed trades) and compare with the report.
4. A pass is still optimistic: the stock list is today's large caps (survivorship bias), and
   re-running with different settings until it passes makes the result meaningless.
5. No option buying at this capital: one Nifty lot breaks a 2% risk limit in the example above.

## Still open
- Live trading: needs exchange-side stop orders, order-status reconciliation, `-EQ` trading symbols,
  a static IP registered with Angel One (required for API orders since April 2026), tested on 1 share.
- `src/prediction/model.py` is missing from the repo, so `src/risk/engine.py`, `trading_loop.py`
  and three old test files cannot import.
- `run_pipeline_v3.py` is superseded; the dashboard ignores models it produces.
- The Backtest page tests a hand-written rule, not the ML model.
- Market hours, holidays and contract expiry dates need checking against current exchange circulars
  (derivatives now trade past 15:30).
- Gold, silver and crude signals use US dollar futures, not MCX prices.
- Stock option lot sizes, synthetic option premiums, and the news / FII-DII / options-OI modules are unaudited.
- TradingView Essential includes webhooks. Receiving them needs a public HTTPS endpoint; do not
  expose this dashboard. Consider OpenAlgo (github.com/marketcalls/openalgo) for that and for execution.
