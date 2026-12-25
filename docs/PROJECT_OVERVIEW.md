# Project overview

Last updated: 26 Dec 2026. Based on `safety-fixes` at 35b07b2.

## What it is
A local FastAPI dashboard for NSE/MCX (plus crypto): live prices, rule and ML signals,
scanner, backtest, paper trading, option chain and OI, FII/DII, news, alerts.

| Path | Contents |
|---|---|
| `run.py`, `web/main.py`, `web/templates/` | Server, API routes, pages |
| `config/settings.py` | Capital, risk limits, keys (loaded from `.env`) |
| `src/data`, `src/streaming` | Angel One, yfinance, CoinSwitch adapters and tickers |
| `src/features`, `src/prediction`, `models/` | Indicators, ensemble models, tuning |
| `src/analysis` | Regime, OI, FII/DII, multi-agent advisor |
| `src/backtesting`, `src/execution`, `src/risk` | Backtest, paper broker, risk |
| `src/brokers` | Live order code (must stay disabled) |
| `src/fotrading` | Option chain and F&O models |
| `extensions/tradingview-watcher` | Browser extension |

## Past
- Started as a Streamlit app; rebuilt on FastAPI.
- Phases 1-5 added training pipelines, more pages and a live trade mode.
- Last commit on `main` fixed six runtime bugs.

## Current state
`safety-fixes` is the working branch. `main` is older and lacks the safety work.

Checked 26 Dec 2026 (Linux, Python 3.12): safety, execution and features tests, 30 passed.

Fixed on this branch: live orders unwired from the dashboard, server bound to 127.0.0.1 with
host and origin checks, paper orders pass a risk guard, shared cost model (`src/risk/costs.py`),
long-only backtest with next-open entry and gap-aware stops, index lot sizes updated.

### Open flaws
| Severity | Flaw | How known |
|---|---|---|
| Critical | `main`, the default branch, still tracks personal holdings; git history keeps them too | verified |
| High | NSP page is not wired: `web/main.py` has no `/nsp` or `/api/nsp/*` routes | code |
| High | `apscheduler` missing from `requirements-core.txt`, so `python run_nsp.py` stops | code |
| High | NSP runs 10 s after each 5-min mark and reads the last bar, likely still forming | code, not tested on live data |
| High | `src/prediction/model.py` is missing; old risk engine and three test files cannot import | verified on main, noted in UPGRADE_GUIDE |
| Medium | Backtest signal-flip exit fills at the close that produced the signal | code |
| Medium | Backtest tests a hand-written rule, not the ML model or NSP | UPGRADE_GUIDE |
| Medium | Stock lot sizes unverified; MCX signals use US dollar futures | code, UPGRADE_GUIDE |

Not reviewed: NSP scoring logic, screener, news, FII/DII, options OI, AI engine. `.ps1` scripts not run.

## Market facts (checked 26 Dec 2026, secondary sources; confirm with NSE and Angel One)
- Lots: NIFTY 65, BANKNIFTY 30, FINNIFTY 60, MIDCPNIFTY 120, SENSEX 20.
- STT: delivery 0.1% buy and sell; intraday 0.025% sell; futures 0.05% sell; options 0.15% of premium on sell.
- Angel One: equity brokerage lower of Rs 20 or 0.1% (min Rs 5); F&O Rs 20 per order; DP Rs 20 + GST per delivery sell.
- API orders need a whitelisted static IP (from 1 April 2026).
- TradingView Essential: webhooks included, 20 technical alerts, alerts expire after 2 months, 2FA needed.

## What the capital allows
- A Rs 10,000 delivery round trip costs about Rs 69 (0.7%). Prefer few, longer swing trades.
- One NIFTY option at Rs 100 premium costs Rs 6,500. A full loss breaks the 2% risk rule many times over.
- Intraday costs and noise make it the lowest priority.

## Next
1. Point `main` at `safety-fixes`; decide on repo privacy and history cleanup.
2. NSP: closed bars only, add `apscheduler`, wire or remove the page.
3. Backtest NSP itself with full costs, next-bar fills, walk-forward, against NIFTY 50.
4. Swing scanner: liquidity, trend and relative strength, ATR stop, size in rupees.
5. Long-term screen (extend `scripts/screener.py`): growth, ROCE, debt, cash flow, pledge, valuation.
6. Paper-trade journal with expectancy and drawdown.
7. TradingView alerts to a narrow, authenticated webhook.

## Future ideas
Study, do not copy blindly, and check licences: freqtrade (strategy and backtest hygiene),
vectorbt (fast research), Microsoft Qlib (ML research pipeline), OpenAlgo (Indian broker API layer).
