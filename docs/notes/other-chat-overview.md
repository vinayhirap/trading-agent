# Project overview

Last updated: 26 Dec 2026. Based on `safety-fixes` at 864913f.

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
`main` and `safety-fixes` hold the safety work. Checked 26 Dec 2026 (Linux, Python 3.12):
safety, execution, features and fixes tests, 44 passed. Server, pages and NSP scheduler start.

Fixed: live orders disabled, local-only server, risk guard (including top-ups), paper stop and
target auto-exit, long-only backtest with next-open fills, costs and index lot sizes, NSP page and
API, closed candles only, NSP cooldown, Angel One candle timezone, shared watchlist, paper-only
trade page with real charges.

Paper auto-exit works only while the dashboard runs, in NSE hours, for rupee-priced streamed
symbols (not MCX or crypto). Feed prices can be delayed.

Also 26 Dec: data cache coverage bug fixed; research in `docs/RESEARCH_AND_ROADMAP.md`.

### Open flaws
| Severity | Flaw |
|---|---|
| High | NSP signals have never been backtested: treat as unproven |
| High | Holiday list in `src/utils/market_hours.py` ends at 2026; 2027 dates are needed |
| High | Git history still holds personal holdings |
| High | `src/prediction/model.py` is missing; old risk engine and three test files cannot import |
| Medium | Backtest signal-flip exit fills at the close that produced the signal |
| High | Model history is Yahoo only; model gate does not compare with NIFTY 50; survivorship bias |
| Medium | Live model threshold differs from the tested selection rule |
| Medium | Stock lot sizes unverified; MCX signals use US dollar futures |

Not tested: live Angel One login or data, Telegram delivery, `.ps1` scripts, Windows.
Not reviewed: NSP scoring logic, news, FII/DII, options OI, AI engine.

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
Follow the change list in `docs/RESEARCH_AND_ROADMAP.md`, starting with 1 to 3.
Then: 2027 NSE and MCX holidays, NSP backtest, long-term screen, paper journal.

## Future ideas
Study, do not copy blindly, and check licences: freqtrade (strategy and backtest hygiene),
vectorbt (fast research), Microsoft Qlib (ML research pipeline), OpenAlgo (Indian broker API layer).
