# Project overview

Last updated: 26 Dec 2026.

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
Checked 26 Dec 2026 (Linux, Python 3.12): `pytest tests` gives 61 passed, 6 skipped (network tests;
`RUN_NETWORK_TESTS=1` runs them). Dashboard, trade, NSP and backtest pages load.

Fixed earlier: live orders disabled, local-only server, risk guard, paper auto-exit, next-open entries,
costs, closed candles only, NSP cooldown, Angel One candle timezone, paper-only trade page.

Fixed 26 Dec: 2025/2026 holidays corrected and 2027 added; MCX no longer tradeable on holiday mornings;
expiry moves off holidays; stock and SENSEX lot sizes (January 2027 series); signal-flip and end-of-test
exits fill with slippage (flip at next open); NSP no longer silent on zero-volume candles; NSP backtest
added; dead old risk engine and trading loop removed; `pipeline_out.txt` untracked.

UI pass 26 Dec (tests: 68 passed, 6 skipped; Chromium on synthetic data, no live feed):
fixed stale prices shown as live; open paper positions never marked to market; Portfolio page
(undefined entry, NaN P&L, no closed trades, losses without minus sign); Backtest results never
rendering and describing a method the engine does not use; NSE expiry shown as last Thursday;
FII/DII wrong key on dashboard and AI page; unsupported accuracy claims; no-data shown as HOLD 50%.
Added a header risk strip and `/api/risk`. Closed trades are journalled from this change onwards. NSP page now shows its failed backtest.

Paper auto-exit works only while the dashboard runs, in NSE hours, for rupee-priced streamed symbols.

### NSP backtest, run by owner 26 Dec 2026
NIFTY50 5-minute, Angel One, 26 Dec 2025 to 24 Dec 2026, Rs 25,000, ETF-scale, 0.05% slippage.
572 trades, win rate 11.7% after costs, expectancy -Rs 36.62, net -Rs 20,949 (charges Rs 17,712),
return and max drawdown 83.8%, buy-and-hold -3.76%, every month negative. FAILED.
Do not tune settings on this same year and call it a pass.

### Open flaws
| Severity | Flaw |
|---|---|
| High | NSP failed its backtest (below): do not trade its signals |
| High | Git history holds holdings until the owner runs `docs/HISTORY_PURGE.md` |
| Medium | MCX signals and backtests use US dollar futures, not MCX rupee prices |
| Medium | System Health page reports 100% and lists files that do not exist; Status page shows hard-coded "Running" |
| Medium | Crude page contract details and Events page RBI dates / calendar text are hard-coded and unverified |
| Medium | 3 positions at 2% each is 6% open risk; `MAX_PORTFOLIO_RISK` (5%) is not enforced by the order guard |
| Medium | Daily loss limit counts realised losses only |
| Medium | Market hours assume 15:30 close; check current closing-auction and F&O timings |
| Low | MCX 2027 sessions and lot sizes come from secondary sources; Muhurat sessions not modelled |

Not tested: live Angel One login or data, Telegram delivery, `.ps1` scripts, Windows, network tests.
Not reviewed: NSP scoring logic, news, FII/DII, options OI, AI engine.

## Market facts (checked 26 Dec 2026, secondary sources; confirm with NSE and Angel One)
- Lots: NIFTY 65, BANKNIFTY 30, FINNIFTY 60, MIDCPNIFTY 120, SENSEX 25 from January 2027 series (20 before).
- STT: delivery 0.1% buy and sell; intraday 0.025% sell; futures 0.05% sell; options 0.15% of premium on sell.
- Angel One: equity brokerage lower of Rs 20 or 0.1% (min Rs 5); F&O Rs 20 per order; DP Rs 20 + GST per delivery sell.
- API orders need a whitelisted static IP (from 1 April 2026).
- TradingView Essential: webhooks included, 20 technical alerts, alerts expire after 2 months, 2FA needed.

## What the capital allows
- A Rs 10,000 delivery round trip costs about Rs 69 (0.7%). Prefer few, longer swing trades.
- One NIFTY option at Rs 100 premium costs Rs 6,500. A full loss breaks the 2% risk rule many times over.
- Intraday costs and noise make it the lowest priority.

## Next
1. Keep NSP alerts off. Make the repo private, settle `data/learning_v2.json`, run the history purge.
   UI: rebuild System Health and Status from real checks; review Charts, Options OI, Regime, NSP pages with live data.
2. Swing scanner: liquidity, trend and relative strength, ATR stop, size in rupees.
3. Long-term screen (extend `scripts/screener.py`): growth, ROCE, debt, cash flow, pledge, valuation.
4. Paper-trade journal with expectancy and drawdown.
5. MCX prices from Angel One MCX contracts.
6. TradingView alerts to a narrow, authenticated webhook.

## Future ideas
Study, do not copy blindly, and check licences: freqtrade (strategy and backtest hygiene),
vectorbt (fast research), Microsoft Qlib (ML research pipeline), OpenAlgo (Indian broker API layer).
