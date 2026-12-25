# Research and change list

Checked 26 Dec 2026. Stars come from the GitHub API on that day. Licences and features come from
repo pages, search results and general knowledge; none of these projects was installed or run.

## Findings in this repo

| Severity | Finding | Evidence |
|---|---|---|
| High | Training, backtest and alerts read history from Yahoo only. Angel One candles are not used by `DataManager` | `src/data/manager.py` |
| High | The model gate compares with "buy every day", not NIFTY 50 buy-and-hold, which your success rules require | `src/research/validation.py` `judge` |
| High | The universe is 25 of today's large caps (survivorship bias) | `run_pipeline_v3.py` |
| Medium | Live BUY threshold is an in-sample quantile; the test used a daily top 10% rank. The live rule is untested | `scripts/train_validated.py` |
| Medium | Short cache returned for long requests (**fixed**, `tests/test_data_cache.py`) | reproduced: asked 2000 days, got 30 |
| Medium | Backtest download fallback tries `SYMBOL-USD`, which can load a different instrument | `src/backtesting/backtest_engine.py` |

## Comparable projects

| Project | Stars | Licence | How it works | Take |
|---|---|---|---|---|
| freqtrade | 58,369 | GPL-3.0 | Crypto bot: strategy class, backtest, dry run | Look-ahead and recursive-indicator checks; protections (cooldown, max drawdown lock) |
| Qlib | 51,440 | MIT | Data store, factor library, models, rolling retrain | Cross-sectional ranking; rank IC as the model score |
| vnpy | 46,872 | MIT | Event engine with broker gateways (China focus) | Little |
| nautilus_trader | 32,824 | LGPL-3.0 | Same event engine for backtest and live | One code path for backtest and paper |
| backtrader | 23,977 | GPL-3.0 | Event backtester; last commit 2023 | Skip |
| Lean | 23,171 | Apache-2.0 | Engine with separate fee, slippage and universe models | Point-in-time universe design |
| hummingbot | 21,887 | Apache-2.0 | Crypto market making | Skip |
| lightweight-charts | 18,500 | Apache-2.0 | Browser candle charts | Use it: chart with entry, stop, target |
| FinRL | 17,394 | MIT | Reinforcement learning | Skip: overfits easily at this scale |
| vectorbt | 10,309 | Commons Clause (check) | Vectorised parameter sweeps | Parameter stability maps |
| backtesting.py | 9,492 | AGPL-3.0 | Small single-symbol backtester | Cross-check your engine |
| jesse | 8,947 | MIT | Crypto strategy framework | Little |
| quantstats | 8,119 | Apache-2.0 | Performance report against a benchmark | Use it |
| PyPortfolioOpt | 6,262 | MIT | Portfolio weights | Later: 3 positions do not need it |
| pandera | 4,575 | MIT | Data schema checks | Use it, or plain asserts |
| OpenAlgo | 3,222 | AGPL-3.0 | One API over many Indian brokers | Study symbol mapping and sandbox mode |
| TradingAgents | 127,361 | Apache-2.0 | LLM agents debate a trade | Not a source of proven accuracy; past-date tests leak through model training |
| pandas_market_calendars | 1,026 | MIT | Exchange holidays | Verify its NSE dates against circulars |
| jugaad-data | 612 | check | NSE bhavcopy and history | Raw daily files |
| PKScreener | 433 | MIT | NSE breakout and consolidation scanner | Scan ideas; test each before trusting |

GPL and AGPL: copy ideas, not code.

Small data projects (under 10 stars, unproven, verify before use):
`ancap97/NSEDATA4ME` (GPL-3.0; says it has delisted stocks, adjustments, delivery, from 2005),
`abhij1306/NSE-noodles` (MIT, method only), `tejhq/tej-bazaar` (MIT),
`BKKB20/nse-index-history` (no licence; past index members).

## Data to add

| Data | Source | Use | Priority |
|---|---|---|---|
| Daily all-stock bhavcopy, including delisted | NSE archives | Honest universe | 1 |
| Splits, bonuses, dividends, symbol changes | NSE corporate actions | Correct returns | 1 |
| NIFTY 50 Total Return Index | NSE Indices | Fair benchmark | 1 |
| Past index members | NSE reconstitution circulars | Survivorship | 2 |
| Delivery % | NSE | Feature to test | 2 |
| Candles and live ticks | Angel One SmartAPI | Intraday and paper fills | 2 |
| Results dates, pledge, shareholding | NSE/BSE filings | Event filter, long-term screen | 3 |
| FII/DII, India VIX, breadth | NSE | Regime filter | 3 |
| News sentiment (finBERT) | RSS, filings | Test last | 4 |

NSE limits redistribution of its data: keep downloads local and out of git.
Angel One candles: forum posts indicate about 30 days per request for 1-minute and 100 for
5-minute, with rate-limit errors reported. Download slowly and cache.

## Paid tools

| Tool | Does well | Listed price (third-party pages, verify) | Gap you can fill |
|---|---|---|---|
| Chartink | Technical scans, alerts | about Rs 780 a month | Show net results of each scan after charges |
| Screener.in | Fundamental queries, 10 years | Rs 4,999 a year | Combine with trend and your risk limits |
| Trendlyne | Scores, backtestable screens | from about Rs 390 a month | Walk-forward, not one full-period test |
| Sensibull | Option chain, strategy builder | paid plans | Skip: options are paper only |
| Streak | No-code backtest and deploy | paid plans | Your costs and fill rules |

You will not match their data coverage. You can beat them for one user: exact charges on your
capital, position size from your risk limit, a journal that compares signals with real outcomes,
and a signal hidden unless it passed a test.

Better dashboard: one "Today" page (market regime, at most 3 candidates with entry, stop,
quantity, loss in rupees), data freshness and source on every number, and each strategy's
out-of-sample record next to its signal.

## Change list, in order

| # | Change | Borrowed from | Done when |
|---|---|---|---|
| 1 | NSE daily store: bhavcopy, corporate actions, quality checks | NSEDATA4ME, NSE-noodles | Splits show no false gaps; sample matches Angel One |
| 2 | Universe by liquidity on each date, delisted included | Lean, nsepit | Universe for 2019 uses only 2019 information |
| 3 | Gate against NIFTY 50 TRI: CAGR, drawdown, after costs, portfolio with 3 positions | quantstats | Matches success rules |
| 4 | Test the same selection rule that runs live | own finding | One function used by both |
| 5 | Automated look-ahead test: truncate data, features must not change | freqtrade | Test in `tests/` |
| 6 | Baselines first: momentum, breakout, 200 DMA filter. ML only if it beats them | Qlib | Comparison table with rank IC |
| 7 | Parameter stability and a count of every trial | vectorbt | Edge survives nearby settings |
| 8 | Portfolio protections: daily loss, drawdown lock, cooldown | freqtrade | Tests |
| 9 | "Today" page, charts, journal | lightweight-charts | Expectancy and drawdown visible |
| 10 | TradingView webhook, alerts only | repo plan | Authenticated; no orders. Needs a public tunnel while the app stays local |

Accuracy: a higher win rate is not the target. Net expectancy out of sample is. No change here
guarantees any return, and the honest result may be "no edge: hold an index fund".

## Rules to watch
Automated API orders need a static IP, and news of an NSE circular dated 20 Nov 2026 says static IP
access is limited to retail investors who write their own algorithms (Angel One news page).
Live orders stay disabled here.
