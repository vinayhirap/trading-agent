# Saved-reels backlog: what to change in the tool

Source: owner's PDF "Trading Saves" (170 pages, 152 items, dated 28 Dec 2026; not committed, repo is public).
Written 28 Dec 2026 on `chat/saves` from `origin/main` d6d52e5. Item numbers below are the PDF's numbers.

## Start prompt for the next chat
> My area: <area from the task>. Today's task: <task id> from docs/notes/saves.md.
> Clone https://github.com/vinayhirap/trading-agent, read CLAUDE.md, docs/PROJECT_OVERVIEW.md, docs/notes/ and git log,
> then follow CLAUDE.md. Do only that task.

## Read first
- No item in the PDF has a verified track record. Each one is a hypothesis, not a signal.
- NSP, the swing rule, momentum, factor rules, ML ranks and astrology have already failed here. Expect the same.
- The reel summaries leave rules loose. Definitions marked (ours) were chosen for testing, not taken from the reel.

## Rules for every test
1. Commit the rule, its settings and the pass condition BEFORE the first run (as in `docs/notes/astro_prereg.md`).
2. Decide on closed candles, fill at the next open, include `src/risk/costs.py` charges and slippage.
   If stop and target are in the same bar, assume the stop.
3. Pass = positive net expectancy in BOTH halves, at least 100 trades, beats NIFTY 50 TRI (CLAUDE.md), and survives
   neighbouring settings.
4. Count every variant tried. With this many rules, some will pass by luck: a pass only earns a forward paper test.
5. A failed rule is recorded as failed. No tuning on the same data.
6. Show nothing as BUY or SELL unless it passed. No option selling. Options stay paper only.

## Order
| Task | Severity | Area branch | What |
|---|---|---|---|
| T1 | High | chat/oi | Fix max pain (bug) and untested OI wording |
| T2 | High | chat/oi | Log the option chain daily, so OI rules can ever be tested |
| T3 | Medium | chat/rules | Intraday rule lab |
| T4 | Medium | chat/rules | Two daily swing rules |
| T5 | Medium | chat/ledger | Journal: setup, plan, discipline |
| T6 | Medium | chat/today | Market context panel |
| T7 | Low | chat/research-ui | Long-term screen additions |
| T8 | Low | chat/portfolio | LTCG reminder |
| T9 | Low | chat/integrations | Forward-test named indicators; IPO checklist |

T2 comes early because its data cannot be downloaded later. Ask before touching `web/main.py`, `config/`,
requirements or CLAUDE.md.

## T1. Max pain is wrong (High)
`src/analysis/options_oi.py`: `max_pain` and `max_pain_simple` count the distance of out-of-the-money options
instead of what in-the-money options pay out. `max_pain_simple` feeds the page and its reasoning text.

Reproduced 28 Dec: call OI 100 at strike 90, put OI 1000 at strike 120, strikes 90/100/110/120.
The code returns **90**; the correct answer is **120** (payouts 30000, 21000, 12000, 3000).

- Correct payout at settlement S: `sum(call_oi * max(0, S - K) + put_oi * max(0, K - S))`; pick the S with the minimum.
- Keep one function. Add a test with the case above.
- Remove "price may drift toward max pain" and the STRONG BULLISH/BEARISH labels, or mark them untested.
- The `pcr` docstring says high PCR is bearish; the module header and analyzer say the opposite. Make them agree.
- Done when: the test fails before the fix, passes after, and the page text claims no tested direction.

Also show on the options pages (item 84): SEBI's FY26 figure that about 90% of option buyers lost money
(source in "Links and resources checked").

## T2. Option-chain logger (items 11, 31, 45, 47, 58, 75)
- Save NIFTY and BANKNIFTY chains (strike, OI, change, LTP, IV, spot, expiry, time) at 09:30, 12:00, 15:00 into
  `data/options/` (git-ignored). Use the existing fetch; record the source; a failed fetch is logged, never filled in.
- Add a weekday task in `win/`. First check the fetch works on the owner's PC: it was not run here.
- Pre-register these, then score after 60 logged sessions, from the reading price to that day's close,
  against "always up":
  - 31: five strikes each side; call OI > put OI = down, else up (ours: 09:30 reading; skip expiry days).
  - 45: same, five strikes either side of ATM, ATM included.
  - 58: strikes above spot only, next expiry.
  - 47/75: how often price closes beyond the max call OI or max put OI strike.
- Item 11 (straddle range): log how often the close stays inside spot +/- ATM straddle. Never suggest selling.
- 60 sessions is a first look, not proof.

## T3. Intraday rule lab
One runner that takes a signal function and reuses `src/backtesting/nsp_backtest.py` (`simulate`), printing each
rule's trades, expectancy, profit factor, drawdown and both halves.

Data: NIFTY 5-minute from Angel One, as much history as it serves (check how far). The NIFTY index has no volume,
so VWAP and volume rules need NIFTY futures or NIFTYBEES candles. Square off 15:15.

| Id | Items | Rule to pre-register |
|---|---|---|
| R1 | 18 | First 5-min candle 09:15-09:20. Close above high = long, below low = short. Stop other end, target entry +/- range. One trade a day. |
| R2 | 2 | F&O shares: 09:15 candle body >= 60% of its range (ours), 09:20 range smaller, both above prior day high; buy break of 09:20 high; stop 0.7%; exit 5 EMA close or 15:15. Needs stock 5-min data. |
| R3 | 39, 38, 23 | Previous day high/low. Sweep = trade beyond and close back inside. Enter next open against the sweep; stop beyond the wick; target the other level. |
| R4 | 21 | Close at/below lower BB(20,2), Stochastic %K crosses %D under 20; stop signal low (ours); target upper band. |
| R5 | 25 | RSI(14, ours) crosses above 55 = long, below 45 = short; exit on the opposite cross. |
| R6 | 34 | 15-min: RSI <= 30 within 0.25% of prior day low = long (ours); mirror at high; 1:2. |
| R7 | 40 | Expiry day after 12:00: failed break of the morning high/low; target the other side. Too few days: report only. |
| R8 | 8, 41 | 15-min sweep, then break of the last 5-bar swing (ours), then fair value gap retest; stop beyond sweep; 1:3. |

Separate statistic, not a trade (22): when the first 5-min and 15-min candles agree, how often does the close
beyond the **09:30 price** go that way? The reel's 65.7% appears to measure the day including those first
15 minutes, which would flatter it.

Items 3 and 10 (opening-range sweep), 7, 9, 46, 49, 54 (breaker/FVG variants) and 53 (shooting star) are variants.
Add one only after R3 or R8 shows something.

## T4. Daily swing rules on the point-in-time universe
Use the existing NSE store and `src/research/`, delisted shares included.
- S1 (item 4): day up and gapped up more than 5%; within 10 sessions (ours) a green candle at the 9 or 15 EMA;
  buy next open; stop under the pullback low; exit on a close under the 9 EMA.
- S2 (items 24, 92, 131): close above the 20-day high (ours) with delivery % >= 50. Compare with the same breakout
  without the delivery filter. Delivery % is only in the history snapshot (see `src/ml/delivery.py`).
- Item 12 (12-1 momentum) is already tested and failed. Do not rerun it.

## T5. Journal (items 41, 83, 85, 103, 137)
`closed_trades` stores only `exit_reason`. Add to the paper ticket: setup tag, planned stop and target, one-line
reason, and at exit "followed the plan: yes/no" plus a note. Show expectancy by setup tag and for followed vs
broken plans. Old ledger entries must still load. Journal files stay out of git.

## T6. Market context on the Today page (items 56, 61, 71, 72, 79, 84, 129, 131)
- Show, each with source and time: India VIX, one-day expected move `spot * VIX / 100 / sqrt(252)`,
  advances vs declines, sector moves, latest FII/DII (page exists).
- Display only. No VIX 14 or 15 threshold (the reels disagree and neither was tested).
- Log the 09:30 breadth reading; score it after 60 sessions.
- Overnight US markets were already tested: they predict the gap, which cash equity cannot trade.

## T7. Long-term screen (items 5, 6, 102, 109)
- Add columns, not points: market cap / operating cash flow, interest cover, 3-year revenue and profit growth.
  Skip lenders for cash flow and debt. Missing data shows as missing.
- Promoter holding and pledge: manual field unless a reliable source is found.
- Do not hard-code "30-35x cash flow = fair value" (item 5 gives no basis).
- Save each shortlist with its date and prices, so the screen can be judged later.

## T8. LTCG reminder (item 48)
Checked 28 Dec 2026 (secondary sources): listed equity held over 12 months is taxed 12.5% above Rs 1.25 lakh a year;
12 months or less, 20%. Cess extra.
- On holdings, from January to 31 March, show unrealised long-term gain and the unused allowance. Needs buy dates:
  check the Groww data has them; if not, ask the owner for a file.
- Warn: shares sold and rebought the same day in one account are usually netted as an intraday trade, so rebuy on a
  later day. Include charges. Confirm with a CA.

## T9. No new signal code
- Named indicators (17, 19, 33, 36, 37, 69, 73, 95, 97, 122 and similar): use the existing TradingView bridge
  (`docs/notes/integrations.md`), one strategy tag each, alerts on bar close, with a stop. Essential has 20 alerts.
  Check repainting first: compare live alerts with the chart a day later. Do not paste unknown Pine code unread.
- IPO checklist (82, 109, 141, 144): fresh issue vs OFS, P/E vs peers, QIB and retail split, first 10 risk factors,
  limit orders in the listing pre-open. No grey-market premium: SEBI PR 75/2026 of 23 Nov 2026 advises
  intermediaries to stop publishing it (checked 28 Dec, secondary sources).

## Market facts and PDF errors
- From 7 Dec 2026: cash continuous trading to 15:30, closing auction 15:30-15:40, most derivatives to 15:45,
  expiring index contracts to 15:30 (secondary sources, checked 28 Dec). The tool's 15:30 cash close is right.
- From 3 Aug to 4 Dec 2026, continuous trading in F&O shares ended at 15:15. Allow for this in stock intraday history.
- Item 66's futures-based closing-price trick was posted under the older timings and is unverified: ignore it.
- Item 141 prints the SEBI release as 75/2025; it is 75/2026.
- The PDF says 36 of items 1-39 are intraday; items 4, 5, 6, 12 and 24 are not.

## Owner safety (no code)
- Never give broker login, API keys or TOTP to the bots and services in items 86, 101, 105, 119, 123, 124, 130.
  Item 123 is reported as a likely scam.
- Check the RBI Alert List before any forex or gold-CFD platform (145). Items pointing to offshore brokers or prop
  firms (78, 130, 137) should be left alone.
- XAUUSD rules (17, 20, 27, 28, 32) are not testable for trading here until MCX rupee candles exist.

## Every item
Codes: T1-T9 task above; TERM = definition used inside a rule; REF = reading or tool, no change;
HAVE = already in the tool; PARK = needs data or a venue we lack; NO = do not build; NA = not trading.

| # | Idea | Where |
|---|---|---|
| 1 | Option BTST on +50% premium move | PARK: no option price history; forward paper only |
| 2 | 9:25 equity breakout, 5 EMA trail | T3 R2 |
| 3 | Opening range wick candle | T3 variant |
| 4 | Gap-up pullback swing | T4 S1 |
| 5 | Price to cash flow valuation | T7 |
| 6 | Four fundamental checks | T7 |
| 7 | Five ICT entry models | T3 variant |
| 8 | Sweep plus inside bar | T3 R8 |
| 9 | Sweep, shift, breaker entry | T3 variant |
| 10 | Consolidation and sweep trap | T3 variant |
| 11 | Straddle range for option writing | T2 log only; NO selling |
| 12 | 12-1 momentum | HAVE: tested, failed |
| 13 | Single option trade with paid tool | NO |
| 14 | Demand zone scalp | TERM |
| 15 | Put-call parity "no loss" | NO: needs short stock, costs, three legs |
| 16 | Volume profile POC pullback | PARK: needs volume-at-price |
| 17 | Gold retest indicator | T9; PARK for gold |
| 18 | First 5-minute breakout | T3 R1 |
| 19 | Two Flux indicators on crypto | T9 |
| 20 | Gold with dollar index | PARK |
| 21 | Bollinger plus Stochastic | T3 R4 |
| 22 | First candles predict close | T3 statistic |
| 23 | Previous day high, low, midpoint | T3 R3 |
| 24 | Delivery % plus breakout | T4 S2 |
| 25 | RSI 55/45 | T3 R5 |
| 26 | VWAP plus RSI option buying | PARK: no option price history |
| 27 | Gold three candles | PARK |
| 28 | Gold three candles, 1 minute | PARK (same as 27) |
| 29 | Fibonacci 0.618-0.79 plus gap | TERM |
| 30 | Fibonacci 0.5-0.618 | TERM (conflicts with 29) |
| 31 | Call vs put OI direction | T2 |
| 32 | Gold morning volume profile | PARK |
| 33 | Chandelier Exit plus ZLSMA | T9 (real candles, not Heikin Ashi) |
| 34 | RSI at support and resistance | T3 R6 |
| 35 | Scrape OI into auto-trading | T2 for logging; NO auto orders |
| 36 | Reversal Map indicator | T9 |
| 37 | SuperBollingerTrend plus MACD | T9 |
| 38 | Daily level wick reversal | T3 R3 |
| 39 | Daily level sweep and gap | T3 R3 |
| 40 | Expiry noon sweep | T3 R7 |
| 41 | Four-check SMC entry | T3 R8 |
| 42 | Trendline stop-hunt trap | TERM |
| 43 | Eight candle patterns at levels | TERM; T3 variant |
| 44 | Premium = intrinsic + time value | REF |
| 45 | OI direction, five strikes | T2 |
| 46 | Three kinds of fair value gap | TERM |
| 47 | Option chain basics, PCR | HAVE page; T1, T2 |
| 48 | LTCG harvesting | T8 |
| 49 | Breaker block plus gap | TERM; T3 variant |
| 50 | Four SMC concepts | TERM |
| 51 | Reversal candle patterns | TERM |
| 52 | More reversal patterns | TERM |
| 53 | Shooting star entry | T3 variant |
| 54 | Gap midpoint hold or fail | T3 variant |
| 55 | SMC concepts in Hindi | TERM (same as 50) |
| 56 | Rule of 16 expected move | T6 |
| 57 | Prior day volume profile | PARK |
| 58 | OI direction above spot | T2 |
| 59 | Higher and lower timeframe pairing | TERM in R8 |
| 60 | Structure: HH, HL, BOS, CHoCH | TERM |
| 61 | Pre-market checklist | T6 |
| 62 | SMC zone plus volume profile | PARK |
| 63 | Fibonacci "90% accuracy" | NO claim; TERM only |
| 64 | Option expected move tool | HAVE: ATM straddle move |
| 65 | Five SMC concepts | TERM (same as 50) |
| 66 | Closing price from futures | NO: unverified, old timings |
| 67 | Pivots, prior day high/low | TERM; show levels in T6 only if asked |
| 68 | Auto support/resistance indicator | T9 |
| 69 | "Unlimited money" probability indicator | NO; T9 only to disprove |
| 70 | DM script with entry and stop | NO: unknown code |
| 71 | Pre-market check and candles | T6 |
| 72 | Advance/decline filter | T6 |
| 73 | Inversion gap indicator pair | T9 |
| 74 | Gold previous day POC | PARK |
| 75 | Large OI strikes | T2 |
| 76 | LuxAlgo SMC settings | REF |
| 77 | Volume profile shapes | PARK |
| 78 | RSI divergence, prop offer | TERM; NO prop firm |
| 79 | Breadth and index movers | T6 |
| 80 | Gold weekday habits | PARK |
| 81 | Forex session times in IST | REF |
| 82 | IPO checks after GMP advisory | T9 checklist |
| 83 | Fibonacci is a location | T5 discipline |
| 84 | Institutions and flows | HAVE: FII/DII page |
| 85 | Trading psychology videos | T5 |
| 86 | AI bots for live trading | NO |
| 87 | Confluence screener | REF: 5-of-8 idea, test before use |
| 88 | Heatmap and EMA/VWAP PDF | T6 sector view |
| 89 | Finance certificates | NA |
| 90 | Open-source quant repos | REF: vectorbt later |
| 91 | AI finance project ideas | REF |
| 92 | NSE momentum breakout screen | T4 S2 |
| 93 | Charting alternatives | REF |
| 94 | Shareholder analysis on terminal | T7 manual field |
| 95 | Gold "95%" indicator combo | NO claim; PARK |
| 96 | SMC course | REF |
| 97 | Renko Supertrend results | T9; figures inconsistent |
| 98 | SMC in five weeks | REF |
| 99 | Volume delta | REF (TradingView) |
| 100 | NautilusTrader engine | REF: not needed |
| 101 | AI agent skill pack | NO order access |
| 102 | Balance sheet basics | T7 |
| 103 | Free algo stack and journal | HAVE alerts; T5 |
| 104 | Candlestick cheat sheet | TERM |
| 105 | AI hedge fund repo | NO |
| 106 | Financial website list | REF |
| 107 | Trading films | NA |
| 108 | Gamma explained | REF |
| 109 | Reading a DRHP/RHP | T9 checklist |
| 110 | Free quant tools | REF |
| 111 | Finance series list | NA |
| 112 | Terminal tutorial | REF |
| 113 | News next to chart | HAVE: news page and charts |
| 114 | Economic terms | NA |
| 115 | Investing terms | NA |
| 116 | Terminal explainer | REF |
| 117 | LuxAlgo SMC settings | REF |
| 118 | Sector rotation graph | T6 sector view |
| 119 | AI trading bot blueprint | NO |
| 120 | TradingView webhooks | HAVE: alerts only, no orders |
| 121 | Three liquidity indicators | T9 |
| 122 | Kernel regression indicator | T9; repaint setting off |
| 123 | Deriv bot promotion | NO: likely scam |
| 124 | TradingView to Dhan auto orders | NO |
| 125 | Courses by level | NA |
| 126 | Three research websites | REF |
| 127 | Broker comparison | REF |
| 128 | 39 indicators sheet | REF: names not in PDF |
| 129 | Most active securities | T6 |
| 130 | Free MT5 gold bot | NO |
| 131 | NSE heatmap and delivery | T4 S2, T6 |
| 132 | AI chart analyser | NO |
| 133 | Claude writes Pine in TradingView | REF |
| 134 | Paid buy/sell indicator | NO |
| 135 | Morningstar research | REF |
| 136 | AI copilot analysis | REF |
| 137 | Videos and beginner capital rules | HAVE stops and limits; T5 |
| 138 | Position size calculators | HAVE: risk sizing |
| 139 | Stock research prompts | REF: 3 of 7 prompts missing |
| 140 | 300 business ideas | NA |
| 141 | SEBI GMP advisory | T9 checklist |
| 142 | Personal video | NA |
| 143 | Personal video | NA |
| 144 | IPO pre-open mechanics | T9 checklist; NO Telegram prices |
| 145 | RBI forex alert list | Owner safety |
| 146 | Yen carry trade | REF: dated |
| 147 | 1:13 gold trade showcase | NO |
| 148 | Four-monitor desk | NA |
| 149 | Gold levels for 29 June | NA: expired |
| 150 | Upcoming IPO list | REF: stale |
| 151 | US shares via NSE IX | REF: outside this tool |
| 152 | "Comment your doubt" | NA |

## Links and resources checked, 28 Dec 2026
All 152 clickable links in the PDF are Instagram posts; none could be opened. Sites named in the text were checked by
web search only (the build machine cannot reach them). GitHub repositories were checked directly.

| Items | Finding | Source |
|---|---|---|
| 84 | Newer SEBI study (Aug 2026): 87.7% of individual F&O traders lost in FY26; option buyers, and capital under Rs 1 lakh, about 90%. The PDF's 91% is FY25. | https://www.sebi.gov.in/sebi_data/attachdocs/aug-2026/1787233601328.pdf |
| 123, 130, 138, 145 | Press reports of the RBI Alert List include MetaTrader 4 and 5, FXTM and Vantage; an earlier version lists Exness. Check the current list on rbi.org.in. | gulfnews.com, rbi.org.in |
| 123 | traderscheme.com: ScamAdviser trust score 0; other scanners say suspicious. | scamadviser.com |
| 64 | ROE IQ is paid (Rs 1,999 a month listed). TradingView has an "Options expected move" indicator; check the plan and NSE support. | roeiq.com, tradingview.com |
| 132 | Chartonix AI is paid after 3 free uploads; plans from Rs 899 a month. Calls itself educational. | chartonixai.com |
| 69 | "Breakout Probability (Expo)" is credited to Zeiierman, not LuxAlgo as the PDF says. | tradingview.com/script/OogbBAqF |
| 88 | TopStockResearch exists, with free and paid plans. | topstockresearch.com |
| 151 | NSE IX Global Access is live for US shares under RBI's LRS. | NSE IX reports |
| 90, 100, 110 | vectorbt: Commons Clause. NautilusTrader: LGPL-3.0. Fincept Terminal: AGPL-3.0 (copy ideas only). backtrader: last commit April 2023. ccxt: MIT. OpenBB: Apache-2.0 (per its licence file header). | github.com |

Not confirmed: swingsetupai.com (4), vembit.com (86), order-block.com (13), sidetick.in (124), harlantrades.com (74),
the chart sites in item 93, the indicator internals and repainting, the "AI Fund" (105) and "Trader Skill" (101) repos.

## Not done
No rule was tested and no code changed. Reels, videos, PDFs behind comment keywords, Telegram and DM material were not seen.
