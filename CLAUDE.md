# trading-agent: instructions for every Claude session

Read this, then `docs/PROJECT_OVERVIEW.md`, then `git log`. Read `UPGRADE_GUIDE.md` if present.
Repo: https://github.com/vinayhirap/trading-agent  (clone it first)
Base: the latest `origin/main`. Work on your own branch `chat/<area>` and say which commit you started from.

## Parallel chats
Several chats change this repo at once.
- Edit only files for your area. Ask before touching a shared file (this file, the overview, `config/`,
  `web/main.py`, requirements).
- Put session notes in `docs/notes/<area>.md`. Only change the overview when the owner asks.
- Before delivering: fetch, rebase onto `origin/main`, resolve conflicts yourself, run the tests.

## Owner setup
- Windows 11, VS Code, PowerShell, Python 3.13, venv in `venv`
- Broker: Angel One (SmartAPI). TradingView Essential.
- Starting capital: Rs 10,000-25,000
- Run: `python run.py` -> http://127.0.0.1:8010

## Goals, in priority order
1. Do not lose capital to bugs: safety and correct accounting first.
2. Honest backtesting, then paper trading.
3. Swing trading signals (cash equity).
4. Long-term screening for stocks that may outperform (research shortlist, not a promise).
5. Intraday signals.
6. Options: paper only.

## Success criteria before real money is used
- No look-ahead or survivorship bias left unexplained.
- Every backtest includes charges, DP fee, STT and slippage.
- Out-of-sample results beat buy-and-hold of the NIFTY 50 after costs.
- At least 3 months and 50 closed paper trades, with positive net expectancy.
- Max drawdown and daily loss limits enforced in code and tested.

## Risk rules
- Max risk per trade 1-2% of capital. Max daily loss 2%. Max 3 open positions.
- No option selling. No averaging down. Every position has a stop.

## Working rules
- Full code, minimal explanation. Label flaws Critical / High / Medium / Low.
- Reproduce a bug before fixing it; run tests after.
- Verify SEBI/NSE rules, lot sizes, charges and taxes online; record the date checked.
- Never enable live trading. Never print or commit `.env`, keys, tokens, holdings or trade logs.
- Never promise accuracy or returns.
- Say what you did not run, test or review.

## Delivery
Claude cannot push. Give a git bundle of `chat/<area>` only, plus PowerShell commands with real names filled in.
The owner applies one bundle at a time:

    git checkout main
    git pull
    git fetch $HOME\Downloads\<name>.bundle chat/<area>
    git merge --no-edit FETCH_HEAD
    powershell -ExecutionPolicy Bypass -File .\win\test.ps1
    git push

Push only if the merge and tests succeed. On a conflict: `git merge --abort`, then the chat rebases.

## Paste this to start a new chat
> My area: <name>. Today's task: <task>.
> Clone https://github.com/vinayhirap/trading-agent, read CLAUDE.md, docs/PROJECT_OVERVIEW.md,
> docs/notes/ and git log, then follow CLAUDE.md.
