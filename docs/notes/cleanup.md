# Session notes: cleanup

Branch `chat/cleanup`, from `origin/main` at 654d652. 26 Dec 2026.

## Removed
- One-off patch, debug and old pipeline scripts; `.bak` files; stale overview copy.
- Modules nothing imports, including the old live-order code in `src/brokers/`.
- Streamlit page functions, unused imports, unused model files. All recoverable from git history.

## Checked
Linux, Python 3.12, network blocked for page checks: all modules import, page status codes unchanged,
`pytest tests` 70 passed, 6 skipped. Windows and live feeds not tested.

## Second pass (owner approved editing `web/main.py`), from 070d769
- System Health: removed entries for files that do not exist and the Alpha Vantage card (page template too).
- Removed unused imports in `web/main.py`.

## Left for the owner (shared files)
- `docs/PROJECT_OVERVIEW.md` still lists `src/brokers`.
- `config/settings.py` still has the unused `ALPHA_VANTAGE_KEY`.

## Not removed
`run_backtest.py`, `run_nsp.py` (manual tools), unused functions inside live modules, unused local variables.
