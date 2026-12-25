# Session notes: cleanup

Branch `chat/cleanup`, from `origin/main` at 654d652. 26 Dec 2026.

## Removed
- One-off patch, debug and old pipeline scripts; `.bak` files; stale overview copy.
- Modules nothing imports, including the old live-order code in `src/brokers/`.
- Streamlit page functions, unused imports, unused model files. All recoverable from git history.

## Checked
Linux, Python 3.12, network blocked for page checks: all modules import, page status codes unchanged,
`pytest tests` 70 passed, 6 skipped. Windows and live feeds not tested.

## Left for the owner (shared files)
- `web/main.py`: System Health still lists `src/brokers/angel_one_live.py` and other files that do not
  exist, and has unused imports.
- `docs/PROJECT_OVERVIEW.md` still lists `src/brokers`.

## Not removed
`run_backtest.py`, `run_nsp.py` (manual tools), unused functions inside live modules, unused local variables.
