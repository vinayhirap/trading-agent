# Status page (chat/status), 2027-01-02

## Fixed
- High: EURUSD and GBPUSD were rounded to 2 decimals by the server (1.0642 shown as 1.0600). Reproduced; now 4.
- High: nothing showed whether the paper stop-loss watcher, Angel One feed or background jobs were running.
- High: all prices showed a green age with no source, so a delayed Yahoo price looked like a live one.
- Medium: built-in fallback MCX/currency contract numbers were not reported.
- Medium: Angel One showed "Saved" with only the API key; all four values are now required.
- Medium: ledger, alert database and saved JSON files were not checked.
- Medium: the page used /api/system-health, an async route that imports ML libraries on the event loop.
- Low: 50-row table beside an empty column; symbols that never arrived were not listed.

## Shared file
- web/main.py: includes web/status.py, paper_exit_loop heartbeat, price rounding and `source`.

## Open
- Not tested on Windows or with a live Angel One session, MCX contracts or Telegram.
- A thread that is alive but stuck still shows as Running (only the paper watcher has a heartbeat).
- Model age uses the file date, which a fresh checkout resets.
- /api/system-health is unchanged and no longer used by this page.

## Borrowed ideas
- freqtrade: report when the main loop last ran, not just that the server answers.
- OpenAlgo: show broker session and feed health next to each other.

## After the first run on the owner's PC
- High: ALUMINIUM never resolved to a current contract ("ALUMINIUM" contains "MINI", an exclusion).
  Fixed in src/streaming/mcx_token_manager.py (outside this area); /kg label added in price_store.py.
- Low: five model warnings are now one row; the price list stays in view while scrolling.
- Open (Low): currency futures still show a green age after CDS has closed.
