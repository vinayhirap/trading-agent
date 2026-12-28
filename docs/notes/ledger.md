# Paper ledger, 28 Dec 2026

## Fixed (High)
The dashboard and the scripts (`today.py --apply-missed`, `protections.py --reviewed`) could overwrite
each other's writes: an older copy saved over a newer trade, losing the trade and its cash. Reproduced
with two copies, then fixed: every read and write of `data/paper_trades.json` takes a lock file
(`paper_trades.json.lock`), and a write re-reads the ledger first if someone else changed it.
This closes the ledger item in `today.md`.

## Not tested
Windows: the lock uses `msvcrt` there, and only the Linux `fcntl` path ran here. `win/test.ps1` runs it.
A copy of the ledger open in Excel or an editor that locks files can still block a save.
