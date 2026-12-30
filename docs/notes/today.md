# Today page (27 Dec 2026, branch chat/today)

`/today` reads `GET /api/today`: the paper ledger now, plus the last scan (`web/static/today/today.json`).
"Scan market" runs `scripts/today.py` (never `--apply-missed`).

## Fixed
| Severity | Flaw |
|---|---|
| High | Positions, journal and suggestions were a saved file: wrong after any trade until a script was run |
| High | Suggestions were sized one by one; together they broke the portfolio risk limit (reproduced) |
| High | An old scan still showed its candidates |
| High | Order ticket kept another share selected with the suggested stop when the share was not in its list |
| Medium | Short history wrote NaN and left the page on "Loading" (reproduced) |
| Medium | A failed scan replaced the good one (reproduced) |
| Medium | Header said the daily loss was "used up" when a price was only missing (reproduced) |
| Medium | Suggestions shown after the daily loss limit |

## Open
| Severity | Flaw |
|---|---|
| High | The order ticket trades only its fixed list; most NSE universe candidates cannot be paper traded |
| Medium | The ledger is one JSON file with no lock between processes (`today.py --apply-missed` while trading) |
| Medium | Missed stops are checked only during a scan |
| Low | Average R only for positions opened from now on |

## Not tested
A real scan (no Yahoo here), live Angel prices on the page, Windows.

## 30 Dec 2026: market context (saves.md T6)
"Market today" box: NIFTY, India VIX, one-day expected move, breadth, sectors, last FII/DII day. Context only.
Source: NSE `allIndices`, via `GET /api/today/context`. Not run against NSE from the build machine:
`python scripts/context_log.py --check`.

`win\context_log.ps1` saves the 09:30 breadth reading to `data/context/`. Rule fixed before any data exists:
after 60 readings, if NIFTY 500 advances exceed declines, does NIFTY close above its 09:31 level more often than
on all days?
