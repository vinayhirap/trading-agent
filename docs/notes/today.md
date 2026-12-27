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
