# FII/DII page (27 Dec 2026, branch chat/fiidii)

Data: NSE `api/fiidiiTradeReact`, provisional, NSE + BSE + MSEI combined, latest day only (checked
27 Dec 2026 on data.nseindia.com/institutional-investors). `fiidiiTradeNse` is the NSE-only feed; not used.
Stored in `data/fii_dii/history.json`.

## Fixed (reproduced before fixing, except where marked)
| Severity | Flaw |
|---|---|
| High | 5-day averages and the table used the oldest days |
| High | Typing an old day made it "today" |
| High | A reply with one category, or an unreadable date, was saved as zeros dated today |
| High | No data date on the page; "cached_stale" shown even when figures were current |
| High | Figures, and their alert, were fetched only if a page was opened |
| Medium | Every page load retried NSE and two other addresses while down |
| Medium | STRONG BULL/BEAR labels and "Nifty likely up/falls" text, none tested |
| Medium | Weekend and holiday entries accepted; history cut at 90 days |
| Medium | Headers asked for brotli, which cannot be decoded here (likely cause of failed fetches; not proven) |

## Older history
    curl.exe -L -o $HOME\Downloads\fii_history.json https://raw.githubusercontent.com/MrChartist/fii-dii-data/main/data/history.json
    .\win\fii_dii_import.ps1 $HOME\Downloads\fii_history.json
A third party's file (personal-use licence, do not redistribute). Only 24 Dec 2026 was compared with other
sources. Imported rows are labelled and never replace NSE figures.

## Not done
Participant-wise F&O open interest; a test of whether flows say anything about the next day.

## Not tested
A real NSE request (not reachable from the build machine), Windows, the `.ps1` file.

## 1 Jan 2027
Fixed: wrong-shaped history.json crashed the page (Medium); NSE fetch held the lock, so reads waited and
"Add day" could stall the app (Medium); Telegram alert still forecast Nifty (Medium); numbers not aligned (Low).
Added: flow chart with range and running total, CSV, streak totals, size of the day against past days.
Not done: participant-wise F&O open interest, NIFTY overlay, (A typed day can now be deleted: new route in web/main.py.)
Later on 1 Jan 2027: chart text sized to the screen, NIFTY 50 line. Nov 2026 totals (FII +1,35,884, DII -57,760)
match marketcalls.in and gauravheera.in (checked 1 Jan 2027). run.py now says when port 8010 is in use.
