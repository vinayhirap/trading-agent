# Events page (1 Jan 2027)

Fixed: news headlines listed as events, dated in the past (High); feeds fetched with no timeout or cache on
every load, errors swallowed (Medium); hard-coded dates could run out silently (Medium); holidays missing (Medium).
Added: src/events_calendar.py, US Fed/CPI/jobs, Budget (expected), results dates, weekly expiries, filter, .ics.
web/main.py (shared): only api_events changed.

Checked 1 Jan 2027: federalreserve.gov (revised 2027 schedule), bls.gov CPI and Employment Situation
schedules, NIFTY Tuesday / SENSEX Thursday expiry. Budget date is from press reports.
Open: India CPI and GDP release dates, dividend/split dates and paper-portfolio results are not listed.
