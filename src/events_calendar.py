"""
Scheduled market events. No network call: a headline is news (see the News page), not an event.
Official dates checked 1 Jan 2027. Add new dates to the tables below; the page says when one runs out.
"""
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

from src.integrations import angel_account, surveillance
from src.utils.market_hours import CALENDAR_YEARS, HOLIDAY_NAMES, NSE_HOLIDAYS, monthly_expiry

IST, NEW_YORK = ZoneInfo("Asia/Kolkata"), ZoneInfo("America/New_York")
MONTHS_AHEAD = 6

RBI_MPC = ["2027-02-05"]                      # rbi.org.in; add 2027-28 dates when published
BUDGET = ["2027-02-01"]                       # expected: not yet announced by the government
# federalreserve.gov, revised schedule of 12 Nov 2026 (26-27 Oct has no rate decision)
FOMC = ["2027-01-27", "2027-03-17", "2027-04-28", "2027-06-09", "2027-07-28", "2027-09-15", "2027-11-17"]
# bls.gov release schedules, 2027
US_CPI = ["01-13", "02-11", "03-10", "04-13", "05-12", "06-10", "07-14", "08-11", "09-14", "10-14", "11-10", "12-10"]
US_JOBS = ["01-08", "02-05", "03-05", "04-02", "05-07", "06-04", "07-02", "08-06", "09-03", "10-08", "11-05", "12-03"]


def _event(day: date, title: str, kind: str, region: str, impact: str, note: str, source: str,
           at: str = "") -> dict:
    return {"date": day.isoformat(), "time": at, "title": title, "kind": kind, "country": region,
            "impact": impact, "note": note, "source": source}


def _us(day: str, hour: int, minute: int, title: str, impact: str, source: str) -> dict:
    """A New York time shown as the India date and time, so daylight saving is handled."""
    then = datetime.combine(date.fromisoformat(day), time(hour, minute), NEW_YORK).astimezone(IST)
    return _event(then.date(), title, "economy", "US", impact,
                  f"Scheduled for {day} {hour:02d}:{minute:02d} New York time", source, f"{then:%H:%M}")


def _expiry(day: date) -> date:
    while day.weekday() > 4 or day in NSE_HOLIDAYS:
        day -= timedelta(days=1)
    return day


def build(now: datetime | None = None, data_dir=surveillance.DATA_DIR) -> dict:
    today = (now or datetime.now(IST)).astimezone(IST).date()
    end = today + timedelta(days=31 * MONTHS_AHEAD)
    events, monthly, warnings = [], set(), []

    for offset in range(MONTHS_AHEAD + 1):
        year, month = today.year + (today.month + offset - 1) // 12, (today.month + offset - 1) % 12 + 1
        for exchange in ("NSE", "BSE"):
            day = monthly_expiry(year, month, exchange)
            monthly.add((exchange, day))
            events.append(_event(day, f"{exchange} monthly F&O expiry", "expiry", "IN", "HIGH",
                                 "Calculated; confirm with the exchange circular", "Holiday calendar"))
    events += [_event(d, f"Market closed: {name}", "closed", "IN", "HIGH", "NSE and BSE cash and F&O",
                      "Holiday calendar") for d, name in HOLIDAY_NAMES.items()]
    events += [_event(date.fromisoformat(d), "RBI MPC decision", "economy", "IN", "HIGH",
                      "Repo rate announcement", "RBI") for d in RBI_MPC]
    events += [_event(date.fromisoformat(d), "Union Budget (expected)", "economy", "IN", "HIGH",
                      "Expected date from news reports; not yet announced", "Press reports") for d in BUDGET]
    events += [_us(d, 14, 0, "US Fed rate decision", "HIGH", "Federal Reserve") for d in FOMC]
    events += [_us(f"2027-{d}", 8, 30, "US consumer inflation (CPI)", "MEDIUM", "BLS") for d in US_CPI]
    events += [_us(f"2027-{d}", 8, 30, "US jobs report", "MEDIUM", "BLS") for d in US_JOBS]

    weekly = []
    for n in range(57):
        nominal = today + timedelta(days=n)
        for weekday, exchange, index in ((1, "NSE", "NIFTY"), (3, "BSE", "SENSEX")):
            if nominal.weekday() == weekday:
                day = _expiry(nominal)
                if (exchange, day) not in monthly:
                    weekly.append(_event(day, f"{index} weekly options expiry", "expiry", "IN", "LOW",
                                         "Calculated; confirm with the exchange circular", "Holiday calendar"))

    account = angel_account.load(data_dir)
    held = {str(h.get("symbol", "")).upper() for h in (account or {}).get("holdings", [])
            if isinstance(h, dict)} if isinstance(account, dict) else set()
    results = []
    feed = surveillance.load(data_dir).get("events") or {}
    for symbol, day in feed.get("items", []):
        mine = symbol in held
        results.append(_event(date.fromisoformat(day), f"{symbol} results" + (" (you hold this)" if mine else ""),
                              "results", "IN", "HIGH" if mine else "LOW", "", "NSE"))
    events += [r for r in results if r["impact"] == "HIGH"]
    others = [r for r in results if r["impact"] == "LOW"]
    if not feed or (today - date.fromisoformat(feed["day"])).days > surveillance.MAX_AGE_DAYS:
        warnings.append("Results dates are missing or old: press Refresh NSE lists on the TradingView test page.")

    for label, dates in (("RBI", RBI_MPC), ("US Fed", FOMC),
                         ("US CPI", [f"2027-{d}" for d in US_CPI])):
        last = date.fromisoformat(max(dates))
        if (last - today).days < 45:
            warnings.append(f"{label} dates are listed only up to {last:%d %b %Y}; later ones are missing.")
    if end.year not in CALENDAR_YEARS:
        warnings.append(f"No holiday calendar for {end.year}: expiry dates in that year may be wrong.")

    def upcoming(rows):
        out = [{**e, "days_left": (date.fromisoformat(e["date"]) - today).days} for e in rows
               if today <= date.fromisoformat(e["date"]) <= end]
        return sorted(out, key=lambda e: (e["date"], e["time"], e["title"]))

    events = upcoming(events)
    counts = {k: sum(e["impact"] == k.upper() for e in events) for k in ("high", "medium", "low")}
    return {"ok": True, "events": events, "weekly": upcoming(weekly), "results": upcoming(others),
            "warnings": warnings, "counts": counts,
            "results_as_of": feed.get("day")}
