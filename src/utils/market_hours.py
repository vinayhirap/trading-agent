# trading-agent/src/utils/market_hours.py
"""
Market Hours — Complete Indian Market Calendar

Handles:
- NSE/BSE: 9:15 AM - 3:30 PM IST (Mon-Fri, except holidays)
- MCX: 9:00 AM - 11:30 PM IST on normal days
        5:00 PM - 11:30 PM IST on NSE holidays (evening session only)
        CLOSED on MCX-specific holidays

Key concept: NSE and MCX have different holiday lists.
On NSE holidays (like Mahavir Jayanti), MCX still opens at 5 PM.
Only on certain holidays (Diwali Muhurat, etc.) is MCX also closed.

Example, 31 Mar 2026 (Mahavir Jayanti):
  NSE/BSE: CLOSED all day
  MCX: Evening session 5:00 PM - 11:30 PM IST
"""
from datetime import datetime, time, date, timedelta

from zoneinfo import ZoneInfo
from enum import Enum
from dataclasses import dataclass

from loguru import logger

IST = ZoneInfo("Asia/Kolkata")
UTC = ZoneInfo("UTC")
_warned_years: set[int] = set()


class MarketSession(str, Enum):
    PRE_OPEN   = "pre_open"
    OPEN       = "open"
    POST_CLOSE = "post_close"
    CLOSED     = "closed"
    MCX_EVENING = "mcx_evening"   # NSE holiday but MCX evening open


# ── NSE/BSE weekday holidays ──────────────────────────────────────────────
# 2026: NSE/CMTR/71775 + addendum 72260 (15 Jan). 2027: NSE/CMTR/78111 (22 Dec 2026).
# Checked 26 Dec 2026. Exchanges can add holidays by circular. Muhurat sessions are not modelled.
_HOLIDAYS = {
    2025: {"02-26": "Mahashivratri", "03-14": "Holi", "03-31": "Id-ul-Fitr", "04-10": "Mahavir Jayanti",
           "04-14": "Ambedkar Jayanti", "04-18": "Good Friday", "05-01": "Maharashtra Day",
           "08-15": "Independence Day", "08-27": "Ganesh Chaturthi", "10-02": "Gandhi Jayanti",
           "10-21": "Diwali", "10-22": "Diwali Balipratipada", "11-05": "Guru Nanak Jayanti",
           "12-25": "Christmas"},
    2026: {"01-15": "Maharashtra elections", "01-26": "Republic Day", "03-03": "Holi", "03-26": "Ram Navami",
           "03-31": "Mahavir Jayanti", "04-03": "Good Friday", "04-14": "Ambedkar Jayanti",
           "05-01": "Maharashtra Day", "05-28": "Bakri Id", "06-26": "Muharram", "09-14": "Ganesh Chaturthi",
           "10-02": "Gandhi Jayanti", "10-20": "Dussehra", "11-10": "Diwali Balipratipada",
           "11-24": "Guru Nanak Jayanti", "12-25": "Christmas"},
    2027: {"01-26": "Republic Day", "03-10": "Id-ul-Fitr", "03-22": "Holi", "03-26": "Good Friday",
           "04-14": "Ambedkar Jayanti", "04-15": "Ram Navami", "04-19": "Mahavir Jayanti", "05-17": "Bakri Id",
           "06-16": "Muharram", "10-29": "Diwali"},
}


def _d(year: int, md: str) -> date:
    return date(year, int(md[:2]), int(md[3:]))


HOLIDAY_NAMES = {_d(y, md): n for y, days in _HOLIDAYS.items() for md, n in days.items()}
NSE_HOLIDAYS: set[date] = set(HOLIDAY_NAMES)
CALENDAR_YEARS = frozenset(_HOLIDAYS)



def monthly_expiry(year: int, month: int, exchange: str = "NSE") -> date:
    """Last Tuesday (NSE) or Thursday (BSE); the previous trading day if it is a holiday."""
    weekday = {"NSE": 1, "BSE": 3}[exchange]
    d = date(year + month // 12, month % 12 + 1, 1) - timedelta(days=1)
    while d.weekday() != weekday:
        d -= timedelta(days=1)
    while d.weekday() > 4 or d in NSE_HOLIDAYS:
        d -= timedelta(days=1)
    return d


# ── MCX: both sessions closed / evening session closed ────────────────────
# Other NSE holidays: MCX morning closed, evening open. 2027 from secondary sources.
MCX_FULL_CLOSURES: set[date] = {
    date(2025, 4, 18), date(2025, 8, 15), date(2025, 10, 2), date(2025, 10, 21), date(2025, 12, 25),
    date(2026, 1, 26), date(2026, 4, 3), date(2026, 10, 2), date(2026, 12, 25),
    date(2027, 1, 26), date(2027, 3, 26), date(2027, 10, 29),
}
MCX_EVENING_CLOSURES: set[date] = {date(2026, 1, 1), date(2027, 1, 1)}

# ── MCX normal session ────────────────────────────────────────────────────────
MCX_NORMAL_START    = time(9,  0)
MCX_NORMAL_END      = time(23, 30)
MCX_EVENING_START   = time(17,  0)   # 5:00 PM on NSE holidays
MCX_EVENING_END     = time(23, 30)


@dataclass
class MarketStatus:
    """Complete market status for all exchanges."""
    ist_time:          str
    nse_session:       str       # open / closed / pre_open / post_close
    nse_tradeable:     bool
    mcx_session:       str       # open / closed / evening_only
    mcx_tradeable:     bool
    is_nse_holiday:    bool
    is_mcx_full_close: bool
    holiday_name:      str
    secs_to_nse_open:  int
    secs_to_nse_close: int
    secs_to_mcx_open:  int
    secs_to_mcx_close: int


class MarketHours:
    """
    Complete market hours handler for NSE, BSE, and MCX.

    Key rules:
    1. NSE: 9:15 AM - 3:30 PM, closed on NSE holidays + weekends
    2. MCX normal: 9:00 AM - 11:30 PM, closed on weekends
    3. MCX on NSE holidays: EVENING SESSION ONLY 5:00 PM - 11:30 PM
       (EXCEPT on full MCX closures like Republic Day, Independence Day)
    4. Crypto (CoinSwitch): 24×7, always tradeable
    """

    def now_ist(self) -> datetime:
        return datetime.now(IST)

    def is_weekend(self, dt: datetime = None) -> bool:
        dt = dt or self.now_ist()
        return dt.weekday() >= 5   # Sat=5, Sun=6

    def is_nse_holiday(self, dt: datetime = None) -> bool:
        dt = dt or self.now_ist()
        if dt.year not in CALENDAR_YEARS and dt.year not in _warned_years:
            _warned_years.add(dt.year)
            logger.warning(f"No holiday calendar for {dt.year}: add it in src/utils/market_hours.py")
        return dt.date() in NSE_HOLIDAYS

    def is_mcx_full_closure(self, dt: datetime = None) -> bool:
        dt = dt or self.now_ist()
        return dt.date() in MCX_FULL_CLOSURES

    def get_holiday_name(self, dt: datetime = None) -> str:
        dt = dt or self.now_ist()
        return HOLIDAY_NAMES.get(dt.date(), "Public Holiday")

    # ── NSE Status ────────────────────────────────────────────────────────────

    def get_nse_session(self, dt: datetime = None) -> str:
        dt = dt or self.now_ist()
        if self.is_weekend(dt) or self.is_nse_holiday(dt):
            return "closed"
        t = dt.time()
        if time(9, 0)  <= t < time(9, 15):   return "pre_open"
        if time(9, 15) <= t < time(15, 30):   return "open"
        if time(15, 30)<= t < time(16, 0):    return "post_close"
        return "closed"

    def is_nse_tradeable(self, dt: datetime = None) -> bool:
        return self.get_nse_session(dt) == "open"

    # ── MCX Status ────────────────────────────────────────────────────────────

    def get_mcx_session(self, dt: datetime = None) -> str:
        dt = dt or self.now_ist()
        if self.is_weekend(dt):
            return "closed"
        if self.is_mcx_full_closure(dt):
            return "closed"

        t = dt.time()

        # On NSE holidays → evening session only
        if self.is_nse_holiday(dt):
            if MCX_EVENING_START <= t <= MCX_EVENING_END:
                return "open (evening)"
            elif t < MCX_EVENING_START:
                return "closed (opens 5pm)"
            else:
                return "closed"

        # Normal weekday
        end = MCX_EVENING_START if dt.date() in MCX_EVENING_CLOSURES else MCX_NORMAL_END
        if MCX_NORMAL_START <= t <= end:
            return "open"
        return "closed"

    def is_mcx_tradeable(self, dt: datetime = None) -> bool:
        sess = self.get_mcx_session(dt)
        return sess.startswith("open")

    # ── Countdown helpers ─────────────────────────────────────────────────────

    def secs_to_nse_open(self, dt: datetime = None) -> int:
        dt = dt or self.now_ist()
        if self.is_nse_tradeable(dt): return 0
        # Find next trading day 9:15 AM
        candidate = dt.replace(hour=9, minute=15, second=0, microsecond=0)
        if dt.time() >= time(15, 30) or self.is_nse_holiday(dt) or self.is_weekend(dt):
            candidate += timedelta(days=1)
        iters = 0
        while (self.is_nse_holiday(candidate) or candidate.weekday() >= 5) and iters < 14:
            candidate += timedelta(days=1)
            iters += 1
        diff = (candidate - dt).total_seconds()
        return max(0, int(diff))

    def secs_to_nse_close(self, dt: datetime = None) -> int:
        dt = dt or self.now_ist()
        if not self.is_nse_tradeable(dt): return 0
        close = dt.replace(hour=15, minute=30, second=0, microsecond=0)
        return max(0, int((close - dt).total_seconds()))

    def secs_to_mcx_open(self, dt: datetime = None) -> int:
        dt = dt or self.now_ist()
        if self.is_mcx_tradeable(dt): return 0
        t = dt.time()
        if self.is_nse_holiday(dt) and not self.is_mcx_full_closure(dt):
            # Opens at 5pm today
            evening = dt.replace(hour=17, minute=0, second=0, microsecond=0)
            if dt < evening:
                return int((evening - dt).total_seconds())
        # Next normal day 9am
        candidate = dt.replace(hour=9, minute=0, second=0, microsecond=0)
        candidate += timedelta(days=1)
        iters = 0
        while (candidate.weekday() >= 5 or self.is_mcx_full_closure(candidate)) and iters < 14:
            candidate += timedelta(days=1)
            iters += 1
        return max(0, int((candidate - dt).total_seconds()))

    def secs_to_mcx_close(self, dt: datetime = None) -> int:
        dt = dt or self.now_ist()
        if not self.is_mcx_tradeable(dt): return 0
        hour, minute = (17, 0) if dt.date() in MCX_EVENING_CLOSURES else (23, 30)
        close = dt.replace(hour=hour, minute=minute, second=0, microsecond=0)
        return max(0, int((close - dt).total_seconds()))

    # ── Full status ───────────────────────────────────────────────────────────

    def get_full_status(self, dt: datetime = None) -> MarketStatus:
        dt = dt or self.now_ist()
        on_holiday    = self.is_nse_holiday(dt)
        full_closure  = self.is_mcx_full_closure(dt)
        holiday_name  = self.get_holiday_name(dt) if on_holiday else ""

        return MarketStatus(
            ist_time          = dt.strftime("%Y-%m-%d %H:%M:%S IST"),
            nse_session       = self.get_nse_session(dt),
            nse_tradeable     = self.is_nse_tradeable(dt),
            mcx_session       = self.get_mcx_session(dt),
            mcx_tradeable     = self.is_mcx_tradeable(dt),
            is_nse_holiday    = on_holiday,
            is_mcx_full_close = full_closure,
            holiday_name      = holiday_name,
            secs_to_nse_open  = self.secs_to_nse_open(dt),
            secs_to_nse_close = self.secs_to_nse_close(dt),
            secs_to_mcx_open  = self.secs_to_mcx_open(dt),
            secs_to_mcx_close = self.secs_to_mcx_close(dt),
        )

    # ── Legacy compatibility (keep existing callers working) ─────────────────

    def get_status(self, dt: datetime = None) -> dict:
        """Backward-compatible dict output."""
        dt   = dt or self.now_ist()
        full = self.get_full_status(dt)
        return {
            "ist_time":       full.ist_time,
            "session":        full.nse_session,
            "tradeable":      full.nse_tradeable,
            "is_trading_day": not full.is_nse_holiday and not self.is_weekend(dt),
            "secs_to_open":   full.secs_to_nse_open,
            "secs_to_close":  full.secs_to_nse_close,
            "mcx_session":    full.mcx_session,
            "mcx_tradeable":  full.mcx_tradeable,
            "is_holiday":     full.is_nse_holiday,
            "holiday_name":   full.holiday_name,
        }

    def seconds_to_close(self, dt: datetime = None) -> int:
        """Seconds until the 15:30 cash close; 0 when the NSE session is not open."""
        dt = dt or self.now_ist()
        if not self.is_nse_tradeable(dt):
            return 0
        close = dt.replace(hour=15, minute=30, second=0, microsecond=0)
        return max(0, int((close - dt).total_seconds()))

    def is_tradeable(self, dt: datetime = None) -> bool:
        return self.is_nse_tradeable(dt)

    def format_status(self, dt: datetime = None) -> str:
        dt   = dt or self.now_ist()
        full = self.get_full_status(dt)
        parts = [f"[{dt.strftime('%H:%M:%S IST')}]"]

        if full.is_nse_holiday:
            parts.append(f"NSE CLOSED ({full.holiday_name})")
        elif full.nse_tradeable:
            parts.append(f"NSE OPEN | closes in {full.secs_to_nse_close//60}m")
        else:
            h, m = divmod(full.secs_to_nse_open // 60, 60)
            parts.append(f"NSE CLOSED | opens in {h}h {m}m")

        if full.mcx_tradeable:
            parts.append(f"MCX OPEN ({full.mcx_session})")
        elif full.is_nse_holiday and not full.is_mcx_full_close:
            h, m = divmod(full.secs_to_mcx_open // 60, 60)
            parts.append(f"MCX opens 5pm ({h}h {m}m)")
        else:
            parts.append("MCX CLOSED")

        return "  |  ".join(parts)


# Module-level singleton
market_hours = MarketHours()
