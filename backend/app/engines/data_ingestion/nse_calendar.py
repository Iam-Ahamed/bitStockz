"""NSE/BSE Exchange Holiday, Special Session, Trading Halt & Session Calendar (Asia/Kolkata)."""

from datetime import date, datetime, time, timedelta
from typing import Any, Dict, Optional, Set, Tuple
from zoneinfo import ZoneInfo

IST = ZoneInfo("Asia/Kolkata")

# Official NSE Cash Market Trading Holidays (2025 - 2026) with descriptive names
NSE_HOLIDAY_NAMES: Dict[date, str] = {
    # 2025
    date(2025, 2, 26): "Mahashivratri",
    date(2025, 3, 14): "Holi",
    date(2025, 3, 31): "Id-Ul-Fitr",
    date(2025, 4, 10): "Shri Mahavir Jayanti",
    date(2025, 4, 14): "Dr. Baba Saheb Ambedkar Jayanti",
    date(2025, 4, 18): "Good Friday",
    date(2025, 5, 1): "Maharashtra Day",
    date(2025, 8, 15): "Independence Day",
    date(2025, 8, 27): "Ganesh Chaturthi",
    date(2025, 10, 2): "Mahatma Gandhi Jayanti / Dussehra",
    date(2025, 10, 21): "Diwali Laxmi Pujan",
    date(2025, 10, 22): "Diwali Balipratipada",
    date(2025, 11, 5): "Prakash Gurpurb Sri Guru Nanak Dev Ji",
    date(2025, 12, 25): "Christmas",
    # 2026
    date(2026, 1, 26): "Republic Day",
    date(2026, 3, 3): "Holi",
    date(2026, 3, 26): "Shri Ram Navami",
    date(2026, 3, 31): "Shri Mahavir Jayanti",
    date(2026, 4, 3): "Good Friday",
    date(2026, 4, 14): "Dr. Baba Saheb Ambedkar Jayanti",
    date(2026, 5, 1): "Maharashtra Day",
    date(2026, 5, 28): "Bakri Id",
    date(2026, 6, 26): "Muharram",
    date(2026, 9, 14): "Ganesh Chaturthi",
    date(2026, 10, 2): "Mahatma Gandhi Jayanti",
    date(2026, 10, 20): "Dussehra",
    date(2026, 11, 10): "Diwali Balipratipada",
    date(2026, 11, 24): "Prakash Gurpurb Sri Guru Nanak Dev Ji",
    date(2026, 12, 25): "Christmas",
}

NSE_HOLIDAYS: Set[date] = set(NSE_HOLIDAY_NAMES.keys())


class NSETradingCalendar:
    """Provides exchange-holiday, special-session, halt & IST session awareness for NSE/BSE."""

    MARKET_OPEN = time(9, 15)
    MARKET_CLOSE = time(15, 30)

    # Special trading sessions (e.g., Muhurat Trading, Saturday Budget/DR sessions)
    # Maps date -> (session_name, start_time_ist, end_time_ist)
    SPECIAL_SESSIONS: Dict[date, Tuple[str, time, time]] = {
        date(2025, 2, 1): ("Union Budget Special Session", time(9, 15), time(15, 30)),
        date(2025, 10, 21): ("Diwali Muhurat Trading Session", time(18, 0), time(19, 0)),
        date(2026, 2, 1): ("Union Budget Special Session", time(9, 15), time(15, 30)),
        date(2026, 11, 8): ("Diwali Muhurat Trading Session", time(18, 0), time(19, 0)),
    }

    _market_halt_active: bool = False
    _halt_reason: Optional[str] = None

    @classmethod
    def set_trading_halt(cls, active: bool, reason: Optional[str] = None) -> None:
        """Register or clear an exchange-wide index circuit / trading halt."""
        cls._market_halt_active = active
        cls._halt_reason = reason if active else None

    @classmethod
    def register_special_session(cls, session_date: date, name: str, start_t: time, end_t: time) -> None:
        cls.SPECIAL_SESSIONS[session_date] = (name, start_t, end_t)

    @classmethod
    def is_trading_day(cls, d: date) -> bool:
        if d in cls.SPECIAL_SESSIONS:
            return True
        return d.weekday() < 5 and d not in NSE_HOLIDAYS

    @classmethod
    def get_session_status(cls, now: Optional[datetime] = None) -> str:
        current = (now or datetime.now(tz=IST)).astimezone(IST)
        today = current.date()

        if cls._market_halt_active:
            return "TRADING_HALT"

        if today in cls.SPECIAL_SESSIONS:
            _, s_start, s_end = cls.SPECIAL_SESSIONS[today]
            cur_t = current.time()
            if s_start <= cur_t <= s_end:
                return "SPECIAL_SESSION"
            if today in NSE_HOLIDAYS:
                return "CLOSED_HOLIDAY"
            if today.weekday() >= 5:
                return "CLOSED_WEEKEND"

        if today.weekday() >= 5:
            return "CLOSED_WEEKEND"
        if today in NSE_HOLIDAYS:
            return "CLOSED_HOLIDAY"

        minutes = current.hour * 60 + current.minute
        if 9 * 60 <= minutes < 9 * 60 + 15:
            return "PRE_OPEN"
        if 9 * 60 + 15 <= minutes <= 15 * 60 + 30:
            return "OPEN_LIVE"
        if 15 * 60 + 30 < minutes <= 16 * 60:
            return "POST_CLOSE"
        return "AFTER_HOURS"

    @classmethod
    def is_intraday_scan_allowed(cls, now: Optional[datetime] = None) -> bool:
        """Strictly block live intraday scanning outside active market / special sessions or during halts."""
        status = cls.get_session_status(now)
        return status in ("OPEN_LIVE", "PRE_OPEN", "SPECIAL_SESSION")

    @classmethod
    def get_calendar_state(cls, now: Optional[datetime] = None) -> Dict[str, Any]:
        current = (now or datetime.now(tz=IST)).astimezone(IST)
        today = current.date()
        status = cls.get_session_status(current)
        special = cls.SPECIAL_SESSIONS.get(today)
        return {
            "ist_timestamp": current.isoformat(),
            "session_status": status,
            "is_market_open": status in ("OPEN_LIVE", "SPECIAL_SESSION"),
            "is_pre_open": status == "PRE_OPEN",
            "is_trading_day": cls.is_trading_day(today),
            "holiday_name": NSE_HOLIDAY_NAMES.get(today),
            "special_session_name": special[0] if special else None,
            "trading_halt_active": cls._market_halt_active,
            "halt_reason": cls._halt_reason,
            "intraday_scanning_allowed": cls.is_intraday_scan_allowed(current),
        }

    @classmethod
    def last_completed_trading_day(cls, now: Optional[datetime] = None) -> date:
        current = (now or datetime.now(tz=IST)).astimezone(IST)
        cursor = current.date()
        if cls.is_trading_day(cursor) and current.time() >= cls.MARKET_CLOSE:
            return cursor
        cursor -= timedelta(days=1)
        while not cls.is_trading_day(cursor):
            cursor -= timedelta(days=1)
        return cursor

    @classmethod
    def count_trading_days_between(cls, start_d: date, end_d: date) -> int:
        if end_d < start_d:
            return 0
        count = 0
        cursor = start_d
        while cursor <= end_d:
            if cls.is_trading_day(cursor):
                count += 1
            cursor += timedelta(days=1)
        return count
