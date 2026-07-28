"""Fail-closed NSE F&O session calendar used by the options shadow engine.

The 2026 dates come from NSE/FAOP/71777, the January 15 addition from
NSE/FAOP/72262, and the February 1 Union Budget session from NSE/FAOP/72352.
Exchange calendars can change, so an unknown year raises instead of silently
treating every weekday as a trading session.
"""

from __future__ import annotations

from datetime import date, datetime, time, timedelta

NSE_FNO_CALENDAR_REVISION = "2026-FAOP71777+FAOP72262+FAOP72352"


class CalendarCoverageError(ValueError):
    """No reviewed NSE F&O holiday calendar is available for a required year."""


_FNO_TRADING_HOLIDAYS: dict[int, frozenset[date]] = {
    2026: frozenset(
        {
            date(2026, 1, 15),
            date(2026, 1, 26),
            date(2026, 3, 3),
            date(2026, 3, 26),
            date(2026, 3, 31),
            date(2026, 4, 3),
            date(2026, 4, 14),
            date(2026, 5, 1),
            date(2026, 5, 28),
            date(2026, 6, 26),
            date(2026, 9, 14),
            date(2026, 10, 2),
            date(2026, 10, 20),
            date(2026, 11, 10),
            date(2026, 11, 24),
            date(2026, 12, 25),
        }
    )
}

_FNO_SPECIAL_TRADING_SESSIONS: dict[int, frozenset[date]] = {
    2026: frozenset(
        {
            # Full live F&O session with standard 09:15-15:30 market hours.
            date(2026, 2, 1),
        }
    )
}

_STANDARD_MARKET_OPEN = time(9, 15)
_STANDARD_MARKET_CLOSE = time(15, 30)


def _holidays(year: int) -> frozenset[date]:
    holidays = _FNO_TRADING_HOLIDAYS.get(int(year))
    if holidays is None:
        raise CalendarCoverageError(
            f"NSE F&O holiday calendar is not reviewed for {year}"
        )
    return holidays


def is_nse_fno_session(day: date) -> bool:
    """Return whether ``day`` is a reviewed NSE F&O trading session."""
    holidays = _holidays(day.year)
    special_sessions = _FNO_SPECIAL_TRADING_SESSIONS.get(day.year, frozenset())
    return day in special_sessions or (day.weekday() < 5 and day not in holidays)


def previous_nse_fno_session(day: date, sessions: int = 1) -> date:
    """Move backward by an exact count of reviewed NSE F&O sessions."""
    sessions = int(sessions)
    if sessions < 0:
        raise ValueError("sessions must be non-negative")
    cursor = day
    if sessions == 0:
        if not is_nse_fno_session(cursor):
            raise CalendarCoverageError(
                f"{cursor.isoformat()} is not a reviewed NSE F&O session"
            )
        return cursor
    moved = 0
    while moved < sessions:
        cursor -= timedelta(days=1)
        if is_nse_fno_session(cursor):
            moved += 1
    return cursor


def count_nse_fno_sessions(
    start_exclusive: date,
    end_inclusive: date,
) -> int:
    """Count reviewed trading sessions after ``start`` through ``end``."""
    # Validate coverage even for an empty/reversed range; returning zero for an
    # unknown year would otherwise weaken the calendar's fail-closed contract.
    _holidays(start_exclusive.year)
    _holidays(end_inclusive.year)
    if end_inclusive <= start_exclusive:
        return 0
    count = 0
    cursor = start_exclusive + timedelta(days=1)
    while cursor <= end_inclusive:
        if is_nse_fno_session(cursor):
            count += 1
        cursor += timedelta(days=1)
    return count


def nse_fno_sessions_between(
    start_exclusive: date,
    end_inclusive: date,
) -> tuple[date, ...]:
    """Return each reviewed session after ``start`` through ``end``."""
    _holidays(start_exclusive.year)
    _holidays(end_inclusive.year)
    if end_inclusive <= start_exclusive:
        return ()
    sessions: list[date] = []
    cursor = start_exclusive + timedelta(days=1)
    while cursor <= end_inclusive:
        if is_nse_fno_session(cursor):
            sessions.append(cursor)
        cursor += timedelta(days=1)
    return tuple(sessions)


def is_nse_fno_market_open(observed_at: datetime) -> bool:
    """Return whether an IST datetime is inside a reviewed standard session."""
    return (
        is_nse_fno_session(observed_at.date())
        and _STANDARD_MARKET_OPEN
        <= observed_at.time().replace(tzinfo=None)
        < _STANDARD_MARKET_CLOSE
    )
