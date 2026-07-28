"""Offline checks for the fail-closed NSE F&O calendar."""

from __future__ import annotations

import sys
from datetime import date, datetime
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import kronos_dhan.data as data_mod
from kronos_dhan.nse_calendar import (
    CalendarCoverageError,
    count_nse_fno_sessions,
    is_nse_fno_market_open,
    is_nse_fno_session,
    nse_fno_sessions_between,
    previous_nse_fno_session,
)


def test_special_and_published_holidays_are_not_sessions() -> None:
    assert not is_nse_fno_session(date(2026, 1, 15))
    assert not is_nse_fno_session(date(2026, 9, 14))
    assert not is_nse_fno_session(date(2026, 7, 26))  # Sunday
    assert is_nse_fno_session(date(2026, 7, 28))


def test_reviewed_union_budget_sunday_is_a_full_session() -> None:
    assert is_nse_fno_session(date(2026, 2, 1))
    assert previous_nse_fno_session(date(2026, 2, 2)) == date(2026, 2, 1)
    assert count_nse_fno_sessions(
        date(2026, 1, 30),
        date(2026, 2, 2),
    ) == 2


def test_previous_session_skips_holiday_and_weekend() -> None:
    assert previous_nse_fno_session(date(2026, 1, 16)) == date(2026, 1, 14)
    assert previous_nse_fno_session(date(2026, 9, 15)) == date(2026, 9, 11)


def test_unknown_year_fails_closed() -> None:
    try:
        is_nse_fno_session(date(2027, 1, 4))
    except CalendarCoverageError as exc:
        assert "not reviewed" in str(exc)
    else:
        raise AssertionError("unknown calendar years must fail closed")

    try:
        count_nse_fno_sessions(
            date(2027, 1, 4),
            date(2027, 1, 4),
        )
    except CalendarCoverageError as exc:
        assert "not reviewed" in str(exc)
    else:
        raise AssertionError("empty ranges in unknown years must fail closed")


def test_session_count_excludes_weekends_and_holidays() -> None:
    assert count_nse_fno_sessions(
        date(2026, 9, 11),
        date(2026, 9, 15),
    ) == 1


def test_session_sequence_and_market_hours_use_reviewed_calendar() -> None:
    sessions = nse_fno_sessions_between(
        date(2026, 1, 30),
        date(2026, 2, 2),
    )
    assert sessions == (date(2026, 2, 1), date(2026, 2, 2))
    assert is_nse_fno_market_open(datetime(2026, 2, 1, 9, 15))
    assert not is_nse_fno_market_open(datetime(2026, 2, 1, 15, 30))
    assert not is_nse_fno_market_open(datetime(2026, 1, 31, 10, 0))


def test_special_sunday_daily_candle_is_dropped_before_close() -> None:
    frame = pd.DataFrame(
        {
            "open": [100.0, 101.0],
            "high": [102.0, 103.0],
            "low": [99.0, 100.0],
            "close": [101.0, 102.0],
            "volume": [1_000, 1_100],
        },
        index=pd.to_datetime(["2026-01-30", "2026-02-01"]),
    )
    original_now = data_mod.now_ist
    data_mod.now_ist = lambda: datetime(2026, 2, 1, 10, 15)
    try:
        complete = data_mod.drop_partial_last_bar(frame, "1d")
    finally:
        data_mod.now_ist = original_now
    assert list(complete.index.date) == [date(2026, 1, 30)]


if __name__ == "__main__":
    test_special_and_published_holidays_are_not_sessions()
    test_reviewed_union_budget_sunday_is_a_full_session()
    test_previous_session_skips_holiday_and_weekend()
    test_unknown_year_fails_closed()
    test_session_count_excludes_weekends_and_holidays()
    test_session_sequence_and_market_hours_use_reviewed_calendar()
    test_special_sunday_daily_candle_is_dropped_before_close()
    print("NSE-calendar tests passed.")
