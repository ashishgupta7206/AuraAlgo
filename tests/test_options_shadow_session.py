"""Offline safety tests for the one-session options shadow runner."""

from __future__ import annotations

import sys
import tempfile
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from experiments import options_shadow_session as session


def test_no_data_and_exceptions_can_retry_until_window_expiry():
    assert not session._scan_status_is_terminal("NO_DATA")
    assert session._scan_status_is_terminal("NO_TRADE")
    assert session._scan_status_is_terminal("SHADOW_PLAN")
    assert session._scan_status_is_terminal("DUPLICATE")
    assert session._scan_status_is_terminal("unexpected-status")

    assert (
        session._scan_schedule_action(
            minute=615,
            decision_start=615,
            decision_end=630,
            scan_done=False,
            monotonic_now=100.0,
            retry_not_before=0.0,
        )
        == "attempt"
    )
    assert (
        session._scan_schedule_action(
            minute=616,
            decision_start=615,
            decision_end=630,
            scan_done=False,
            monotonic_now=120.0,
            retry_not_before=160.0,
        )
        == "wait"
    )
    assert (
        session._scan_schedule_action(
            minute=617,
            decision_start=615,
            decision_end=630,
            scan_done=False,
            monotonic_now=161.0,
            retry_not_before=160.0,
        )
        == "attempt"
    )
    assert (
        session._scan_schedule_action(
            minute=630,
            decision_start=615,
            decision_end=630,
            scan_done=False,
            monotonic_now=200.0,
            retry_not_before=160.0,
        )
        == "expired"
    )


def test_scan_retry_cadence_is_bounded():
    assert session._bounded_scan_retry_seconds(None) == 60.0
    assert session._bounded_scan_retry_seconds(float("nan")) == 60.0
    assert session._bounded_scan_retry_seconds(1) == 30.0
    assert session._bounded_scan_retry_seconds(90) == 90.0
    assert session._bounded_scan_retry_seconds(9_999) == 300.0


def test_exit_mark_retries_past_failure_until_a_final_result():
    exit_window = 15 * 60 + 15
    assert session._mark_is_due(
        minute=15 * 60 + 29,
        exit_window=exit_window,
        has_due_exit_plan=True,
    )
    assert not session._all_marks_final(
        [{"status": "MARK_UNAVAILABLE"}]
    )
    assert session._all_marks_final(
        [{"status": "FINAL_QUOTE_MISSING_MAX_LOSS"}]
    )
    assert session._all_marks_final([{"status": "FINAL_MARK"}])
    assert session._all_marks_final([])
    assert not session._mark_is_due(
        minute=15 * 60 + 29,
        exit_window=exit_window,
        has_due_exit_plan=False,
    )
    assert session._mark_is_due(
        minute=15 * 60,
        exit_window=exit_window,
        has_due_exit_plan=False,
    )


def test_only_due_plans_trigger_every_minute_marking():
    class FakeJournal:
        def __init__(self, rows):
            self.rows = rows

        def unresolved_plans(self, limit=100):
            return self.rows[:limit]

    today = date(2026, 7, 28)
    assert session._journal_has_due_exit_plan(
        FakeJournal([{"planned_exit": "2026-07-28"}]),
        today,
    )
    assert session._journal_has_due_exit_plan(
        FakeJournal([{"planned_exit": "2026-07-27"}]),
        today,
    )
    assert not session._journal_has_due_exit_plan(
        FakeJournal([{"planned_exit": "2026-08-03"}]),
        today,
    )
    assert session._journal_has_due_exit_plan(
        FakeJournal([{"planned_exit": "not-a-date"}]),
        today,
    )


def test_single_runner_lock_fails_closed_and_releases():
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / "runner.lock"
        with session._single_runner_lock(path):
            try:
                with session._single_runner_lock(path):
                    raise AssertionError("duplicate runner lock was acquired")
            except session._RunnerLockError as exc:
                assert "already active" in str(exc)
                assert "refusing to start a duplicate" in str(exc)

        # A normally released lock must be immediately reusable.
        with session._single_runner_lock(path):
            pass

        try:
            with session._single_runner_lock(path):
                raise RuntimeError("simulated runner failure")
        except RuntimeError:
            pass
        with session._single_runner_lock(path):
            pass


if __name__ == "__main__":
    test_no_data_and_exceptions_can_retry_until_window_expiry()
    test_scan_retry_cadence_is_bounded()
    test_exit_mark_retries_past_failure_until_a_final_result()
    test_only_due_plans_trigger_every_minute_marking()
    test_single_runner_lock_fails_closed_and_releases()
    print("Options shadow-session tests passed.")
