"""One-session live-data shadow runner with no option order capability.

It takes one frozen daily decision, records periodic executable bid/ask marks,
and retries the planned-exit mark until it becomes final or the market closes.
"""

from __future__ import annotations

import math
import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import BinaryIO, Iterator, Sequence

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from kronos_dhan.config import load_config
from kronos_dhan.data import MARKET_CLOSE, now_ist
from kronos_dhan.dhan_client import DhanClient
from kronos_dhan.nse_calendar import (
    CalendarCoverageError,
    is_nse_fno_market_open,
    is_nse_fno_session,
)
from kronos_dhan.option_shadow import (
    ShadowJournal,
    mark_shadow_plans,
    run_shadow_scan,
)

LOCK_PATH = ROOT / "data_cache" / "options_shadow_session.lock"
_RETRYABLE_SCAN_STATUSES = frozenset({"NO_DATA"})
_TERMINAL_SCAN_STATUSES = frozenset(
    {
        "DISABLED",
        "NO_MARKET",
        "NO_WINDOW",
        "DUPLICATE",
        "NO_CAPACITY",
        "NO_TRADE",
        "SHADOW_PLAN",
    }
)
_MIN_SCAN_RETRY_SECONDS = 30.0
_MAX_SCAN_RETRY_SECONDS = 300.0
_DEFAULT_SCAN_RETRY_SECONDS = 60.0


class _RunnerLockError(RuntimeError):
    """Raised when another shadow-session process owns the runner lock."""


def _minute(clock: str) -> int:
    value = pd.Timestamp(str(clock)).time()
    return value.hour * 60 + value.minute


def _bounded_scan_retry_seconds(value: object) -> float:
    """Return a finite retry cadence that cannot hammer the data API."""
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        seconds = _DEFAULT_SCAN_RETRY_SECONDS
    if not math.isfinite(seconds) or seconds <= 0:
        seconds = _DEFAULT_SCAN_RETRY_SECONDS
    return min(
        max(seconds, _MIN_SCAN_RETRY_SECONDS),
        _MAX_SCAN_RETRY_SECONDS,
    )


def _scan_schedule_action(
    *,
    minute: int,
    decision_start: int,
    decision_end: int,
    scan_done: bool,
    monotonic_now: float,
    retry_not_before: float,
) -> str:
    """Choose one deterministic action for the daily scan state machine."""
    if scan_done:
        return "done"
    if minute >= decision_end:
        return "expired"
    if minute < decision_start or monotonic_now < retry_not_before:
        return "wait"
    return "attempt"


def _scan_status_is_terminal(status: object) -> bool:
    """Only NO_DATA is retryable; unknown outcomes fail closed."""
    normalized = str(status).strip().upper()
    return normalized not in _RETRYABLE_SCAN_STATUSES


def _is_final_mark_status(status: object) -> bool:
    normalized = str(status).strip().upper()
    return (
        normalized == "FINAL_MARK"
        or normalized == "MISSED_EXIT_MAX_LOSS"
        or normalized.startswith("FINAL_")
    )


def _all_marks_final(marks: Sequence[dict]) -> bool:
    """An empty result means the journal has no unresolved plan."""
    return not marks or all(
        _is_final_mark_status(mark.get("status")) for mark in marks
    )


def _mark_is_due(
    *,
    minute: int,
    exit_window: int,
    has_due_exit_plan: bool,
) -> bool:
    return minute % 30 == 0 or (
        has_due_exit_plan and minute >= exit_window
    )


def _journal_has_due_exit_plan(
    journal: ShadowJournal,
    session_date,
) -> bool:
    """Whether an unresolved plan must receive its terminal mark today."""
    for row in journal.unresolved_plans(limit=1_001):
        try:
            planned_exit = pd.Timestamp(
                row.get("planned_exit") or row.get("expiry")
            ).date()
        except Exception:
            # A corrupt unresolved row needs the marker's conservative repair
            # path, so keep the high-frequency retry active.
            return True
        if planned_exit <= session_date:
            return True
    return False


def _acquire_os_lock(handle: BinaryIO) -> None:
    handle.seek(0, os.SEEK_END)
    if handle.tell() == 0:
        handle.write(b"\0")
        handle.flush()
        os.fsync(handle.fileno())
    handle.seek(0)
    if os.name == "nt":
        import msvcrt

        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl

        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)


def _release_os_lock(handle: BinaryIO) -> None:
    handle.seek(0)
    if os.name == "nt":
        import msvcrt

        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
    else:
        import fcntl

        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


@contextmanager
def _single_runner_lock(path: Path = LOCK_PATH) -> Iterator[None]:
    """Hold a process-scoped OS lock for the complete market session."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("a+b")
    try:
        try:
            _acquire_os_lock(handle)
        except OSError as exc:
            try:
                handle.seek(1)
                owner = handle.read().decode("utf-8", errors="replace").strip()
            except OSError:
                owner = ""
            detail = f" ({owner})" if owner else ""
            raise _RunnerLockError(
                "another options shadow session runner is already active"
                f"{detail}; refusing to start a duplicate"
            ) from exc

        handle.seek(1)
        handle.truncate()
        handle.write(f"pid={os.getpid()}".encode("utf-8"))
        handle.flush()
        os.fsync(handle.fileno())
        try:
            yield
        finally:
            try:
                _release_os_lock(handle)
            except OSError:
                # Closing the descriptor also releases an OS advisory lock.
                pass
    finally:
        handle.close()


def _run_session(
    cfg: dict,
    client: DhanClient,
    *,
    journal: ShadowJournal | None = None,
) -> None:
    engine = cfg.get("option_engine") or {}
    journal = journal or ShadowJournal()

    session_date = now_ist().date()
    try:
        reviewed_session = is_nse_fno_session(session_date)
    except CalendarCoverageError as exc:
        print(f"session runner stopped fail-closed: {exc}", flush=True)
        return
    if not reviewed_session:
        print(
            f"session runner stopped: {session_date} is not a reviewed NSE "
            "trading session",
            flush=True,
        )
        return
    decision_start = _minute(engine.get("decision_time", "10:15"))
    decision_end = decision_start + int(engine.get("decision_window_minutes", 15))
    exit_window = _minute(engine.get("planned_exit_mark_time", "15:15"))
    scan_retry_seconds = _bounded_scan_retry_seconds(
        engine.get("scan_retry_seconds", _DEFAULT_SCAN_RETRY_SECONDS)
    )
    scan_done = False
    scan_attempts = 0
    retry_not_before = 0.0
    last_mark_minute: str | None = None

    print(
        f"OPTIONS SHADOW SESSION {session_date} (NO ORDER ROUTE) | "
        f"decision={engine.get('decision_time', '10:15')} | "
        f"retry={scan_retry_seconds:.0f}s",
        flush=True,
    )
    while True:
        now = now_ist()
        if now.date() != session_date or now.time() >= MARKET_CLOSE:
            print("session runner finished at market close", flush=True)
            return
        minute = now.hour * 60 + now.minute

        scan_action = _scan_schedule_action(
            minute=minute,
            decision_start=decision_start,
            decision_end=decision_end,
            scan_done=scan_done,
            monotonic_now=time.monotonic(),
            retry_not_before=retry_not_before,
        )
        if scan_action == "attempt":
            scan_attempts += 1
            try:
                result = run_shadow_scan(cfg, client, journal=journal)
                status = str(result["status"]).strip().upper()
                print(
                    f"{now.isoformat()} scan {status} | "
                    f"{result['reason']}",
                    flush=True,
                )
                if _scan_status_is_terminal(status):
                    scan_done = True
                    if status not in _TERMINAL_SCAN_STATUSES:
                        print(
                            f"{now.isoformat()} scan returned unknown status "
                            f"{status!r}; stopping fail-closed",
                            flush=True,
                        )
                else:
                    retry_not_before = (
                        time.monotonic() + scan_retry_seconds
                    )
                    print(
                        f"{now.isoformat()} scan retry scheduled in "
                        f"{scan_retry_seconds:.0f}s",
                        flush=True,
                    )
            except Exception as exc:
                retry_not_before = time.monotonic() + scan_retry_seconds
                print(
                    f"{now.isoformat()} scan ERROR | {exc} | retry in "
                    f"{scan_retry_seconds:.0f}s",
                    flush=True,
                )
        elif scan_action == "expired":
            print(
                "daily decision window expired after "
                f"{scan_attempts} scan attempt(s)",
                flush=True,
            )
            scan_done = True

        minute_key = now.strftime("%Y-%m-%dT%H:%M")
        has_due_exit_plan = _journal_has_due_exit_plan(
            journal, session_date
        )
        if (
            is_nse_fno_market_open(now)
            and _mark_is_due(
                minute=minute,
                exit_window=exit_window,
                has_due_exit_plan=has_due_exit_plan,
            )
            and minute_key != last_mark_minute
        ):
            try:
                marks = mark_shadow_plans(
                    cfg,
                    client,
                    journal=journal,
                    limit=1_000,
                )
                for mark in marks:
                    print(
                        f"{now.isoformat()} mark {mark['status']} "
                        f"decision={mark.get('decision_id', 'n/a')} "
                        f"net={mark.get('net_pnl', 'n/a')}",
                        flush=True,
                    )
            except Exception as exc:
                print(f"{now.isoformat()} mark ERROR | {exc}", flush=True)
            last_mark_minute = minute_key

        time.sleep(30)


def main() -> None:
    cfg = load_config()
    engine = cfg.get("option_engine") or {}
    if str(engine.get("mode", "")).lower() != "shadow":
        raise SystemExit("option_engine.mode must be shadow")

    try:
        with _single_runner_lock():
            client = DhanClient(
                cfg["dhan_client_id"],
                cfg["dhan_access_token"],
            )
            _run_session(cfg, client)
    except _RunnerLockError as exc:
        raise SystemExit(str(exc)) from None


if __name__ == "__main__":
    main()
