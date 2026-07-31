"""Resume the exact frozen historical option supervisor on later local days.

The active supervisor intentionally stops when the local date changes because
its request reservation is date-bound.  This helper waits for that process to
release its OS lock, then starts at most one conservative continuation per new
local day.  It invokes only the already frozen expired rolling-option history
supervisor; live quotes and every order endpoint remain disabled.
"""

from __future__ import annotations

import argparse
import base64
import binascii
from contextlib import contextmanager
from datetime import date, datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Iterator

from dotenv import dotenv_values


ROOT = Path(__file__).resolve().parents[1]
FREEZE_ID = "c481976f42fd267e740cb99a"
RUN_ROOT = (
    ROOT
    / "data_cache"
    / "option_mover"
    / "historical_option_labels"
    / "runs"
    / "run_d7dd4ab256b6dc64428b"
)
FREEZE = RUN_ROOT / f"frozen_plan_provenance_{FREEZE_ID}.json"
SMOKE_SELECTION = RUN_ROOT / "selected_reviewed_smoke_cases.json"
SMOKE_SUMMARIES = (
    ROOT
    / "data_cache"
    / "option_mover"
    / "historical_option_labels"
    / "runs"
)
REVIEWED_SMOKES = (
    SMOKE_SUMMARIES / "run_17a1a5cdbad9fc984e41" / "summary.json",
    SMOKE_SUMMARIES / "run_9569c512393a7e92c4d9" / "summary.json",
    SMOKE_SUMMARIES / "run_89ee9bcf4ab9c1ee6304" / "summary.json",
)
LABEL_ROOT = (
    ROOT / "data_cache" / "option_mover" / "historical_option_labels"
)
FINAL_ROOT = LABEL_ROOT / "frozen_full_runs" / f"freeze_{FREEZE_ID}"
LOCK_PATH = (
    LABEL_ROOT / "frozen_progress" / f"supervisor_{FREEZE_ID}.lock"
)
LOG_ROOT = LABEL_ROOT / "daily_resumer_logs" / f"freeze_{FREEZE_ID}"
SUPERVISOR_LOG_ROOT = (
    LABEL_ROOT / "frozen_supervisor_logs" / f"freeze_{FREEZE_ID}"
)
DEFAULT_STATE = LOG_ROOT / "state.json"

MAX_BATCHES_PER_DAY = 15
REQUESTS_PER_BATCH = 5_000
DAILY_REQUEST_CAP = 90_000
DECLARED_EXTERNAL_REQUESTS = 0
ACCEPTED_SUPERVISOR_STATUSES = {
    "complete",
    "paused_max_batches",
    "paused_daily_request_reservation_cap",
    "paused_local_date_changed_redeclare_external_requests",
    # These pauses finalize no row for the failed request.  They are safe
    # orchestration boundaries: a later local-day invocation reloads config
    # (including a renewed token) and resumes from the same contiguous cursor.
    # Archive-backfill pauses are raised locally before any request when the
    # final requested session is less than three calendar days old.
    "stopped_paused_authentication",
    "stopped_paused_archive_backfill",
    "stopped_paused_rate_limit",
}
# Dhan transiently rejected archive requests at these exact frozen cursors,
# while one immediately reviewed historical-only replay of each identical
# request returned valid rows:
# - 74_320: HCLTECH ATM-1 CALL, 751 rows
# - 138_896: LAURUSLABS ATM CALL, 1,123 rows
# Permit only these incident boundaries to be superseded by a later unchanged
# frozen-supervisor invocation; configuration pauses elsewhere remain fatal.
REVIEWED_TRANSIENT_REQUEST_CONFIGURATION_CURSORS = {74_320, 138_896}
MINIMUM_TOKEN_VALIDITY_SECONDS = 5 * 60


def write_json_atomic(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, default=str),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def restored_last_attempt_date(
    state_path: Path,
    *,
    current_date: date,
) -> date:
    """Recover the last reserved day so helper restarts do not skip a day."""
    if not state_path.is_file():
        return current_date
    try:
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if (
            not isinstance(state, dict)
            or state.get("freeze_id") != FREEZE_ID
        ):
            return current_date
        raw = state.get("last_attempt_date") or state.get("local_date")
        restored = date.fromisoformat(str(raw))
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return current_date
    if restored > current_date:
        raise ValueError(
            "daily resumer state has a future last-attempt date"
        )
    return restored


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def access_token_from_config() -> str:
    """Load the same token source as the supervisor without logging it."""
    environment = os.getenv("DHAN_ACCESS_TOKEN", "").strip()
    if environment:
        return environment
    value = dotenv_values(ROOT / ".env").get("DHAN_ACCESS_TOKEN", "")
    return str(value or "").strip()


def jwt_expiry_epoch(token: str) -> int | None:
    """Read a JWT expiry locally; malformed/opaque tokens are not attempted."""
    try:
        payload = token.split(".")[1]
        padding = "=" * (-len(payload) % 4)
        decoded = base64.urlsafe_b64decode(payload + padding)
        value = json.loads(decoded.decode("utf-8"))
        expiry = value.get("exp")
        return int(expiry) if expiry is not None else None
    except (
        IndexError,
        ValueError,
        TypeError,
        UnicodeDecodeError,
        binascii.Error,
        json.JSONDecodeError,
    ):
        return None


def token_has_minimum_validity(
    token: str,
    *,
    now_epoch: float,
    minimum_validity_seconds: int = MINIMUM_TOKEN_VALIDITY_SECONDS,
) -> bool:
    expiry = jwt_expiry_epoch(token)
    return bool(
        expiry is not None
        and expiry > now_epoch + minimum_validity_seconds
    )


def supervisor_final_is_accepted(payload: dict[str, Any]) -> bool:
    status = payload.get("status")
    reviewed_transient_configuration_pause = bool(
        status == "stopped_paused_request_configuration"
        and payload.get("resume_cursor")
        in REVIEWED_TRANSIENT_REQUEST_CONFIGURATION_CURSORS
    )
    return bool(
        (
            status in ACCEPTED_SUPERVISOR_STATUSES
            or reviewed_transient_configuration_pause
        )
        and payload.get("freeze_id") == FREEZE_ID
        and payload.get("historical_endpoint_only") is True
        and payload.get("orders_or_live_quotes_used") is False
    )


def final_dataset_complete(final_root: Path = FINAL_ROOT) -> bool:
    summary_path = final_root / "summary.json"
    if not summary_path.is_file():
        return False
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    parquet = Path(str(summary.get("manifest_parquet", "")))
    csv = Path(str(summary.get("manifest_csv", "")))
    return bool(
        summary.get("status") == "complete"
        and summary.get("freeze_id") == FREEZE_ID
        and summary.get("rows") == 158_760
        and summary.get("terminal_integrity_audit", {}).get(
            "all_plan_rows_accounted_for"
        )
        is True
        and summary.get("historical_endpoint_only") is True
        and summary.get("orders_or_live_quotes_used") is False
        and parquet.is_file()
        and csv.is_file()
        and file_sha256(parquet)
        == summary.get("manifest_parquet_sha256")
        and file_sha256(csv) == summary.get("manifest_csv_sha256")
    )


@contextmanager
def try_lock(path: Path) -> Iterator[bool]:
    """Briefly probe the supervisor's one-byte Windows lock."""

    import msvcrt

    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("a+b")
    acquired = False
    try:
        handle.seek(0, os.SEEK_END)
        if handle.tell() == 0:
            handle.write(b"0")
            handle.flush()
            os.fsync(handle.fileno())
        handle.seek(0)
        try:
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            acquired = True
        except OSError:
            acquired = False
        yield acquired
    finally:
        if acquired:
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        handle.close()


def supervisor_command() -> list[str]:
    command = [
        sys.executable,
        str(
            ROOT
            / "experiments"
            / "supervise_frozen_mover_option_history.py"
        ),
        "--frozen-plan-audit",
        str(FREEZE),
        "--selected-smoke-cases",
        str(SMOKE_SELECTION),
    ]
    for summary in REVIEWED_SMOKES:
        command.extend(["--reviewed-smoke-summary", str(summary)])
    command.extend(
        [
            "--smokes-reviewed",
            "--max-batches",
            str(MAX_BATCHES_PER_DAY),
            "--external-requests-today",
            str(DECLARED_EXTERNAL_REQUESTS),
            "--daily-request-cap",
            str(DAILY_REQUEST_CAP),
        ]
    )
    return command


def run(
    *,
    state_path: Path = DEFAULT_STATE,
    poll_seconds: int = 60,
) -> dict[str, Any]:
    required = (FREEZE, SMOKE_SELECTION, *REVIEWED_SMOKES)
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"frozen resumer inputs missing: {missing}")
    if (
        MAX_BATCHES_PER_DAY * REQUESTS_PER_BATCH
        + DECLARED_EXTERNAL_REQUESTS
        > DAILY_REQUEST_CAP
    ):
        raise AssertionError("daily frozen reservation exceeds cap")
    if poll_seconds < 10:
        raise ValueError("poll_seconds must be at least 10")

    # The currently active invocation owns today's declaration.  This helper
    # may first act only after the calendar rolls to a later local date.
    last_attempt_date = restored_last_attempt_date(
        state_path,
        current_date=datetime.now().astimezone().date(),
    )
    existing_finals = sorted(
        SUPERVISOR_LOG_ROOT.glob("supervisor_final_*.json"),
        key=lambda path: path.stat().st_mtime_ns,
    )
    # Recheck the newest retained final after a helper restart; older finals
    # are superseded by that record.
    observed_supervisor_finals = set(existing_finals[:-1])
    while True:
        if final_dataset_complete():
            result = {
                "status": "complete",
                "freeze_id": FREEZE_ID,
                "last_attempt_date": last_attempt_date.isoformat(),
                "final_root": str(FINAL_ROOT),
                "historical_endpoint_only": True,
                "orders_or_live_quotes_used": False,
                "updated_at": datetime.now().astimezone().isoformat(),
            }
            write_json_atomic(state_path, result)
            return result

        current_finals = set(
            SUPERVISOR_LOG_ROOT.glob("supervisor_final_*.json")
        )
        stable_new_finals = sorted(
            (
                path
                for path in current_finals.difference(
                    observed_supervisor_finals
                )
                if time.time() - path.stat().st_mtime >= 2.0
            ),
            key=lambda path: path.stat().st_mtime_ns,
        )
        for supervisor_final_path in stable_new_finals:
            try:
                supervisor_final = json.loads(
                    supervisor_final_path.read_text(encoding="utf-8")
                )
            except (OSError, json.JSONDecodeError) as exc:
                result = {
                    "status": "stopped_invalid_observed_supervisor_final",
                    "freeze_id": FREEZE_ID,
                    "last_attempt_date": last_attempt_date.isoformat(),
                    "supervisor_final_path": str(supervisor_final_path),
                    "historical_endpoint_only": True,
                    "orders_or_live_quotes_used": False,
                    "updated_at": (
                        datetime.now().astimezone().isoformat()
                    ),
                }
                write_json_atomic(state_path, result)
                raise RuntimeError(
                    "observed supervisor emitted invalid final JSON"
                ) from exc
            if not supervisor_final_is_accepted(supervisor_final):
                result = {
                    "status": "stopped_observed_supervisor_semantic_failure",
                    "freeze_id": FREEZE_ID,
                    "last_attempt_date": last_attempt_date.isoformat(),
                    "supervisor_status": supervisor_final.get("status"),
                    "supervisor_final_path": str(supervisor_final_path),
                    "historical_endpoint_only": True,
                    "orders_or_live_quotes_used": False,
                    "updated_at": (
                        datetime.now().astimezone().isoformat()
                    ),
                }
                write_json_atomic(state_path, result)
                raise RuntimeError(
                    "observed supervisor returned a semantic failure"
                )
            observed_supervisor_finals.add(supervisor_final_path)

        local_date = datetime.now().astimezone().date()
        if local_date <= last_attempt_date:
            write_json_atomic(
                state_path,
                {
                    "status": "waiting_for_later_local_date",
                    "freeze_id": FREEZE_ID,
                    "last_attempt_date": last_attempt_date.isoformat(),
                    "next_eligible_date": (
                        date.fromordinal(last_attempt_date.toordinal() + 1)
                    ).isoformat(),
                    "daily_reserved_request_maximum": (
                        MAX_BATCHES_PER_DAY * REQUESTS_PER_BATCH
                    ),
                    "daily_request_safety_buffer": (
                        DAILY_REQUEST_CAP
                        - MAX_BATCHES_PER_DAY * REQUESTS_PER_BATCH
                    ),
                    "historical_endpoint_only": True,
                    "orders_or_live_quotes_used": False,
                    "updated_at": datetime.now().astimezone().isoformat(),
                },
            )
            time.sleep(poll_seconds)
            continue

        access_token = access_token_from_config()
        token_expiry = jwt_expiry_epoch(access_token)
        if not token_has_minimum_validity(
            access_token,
            now_epoch=time.time(),
        ):
            write_json_atomic(
                state_path,
                {
                    "status": "waiting_for_valid_access_token",
                    "freeze_id": FREEZE_ID,
                    "last_attempt_date": last_attempt_date.isoformat(),
                    "eligible_local_date": local_date.isoformat(),
                    "token_expiry_epoch": token_expiry,
                    "minimum_token_validity_seconds": (
                        MINIMUM_TOKEN_VALIDITY_SECONDS
                    ),
                    "historical_endpoint_only": True,
                    "orders_or_live_quotes_used": False,
                    "updated_at": datetime.now().astimezone().isoformat(),
                },
            )
            time.sleep(poll_seconds)
            continue

        with try_lock(LOCK_PATH) as available:
            if not available:
                write_json_atomic(
                    state_path,
                    {
                        "status": "waiting_for_active_supervisor",
                        "freeze_id": FREEZE_ID,
                        "local_date": local_date.isoformat(),
                        "historical_endpoint_only": True,
                        "orders_or_live_quotes_used": False,
                        "updated_at": (
                            datetime.now().astimezone().isoformat()
                        ),
                    },
                )
                time.sleep(poll_seconds)
                continue

        last_attempt_date = local_date
        LOG_ROOT.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().astimezone().strftime("%Y%m%dT%H%M%S%z")
        log_path = LOG_ROOT / f"resume_{stamp}.log"
        command = supervisor_command()
        write_json_atomic(
            state_path,
            {
                "status": "running_frozen_historical_continuation",
                "freeze_id": FREEZE_ID,
                "local_date": local_date.isoformat(),
                "last_attempt_date": local_date.isoformat(),
                "log_path": str(log_path),
                "daily_reserved_request_maximum": (
                    MAX_BATCHES_PER_DAY * REQUESTS_PER_BATCH
                ),
                "daily_request_safety_buffer": (
                    DAILY_REQUEST_CAP
                    - MAX_BATCHES_PER_DAY * REQUESTS_PER_BATCH
                ),
                "historical_endpoint_only": True,
                "orders_or_live_quotes_used": False,
                "updated_at": datetime.now().astimezone().isoformat(),
            },
        )
        with log_path.open("x", encoding="utf-8", buffering=1) as log:
            finals_before = set(
                SUPERVISOR_LOG_ROOT.glob("supervisor_final_*.json")
            )
            completed = subprocess.run(
                command,
                cwd=ROOT,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
            )
        if completed.returncode:
            result = {
                "status": "stopped_error",
                "freeze_id": FREEZE_ID,
                "last_attempt_date": local_date.isoformat(),
                "returncode": completed.returncode,
                "log_path": str(log_path),
                "historical_endpoint_only": True,
                "orders_or_live_quotes_used": False,
                "updated_at": datetime.now().astimezone().isoformat(),
            }
            write_json_atomic(state_path, result)
            raise RuntimeError(
                f"frozen daily continuation failed; see {log_path}"
            )
        finals_after = set(
            SUPERVISOR_LOG_ROOT.glob("supervisor_final_*.json")
        )
        new_finals = sorted(
            finals_after.difference(finals_before),
            key=lambda path: path.stat().st_mtime_ns,
        )
        if len(new_finals) != 1:
            result = {
                "status": "stopped_missing_or_ambiguous_supervisor_final",
                "freeze_id": FREEZE_ID,
                "last_attempt_date": local_date.isoformat(),
                "supervisor_final_count": len(new_finals),
                "log_path": str(log_path),
                "historical_endpoint_only": True,
                "orders_or_live_quotes_used": False,
                "updated_at": datetime.now().astimezone().isoformat(),
            }
            write_json_atomic(state_path, result)
            raise RuntimeError(
                "frozen continuation did not emit exactly one final record"
            )
        supervisor_final_path = new_finals[0]
        try:
            supervisor_final = json.loads(
                supervisor_final_path.read_text(encoding="utf-8")
            )
        except (OSError, json.JSONDecodeError) as exc:
            result = {
                "status": "stopped_invalid_supervisor_final",
                "freeze_id": FREEZE_ID,
                "last_attempt_date": local_date.isoformat(),
                "supervisor_final_path": str(supervisor_final_path),
                "log_path": str(log_path),
                "historical_endpoint_only": True,
                "orders_or_live_quotes_used": False,
                "updated_at": datetime.now().astimezone().isoformat(),
            }
            write_json_atomic(state_path, result)
            raise RuntimeError(
                "frozen continuation emitted invalid final JSON"
            ) from exc
        if not supervisor_final_is_accepted(supervisor_final):
            result = {
                "status": "stopped_supervisor_semantic_failure",
                "freeze_id": FREEZE_ID,
                "last_attempt_date": local_date.isoformat(),
                "supervisor_status": supervisor_final.get("status"),
                "supervisor_final_path": str(supervisor_final_path),
                "log_path": str(log_path),
                "historical_endpoint_only": True,
                "orders_or_live_quotes_used": False,
                "updated_at": datetime.now().astimezone().isoformat(),
            }
            write_json_atomic(state_path, result)
            raise RuntimeError(
                "frozen supervisor returned a non-accepted semantic status"
            )
        observed_supervisor_finals.add(supervisor_final_path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--state", type=Path, default=DEFAULT_STATE)
    parser.add_argument("--poll-seconds", type=int, default=60)
    args = parser.parse_args()
    result = run(
        state_path=args.state,
        poll_seconds=args.poll_seconds,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
