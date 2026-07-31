"""Guarded supervisor for resumable full historical option acquisition.

This wrapper can only invoke the frozen, full-scope historical experiment.  It
requires reviewed capped-smoke summaries covering CALL, PUT, and an expiry-roll
case; reserves each 5,000-request batch against a persistent daily cap; writes
fresh non-overwriting logs; and stops on authentication, rate-limit, transient
failure circuit-breaker, integrity, or any unexpected error.
"""

from __future__ import annotations

import argparse
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
import traceback
from typing import Any, Mapping, TextIO
from uuid import uuid4

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from experiments.build_mover_option_labels import (
    DAILY_MEMBERSHIP,
    DEFAULT_EVENTS,
    DEFAULT_NETWORK_REQUEST_BUDGET,
    OUT,
    PROCESSING_ORDER,
    UNDERLYING_ROOT,
    _ordered_events,
    _setup_ledger_audit,
    _sha256,
    run as run_option_history,
)
from kronos_dhan.historical_option_dataset import (
    COST_MODEL_POLICY,
    LABEL_ENGINE_VERSION,
    PREREGISTERED_MONEYNESS_VARIANTS,
)


SUPERVISOR_VERSION = "historical_option_batch_supervisor_v1"
FROZEN_REQUEST_BUDGET = 5_000
DEFAULT_DAILY_RESERVATION_CAP = 90_000
IDENTITY_FIELDS = (
    "events_source_sha256",
    "membership_source_sha256",
    "setup_summary_sha256",
    "minute_manifest_sha256",
    "label_engine_version",
    "cost_model_policy",
    "moneyness_variants",
    "source_setup_events_total",
    "processing_order",
)


class Tee:
    def __init__(self, *streams: TextIO):
        self.streams = streams

    def write(self, value: str) -> int:
        for stream in self.streams:
            stream.write(value)
            stream.flush()
        return len(value)

    def flush(self) -> None:
        for stream in self.streams:
            stream.flush()


def _identity(summary: Mapping[str, Any]) -> dict[str, Any]:
    return {field: summary.get(field) for field in IDENTITY_FIELDS}


def _identity_hash(identity: Mapping[str, Any]) -> str:
    payload = json.dumps(
        dict(identity),
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    return hashlib.sha256(payload).hexdigest()


def validate_reviewed_smokes(
    summaries: list[Mapping[str, Any]],
) -> dict[str, Any]:
    """Validate capped acquisition evidence before any full-scope call."""

    if not summaries:
        raise ValueError("at least one reviewed smoke summary is required")
    option_types: set[str] = set()
    expiry_roll_rows = 0
    identities: list[dict[str, Any]] = []
    for number, summary in enumerate(summaries, 1):
        prefix = f"smoke {number}"
        checks = {
            "complete": summary.get("status") == "complete",
            "actual_acquisition": summary.get("plan_only") is False,
            "capped": summary.get("max_events") is not None,
            "not_full": summary.get("full_history_confirmed") is False,
            "filtered": summary.get("selection_filters_active") is True,
            "ledger_final": summary.get("setup_ledger_final") is True,
            "historical_only": (
                summary.get("historical_endpoint_only") is True
            ),
            "no_live_or_orders": (
                summary.get("orders_or_live_quotes_used") is False
            ),
            "all_variants_processed": int(
                summary.get("label_variants_processed", -1)
            )
            == int(summary.get("label_variants_requested", -2)),
            "at_least_one_complete_archive_label": int(
                dict(summary.get("archive_status_counts", {})).get(
                    "complete",
                    0,
                )
            )
            > 0,
            "at_least_one_path_labeled": int(
                summary.get("path_labeled_rows", 0)
            )
            > 0,
            "frozen_variants": tuple(summary.get("moneyness_variants", ()))
            == PREREGISTERED_MONEYNESS_VARIANTS,
        }
        if not all(checks.values()):
            raise ValueError(
                f"{prefix} is not acceptable reviewed evidence: {checks}"
            )
        option_types.update(
            str(key).upper()
            for key, count in dict(
                summary.get("option_type_counts", {})
            ).items()
            if str(key).upper() in {"CALL", "PUT"} and int(count) > 0
        )
        expiry_roll_rows += int(summary.get("expiry_roll_label_rows", 0))
        identities.append(_identity(summary))
    if not {"CALL", "PUT"}.issubset(option_types):
        raise ValueError(
            "reviewed smokes must include actual CALL and PUT acquisition"
        )
    if expiry_roll_rows < 1:
        raise ValueError(
            "reviewed smokes must include an actual front-expiry roll request"
        )
    if any(identity != identities[0] for identity in identities[1:]):
        raise ValueError("reviewed smoke experiment identities differ")
    return identities[0]


def _current_identity() -> tuple[dict[str, Any], dict[str, Any]]:
    if not DEFAULT_EVENTS.exists():
        raise FileNotFoundError(
            f"final setup event ledger is missing: {DEFAULT_EVENTS}"
        )
    if not DAILY_MEMBERSHIP.exists():
        raise FileNotFoundError(
            f"daily membership history is missing: {DAILY_MEMBERSHIP}"
        )
    events = _ordered_events(pd.read_parquet(DEFAULT_EVENTS))
    ledger_audit = _setup_ledger_audit(DEFAULT_EVENTS, events)
    if not ledger_audit["final"]:
        raise RuntimeError(
            "full acquisition requires the unchanged final setup ledger: "
            f"{ledger_audit}"
        )
    setup_summary = DEFAULT_EVENTS.parent / "summary.json"
    minute_manifest = UNDERLYING_ROOT / "download_manifest.csv"
    identity = {
        "events_source_sha256": _sha256(DEFAULT_EVENTS),
        "membership_source_sha256": _sha256(DAILY_MEMBERSHIP),
        "setup_summary_sha256": _sha256(setup_summary),
        "minute_manifest_sha256": _sha256(minute_manifest),
        "label_engine_version": LABEL_ENGINE_VERSION,
        "cost_model_policy": COST_MODEL_POLICY,
        "moneyness_variants": list(
            PREREGISTERED_MONEYNESS_VARIANTS
        ),
        "source_setup_events_total": int(len(events)),
        "processing_order": PROCESSING_ORDER,
    }
    return identity, ledger_audit


def _load_smoke_summaries(paths: list[Path]) -> list[dict[str, Any]]:
    summaries = []
    for path in paths:
        summaries.append(json.loads(path.read_text(encoding="utf-8")))
    return summaries


def _write_exclusive_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(dict(payload), handle, indent=2, sort_keys=True, default=str)
        handle.write("\n")


def _reserved_today(log_root: Path, local_day: str) -> int:
    reserved = 0
    for path in log_root.glob("reservation_*.json"):
        try:
            row = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            # An unreadable reservation is conservatively one full batch.
            reserved += FROZEN_REQUEST_BUDGET
            continue
        if row.get("local_date") == local_day:
            reserved += int(
                row.get("network_request_budget", FROZEN_REQUEST_BUDGET)
            )
    return reserved


def next_supervisor_action(summary: Mapping[str, Any]) -> str:
    """Return complete, continue_budget, or stop for one batch summary."""

    status = str(summary.get("status", ""))
    if (
        status == "complete"
        and summary.get("full_history_scope_verified") is True
        and int(summary.get("setup_events_requested", -1))
        == int(summary.get("source_setup_events_total", -2))
        and int(summary.get("label_variants_processed", -1))
        == int(summary.get("label_variants_requested", -2))
    ):
        return "complete"
    if status == "paused_request_budget":
        return "continue_budget"
    return "stop"


def supervise(
    *,
    reviewed_smoke_summaries: list[Path],
    smokes_reviewed: bool,
    max_batches: int,
    external_requests_today: int,
    daily_request_cap: int = DEFAULT_DAILY_RESERVATION_CAP,
    log_root: Path | None = None,
) -> dict[str, Any]:
    if not smokes_reviewed:
        raise ValueError("explicit smokes_reviewed=True is required")
    if max_batches < 1:
        raise ValueError("max_batches must be positive")
    if external_requests_today < 0:
        raise ValueError("external_requests_today cannot be negative")
    if daily_request_cap < FROZEN_REQUEST_BUDGET:
        raise ValueError("daily_request_cap is below one frozen batch")
    if DEFAULT_NETWORK_REQUEST_BUDGET != FROZEN_REQUEST_BUDGET:
        raise RuntimeError("builder request budget default drifted")

    smoke_identity = validate_reviewed_smokes(
        _load_smoke_summaries(reviewed_smoke_summaries)
    )
    current_identity, ledger_audit = _current_identity()
    if smoke_identity != current_identity:
        raise RuntimeError(
            "current frozen experiment differs from reviewed smokes: "
            f"smoke={smoke_identity} current={current_identity}"
        )
    identity_hash = _identity_hash(current_identity)
    logs = Path(log_root or (OUT / "supervisor_logs"))
    logs.mkdir(parents=True, exist_ok=True)
    local_day = datetime.now().astimezone().date().isoformat()
    batch_records: list[dict[str, Any]] = []
    terminal_status = "paused_max_batches"

    for batch_number in range(1, max_batches + 1):
        batch_identity, batch_ledger_audit = _current_identity()
        if (
            batch_identity != current_identity
            or not batch_ledger_audit["final"]
        ):
            terminal_status = "stopped_experiment_identity_drift"
            break
        reserved_before = _reserved_today(logs, local_day)
        if (
            external_requests_today
            + reserved_before
            + FROZEN_REQUEST_BUDGET
            > daily_request_cap
        ):
            terminal_status = "paused_daily_request_reservation_cap"
            break
        suffix = (
            f"{datetime.now().astimezone():%Y%m%dT%H%M%S%z}_"
            f"{uuid4().hex}"
        )
        reservation_path = logs / f"reservation_{suffix}.json"
        log_path = logs / f"batch_{suffix}.log"
        summary_copy_path = logs / f"batch_{suffix}.summary.json"
        reservation = {
            "supervisor_version": SUPERVISOR_VERSION,
            "local_date": local_day,
            "batch_number_this_invocation": batch_number,
            "network_request_budget": FROZEN_REQUEST_BUDGET,
            "experiment_identity_sha256": identity_hash,
            "log_path": str(log_path),
            "summary_copy_path": str(summary_copy_path),
        }
        _write_exclusive_json(reservation_path, reservation)

        with log_path.open("x", encoding="utf-8", buffering=1) as log:
            tee_out = Tee(sys.stdout, log)
            tee_err = Tee(sys.stderr, log)
            try:
                with redirect_stdout(tee_out), redirect_stderr(tee_err):
                    summary = run_option_history(
                        events_path=DEFAULT_EVENTS,
                        max_events=None,
                        plan_only=False,
                        full_history_confirmed=True,
                        start_date=None,
                        end_date=None,
                        symbol=None,
                        max_network_requests=FROZEN_REQUEST_BUDGET,
                    )
            except BaseException as exc:
                traceback.print_exc(file=tee_err)
                terminal_status = (
                    "stopped_keyboard_interrupt"
                    if isinstance(exc, KeyboardInterrupt)
                    else "stopped_error"
                )
                batch_records.append(
                    {
                        **reservation,
                        "status": terminal_status,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
                break

        if _identity(summary) != current_identity:
            terminal_status = "stopped_experiment_identity_drift"
        summary_copy = {
            **summary,
            "supervisor_version": SUPERVISOR_VERSION,
            "supervisor_local_date": local_day,
            "supervisor_batch_number": batch_number,
            "supervisor_experiment_identity_sha256": identity_hash,
            "supervisor_log_path": str(log_path),
            "supervisor_reservation_path": str(reservation_path),
        }
        _write_exclusive_json(summary_copy_path, summary_copy)
        batch_records.append(summary_copy)
        if terminal_status == "stopped_experiment_identity_drift":
            break
        action = next_supervisor_action(summary)
        if action == "complete":
            terminal_status = "complete"
            break
        if action != "continue_budget":
            # Auth, rate-limit, retry circuit-breaker, integrity, and every
            # other incomplete status require human review before resuming.
            terminal_status = f"stopped_{summary.get('status', 'unknown')}"
            break

    final = {
        "supervisor_version": SUPERVISOR_VERSION,
        "status": terminal_status,
        "experiment_identity": current_identity,
        "experiment_identity_sha256": identity_hash,
        "setup_ledger_final": bool(ledger_audit["final"]),
        "historical_endpoint_only": True,
        "orders_or_live_quotes_used": False,
        "frozen_network_request_budget_per_batch": (
            FROZEN_REQUEST_BUDGET
        ),
        "daily_request_reservation_cap": daily_request_cap,
        "external_requests_today_declared": external_requests_today,
        "batches_attempted": len(batch_records),
        "batch_records": batch_records,
        "log_root": str(logs),
    }
    final_path = (
        logs
        / (
            "supervisor_final_"
            f"{datetime.now().astimezone():%Y%m%dT%H%M%S%z}_"
            f"{uuid4().hex}.json"
        )
    )
    final["final_summary_path"] = str(final_path)
    _write_exclusive_json(final_path, final)
    return final


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--reviewed-smoke-summary",
        action="append",
        type=Path,
        required=True,
    )
    parser.add_argument("--smokes-reviewed", action="store_true")
    parser.add_argument("--max-batches", type=int, required=True)
    parser.add_argument(
        "--external-requests-today",
        type=int,
        required=True,
        help="historical Dhan requests made today outside this supervisor",
    )
    parser.add_argument(
        "--daily-request-cap",
        type=int,
        default=DEFAULT_DAILY_RESERVATION_CAP,
    )
    parser.add_argument("--log-root", type=Path)
    args = parser.parse_args()
    result = supervise(
        reviewed_smoke_summaries=args.reviewed_smoke_summary,
        smokes_reviewed=args.smokes_reviewed,
        max_batches=args.max_batches,
        external_requests_today=args.external_requests_today,
        daily_request_cap=args.daily_request_cap,
        log_root=args.log_root,
    )
    print(json.dumps(result, indent=2, default=str))
    if result["status"] != "complete":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
