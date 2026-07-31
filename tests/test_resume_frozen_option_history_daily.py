from __future__ import annotations

from datetime import date
import base64
import hashlib
import json

from experiments.resume_frozen_option_history_daily import (
    DAILY_REQUEST_CAP,
    DECLARED_EXTERNAL_REQUESTS,
    FREEZE,
    MAX_BATCHES_PER_DAY,
    REQUESTS_PER_BATCH,
    REVIEWED_SMOKES,
    SMOKE_SELECTION,
    FREEZE_ID,
    final_dataset_complete,
    jwt_expiry_epoch,
    restored_last_attempt_date,
    supervisor_final_is_accepted,
    supervisor_command,
    token_has_minimum_validity,
)


def _jwt_with_expiry(expiry: int) -> str:
    payload = base64.urlsafe_b64encode(
        json.dumps({"exp": expiry}).encode("utf-8")
    ).decode("ascii").rstrip("=")
    return f"header.{payload}.signature"


def test_daily_resumer_preserves_frozen_historical_scope() -> None:
    command = supervisor_command()
    rendered = " ".join(command)
    assert str(FREEZE) in command
    assert str(SMOKE_SELECTION) in command
    assert all(str(path) in command for path in REVIEWED_SMOKES)
    assert "--smokes-reviewed" in command
    assert "--max-batches" in command
    assert "--daily-request-cap" in command
    assert "order" not in rendered.lower()
    assert "live" not in rendered.lower()
    assert (
        MAX_BATCHES_PER_DAY * REQUESTS_PER_BATCH
        + DECLARED_EXTERNAL_REQUESTS
        <= DAILY_REQUEST_CAP
    )
    assert DAILY_REQUEST_CAP - MAX_BATCHES_PER_DAY * REQUESTS_PER_BATCH == 15_000


def test_daily_resumer_restores_prior_attempt_across_restart(
    tmp_path,
) -> None:
    state = tmp_path / "state.json"
    state.write_text(
        json.dumps(
            {
                "freeze_id": FREEZE_ID,
                "status": "waiting_for_later_local_date",
                "last_attempt_date": "2026-07-29",
            }
        ),
        encoding="utf-8",
    )
    assert restored_last_attempt_date(
        state,
        current_date=date(2026, 7, 30),
    ) == date(2026, 7, 29)


def test_daily_resumer_recovers_running_day_and_ignores_other_freeze(
    tmp_path,
) -> None:
    state = tmp_path / "state.json"
    state.write_text(
        json.dumps(
            {
                "freeze_id": FREEZE_ID,
                "status": "running_frozen_historical_continuation",
                "local_date": "2026-07-30",
            }
        ),
        encoding="utf-8",
    )
    assert restored_last_attempt_date(
        state,
        current_date=date(2026, 7, 30),
    ) == date(2026, 7, 30)
    state.write_text(
        json.dumps(
            {
                "freeze_id": "different",
                "last_attempt_date": "2026-07-29",
            }
        ),
        encoding="utf-8",
    )
    assert restored_last_attempt_date(
        state,
        current_date=date(2026, 7, 30),
    ) == date(2026, 7, 30)


def test_final_dataset_readiness_verifies_both_manifest_hashes(
    tmp_path,
) -> None:
    parquet = tmp_path / "manifest.parquet"
    csv = tmp_path / "manifest.csv"
    parquet.write_bytes(b"parquet")
    csv.write_bytes(b"csv")
    summary = {
        "status": "complete",
        "freeze_id": FREEZE_ID,
        "rows": 158_760,
        "terminal_integrity_audit": {
            "all_plan_rows_accounted_for": True
        },
        "historical_endpoint_only": True,
        "orders_or_live_quotes_used": False,
        "manifest_parquet": str(parquet),
        "manifest_parquet_sha256": hashlib.sha256(
            parquet.read_bytes()
        ).hexdigest(),
        "manifest_csv": str(csv),
        "manifest_csv_sha256": hashlib.sha256(
            csv.read_bytes()
        ).hexdigest(),
    }
    (tmp_path / "summary.json").write_text(
        json.dumps(summary),
        encoding="utf-8",
    )
    assert final_dataset_complete(tmp_path)
    csv.write_bytes(b"tampered")
    assert not final_dataset_complete(tmp_path)


def test_daily_resumer_rejects_semantic_supervisor_failure() -> None:
    accepted = {
        "status": "paused_max_batches",
        "freeze_id": FREEZE_ID,
        "historical_endpoint_only": True,
        "orders_or_live_quotes_used": False,
    }
    assert supervisor_final_is_accepted(accepted)
    assert supervisor_final_is_accepted(
        {**accepted, "status": "stopped_paused_authentication"}
    )
    assert supervisor_final_is_accepted(
        {**accepted, "status": "stopped_paused_rate_limit"}
    )
    assert supervisor_final_is_accepted(
        {**accepted, "status": "stopped_paused_archive_backfill"}
    )
    assert supervisor_final_is_accepted(
        {
            **accepted,
            "status": "stopped_paused_request_configuration",
            "resume_cursor": 74_320,
        }
    )
    assert supervisor_final_is_accepted(
        {
            **accepted,
            "status": "stopped_paused_request_configuration",
            "resume_cursor": 138_896,
        }
    )
    assert not supervisor_final_is_accepted(
        {
            **accepted,
            "status": "stopped_paused_request_configuration",
            "resume_cursor": 74_321,
        }
    )
    assert not supervisor_final_is_accepted(
        {
            **accepted,
            "status": "stopped_paused_request_configuration",
            "resume_cursor": 138_897,
        }
    )
    assert not supervisor_final_is_accepted(
        {**accepted, "status": "stopped_error"}
    )
    assert not supervisor_final_is_accepted(
        {**accepted, "orders_or_live_quotes_used": True}
    )


def test_daily_resumer_requires_locally_valid_unexpired_jwt() -> None:
    token = _jwt_with_expiry(10_000)
    assert jwt_expiry_epoch(token) == 10_000
    assert token_has_minimum_validity(token, now_epoch=9_000)
    assert not token_has_minimum_validity(token, now_epoch=9_800)
    assert not token_has_minimum_validity("", now_epoch=9_000)
    assert not token_has_minimum_validity("opaque", now_epoch=9_000)
