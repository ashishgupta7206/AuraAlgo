from __future__ import annotations

import json

import pandas as pd
import pytest

from experiments.select_mover_option_smoke_cases import select_smoke_cases
from experiments.supervise_mover_option_history import (
    next_supervisor_action,
    validate_reviewed_smokes,
)


def _summary(**updates):
    row = {
        "status": "complete",
        "plan_only": False,
        "max_events": 1,
        "full_history_confirmed": False,
        "selection_filters_active": True,
        "setup_ledger_final": True,
        "historical_endpoint_only": True,
        "orders_or_live_quotes_used": False,
        "label_variants_processed": 2,
        "label_variants_requested": 2,
        "archive_status_counts": {"complete": 2},
        "path_labeled_rows": 2,
        "moneyness_variants": ["ATM", "ITM1"],
        "option_type_counts": {"CALL": 2},
        "expiry_roll_label_rows": 0,
        "events_source_sha256": "events",
        "membership_source_sha256": "membership",
        "setup_summary_sha256": "setups",
        "minute_manifest_sha256": "minutes",
        "label_engine_version": "engine",
        "cost_model_policy": "costs",
        "source_setup_events_total": 100,
        "processing_order": "security_local",
    }
    row.update(updates)
    return row


def test_reviewed_smokes_require_both_sides_and_expiry_roll():
    identity = validate_reviewed_smokes(
        [
            _summary(),
            _summary(
                option_type_counts={"PUT": 2},
                expiry_roll_label_rows=2,
            ),
        ]
    )
    assert identity["events_source_sha256"] == "events"

    with pytest.raises(ValueError, match="CALL and PUT"):
        validate_reviewed_smokes([_summary(expiry_roll_label_rows=1)])
    with pytest.raises(ValueError, match="expiry roll"):
        validate_reviewed_smokes(
            [_summary(), _summary(option_type_counts={"PUT": 2})]
        )


def test_supervisor_only_repeats_request_budget_pause():
    complete = {
        "status": "complete",
        "full_history_scope_verified": True,
        "setup_events_requested": 10,
        "source_setup_events_total": 10,
        "label_variants_processed": 20,
        "label_variants_requested": 20,
    }
    assert next_supervisor_action(complete) == "complete"
    assert (
        next_supervisor_action({"status": "paused_request_budget"})
        == "continue_budget"
    )
    for status in (
        "paused_authentication",
        "paused_rate_limit",
        "paused_retryable_failure_circuit_breaker",
        "paused_archive_backfill",
        "incomplete_retryable",
    ):
        assert next_supervisor_action({"status": status}) == "stop"


def test_no_network_plan_selects_exact_call_put_and_roll_cases(tmp_path):
    rows = []
    for setup_id, option_type, roll in (
        ("CALL-ID", "CALL", False),
        ("PUT-ID", "PUT", False),
        ("ROLL-ID", "CALL", True),
    ):
        for variant in ("ATM", "ITM1"):
            rows.append(
                {
                    "setup_candidate_id": setup_id,
                    "moneyness_variant": variant,
                    "option_type": option_type,
                    "symbol": "ABC",
                    "signal_time": pd.Timestamp("2026-01-05 10:00"),
                    "archive_status": "planned",
                    "request_crosses_front_expiry": roll,
                }
            )
    manifest = tmp_path / "manifest.parquet"
    pd.DataFrame(rows).to_parquet(manifest, index=False)
    (tmp_path / "summary.json").write_text(
        json.dumps(
            {
                "status": "plan_only",
                "plan_only": True,
                "full_history_scope_verified": True,
                "setup_ledger_final": True,
                "historical_endpoint_only": True,
                "orders_or_live_quotes_used": False,
                "label_variants_processed": 6,
                "label_variants_requested": 6,
            }
        )
    )

    selected = select_smoke_cases(manifest)

    assert [row["setup_candidate_id"] for row in selected["cases"]] == [
        "CALL-ID",
        "PUT-ID",
        "ROLL-ID",
    ]
    assert all(
        "--max-network-requests 28" in row["command"]
        for row in selected["cases"]
    )

    preferred = select_smoke_cases(
        manifest,
        preferred_setup_candidate_ids=[
            "ROLL-ID",
            "CALL-ID",
            "PUT-ID",
        ],
    )
    assert [
        row["setup_candidate_id"] for row in preferred["cases"]
    ] == ["ROLL-ID", "CALL-ID", "PUT-ID"]
    assert preferred["selection_policy"].startswith("explicit reviewed")

    with pytest.raises(ValueError, match="must cover CALL and PUT"):
        select_smoke_cases(
            manifest,
            preferred_setup_candidate_ids=["CALL-ID", "ROLL-ID"],
        )
