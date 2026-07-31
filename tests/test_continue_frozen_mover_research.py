from __future__ import annotations

import json
import hashlib
from pathlib import Path

from experiments.continue_frozen_mover_research import (
    direction_ready,
    feature_ready,
    option_labels_ready,
    replay_ready,
    terminal_checkpoint_audit_ready,
    terminal_option_audit_ready,
)


def _write(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def test_feature_ready_requires_complete_exact_historical_scope(
    tmp_path: Path,
) -> None:
    fingerprint = "a" * 64
    _write(
        tmp_path / "experiment.json",
        {
            "experiment_fingerprint": fingerprint,
            "live_or_order_endpoints_used": False,
            "future_setup_or_option_data_used": False,
        },
    )
    _write(
        tmp_path / "summary.json",
        {
            "status": "complete",
            "output_rows": 40_631,
            "unique_checkpoint_candidate_ids": 40_631,
            "experiment_fingerprint": fingerprint,
            "live_or_order_endpoints_used": False,
        },
    )
    assert feature_ready(tmp_path)
    summary = json.loads((tmp_path / "summary.json").read_text())
    summary["output_rows"] -= 1
    _write(tmp_path / "summary.json", summary)
    assert not feature_ready(tmp_path)


def test_option_labels_ready_requires_manifest_and_no_orders(
    tmp_path: Path,
) -> None:
    manifest = tmp_path / "manifest.parquet"
    csv = tmp_path / "manifest.csv"
    manifest.write_bytes(b"immutable-test")
    csv.write_bytes(b"immutable-csv-test")
    _write(
        tmp_path / "summary.json",
        {
            "status": "complete",
            "freeze_id": "c481976f42fd267e740cb99a",
            "rows": 158_760,
            "manifest_parquet": str(manifest),
            "manifest_parquet_sha256": hashlib.sha256(
                manifest.read_bytes()
            ).hexdigest(),
            "manifest_csv": str(csv),
            "manifest_csv_sha256": hashlib.sha256(
                csv.read_bytes()
            ).hexdigest(),
            "terminal_integrity_audit": {
                "all_plan_rows_accounted_for": True
            },
            "historical_endpoint_only": True,
            "orders_or_live_quotes_used": False,
        },
    )
    assert option_labels_ready(tmp_path)
    summary = json.loads((tmp_path / "summary.json").read_text())
    summary["orders_or_live_quotes_used"] = True
    _write(tmp_path / "summary.json", summary)
    assert not option_labels_ready(tmp_path)


def test_direction_and_replay_readiness_are_fail_closed(
    tmp_path: Path,
) -> None:
    direction = tmp_path / "direction"
    short_predictions = direction / "oos_predictions_short_15m.parquet"
    medium_predictions = direction / "oos_predictions_medium_60m.parquet"
    short_predictions.parent.mkdir(parents=True, exist_ok=True)
    short_predictions.write_bytes(b"short")
    medium_predictions.write_bytes(b"medium")
    _write(
        direction / "summary.json",
        {
            "status": "complete_research_only",
            "fair_kronos_evaluation_cutoff_verified": True,
            "common_support_challenger_selection_verified": True,
            "builder_realized_columns_used": False,
            "live_or_order_endpoints_used": False,
            "labels": {
                "short_15m": {"horizon_minutes": 15},
                "medium_60m": {"horizon_minutes": 60},
            },
            "artifacts": {
                "oos_predictions_by_label": {
                    "short_15m": str(short_predictions),
                    "medium_60m": str(medium_predictions),
                }
            },
        },
    )
    assert direction_ready(direction)
    summary = json.loads((direction / "summary.json").read_text())
    del summary["artifacts"]["oos_predictions_by_label"]["short_15m"]
    _write(direction / "summary.json", summary)
    assert not direction_ready(direction)

    replay = tmp_path / "replay"
    for name in (
        "promotion_gates.parquet",
        "policy_trial_inventory.json",
        "global_trial_inventory.json",
        "search_adjusted_sharpe.json",
        "frozen_fold_policies.parquet",
        "test_portfolio_accepted.parquet",
        "test_trade_cadence_by_session.parquet",
    ):
        (replay / name).parent.mkdir(parents=True, exist_ok=True)
        (replay / name).write_bytes(b"artifact")
    replay_summary = {
        "status": "historical_research_only",
        "promotion_verdict": "REJECT",
        "promotion_all_gates_pass": False,
        "promotion_gate_count": 18,
        "promotion_gate_pass_count": 17,
        "input_artifact_audit": {
            "directional_horizon": "short_15m"
        },
        "global_trial_inventory_status": "verified",
        "global_trial_inventory_sha256": "a" * 64,
        "required_minimum_daily_trades": 3,
        "no_forced_trade_policy": True,
        "promotion_target": "no_order_shadow_only",
        "live_promotion_authorized": False,
        "live_or_broker_api_used": False,
    }
    _write(replay / "summary.json", replay_summary)
    assert replay_ready(replay, expected_label="short_15m")
    assert not replay_ready(replay, expected_label="medium_60m")
    replay_summary["promotion_verdict"] = "PROMOTE"
    _write(replay / "summary.json", replay_summary)
    assert not replay_ready(replay)


def test_terminal_prefix_audits_require_full_scope(tmp_path: Path) -> None:
    checkpoint = tmp_path / "checkpoint.json"
    _write(
        checkpoint,
        {
            "status": "pass",
            "snapshot": {
                "completed_batches": 5_190,
                "total_expected_batches": 5_190,
                "completed_rows": 40_631,
                "total_expected_rows": 40_631,
            },
        },
    )
    assert terminal_checkpoint_audit_ready(checkpoint)
    value = json.loads(checkpoint.read_text())
    value["snapshot"]["completed_batches"] -= 1
    _write(checkpoint, value)
    assert not terminal_checkpoint_audit_ready(checkpoint)

    option = tmp_path / "option.json"
    _write(
        option,
        {
            "status": "pass",
            "progress_snapshot": {
                "finalized_rows": 158_760,
                "missing_label_files": 0,
                "label_hash_failures": 0,
            },
        },
    )
    assert terminal_option_audit_ready(option)
    value = json.loads(option.read_text())
    value["progress_snapshot"]["finalized_rows"] -= 1
    _write(option, value)
    assert not terminal_option_audit_ready(option)
