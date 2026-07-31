from __future__ import annotations

import ast
import inspect
import json
from pathlib import Path

import pandas as pd
import numpy as np

from kronos_dhan.historical_mover_replay import (
    evaluate_historical_promotion_gates,
)
from experiments.audit_frozen_pipeline_capability_boundary import (
    CAPABILITY_SOURCE_PATHS,
)
from experiments.audit_frozen_pipeline_verdict import (
    EXPECTED_GATES,
    REQUIRED_AUDITS,
    _direction_summary_audit,
    _option_summary_audit,
    _replay_audit,
    build_report,
    canonical_sha256,
    run,
    sha256,
)


def test_final_verdict_contract_contains_exact_18_gates() -> None:
    assert len(EXPECTED_GATES) == 18
    assert "global_search_adjusted_probability" in EXPECTED_GATES
    assert "minimum_daily_trade_cadence" in EXPECTED_GATES
    assert "forecast_stale_setup_rejection" in EXPECTED_GATES


def test_final_auditor_gate_contract_matches_replay_engine() -> None:
    tree = ast.parse(
        inspect.getsource(evaluate_historical_promotion_gates)
    )
    emitted = {
        str(call.args[0].value)
        for call in ast.walk(tree)
        if isinstance(call, ast.Call)
        and isinstance(call.func, ast.Name)
        and call.func.id in {"add_numeric", "add_status"}
        and call.args
        and isinstance(call.args[0], ast.Constant)
        and isinstance(call.args[0].value, str)
    }
    assert emitted == EXPECTED_GATES


def test_final_report_never_claims_live_authorization() -> None:
    result = {
        "promotion_verdict": "REJECT",
        "structural_audits": {"status": "pass"},
        "direction": {"status": "pass"},
        "option_labels": {"status": "pass"},
        "replays": {
            "medium_60m": {
                "promotion_verdict": "REJECT",
                "failed_gates": [{"gate": "signal_option_label_coverage"}],
                "metrics": {
                    "outer_test_portfolio_accepted": 0,
                    "outer_test_signal_counterfactual_coverage": 0.2,
                    "total_net_r": 0.0,
                    "total_net_pnl_rupees": 0.0,
                    "max_drawdown_pct": 0.0,
                },
            }
        },
    }
    report = build_report(result)
    assert "**Verdict:** `REJECT`" in report
    assert "Live trading authorized: **No**" in report
    assert "Order endpoints authorized: **No**" in report


def test_direction_completion_requires_both_preregistered_horizons(
    tmp_path,
) -> None:
    artifact_names = (
        "oos_predictions",
        "fold_metrics",
        "reliability",
        "validation_leaderboard",
        "directional_trial_inventory",
        "metrics",
        "feature_audit",
        "exact_clock_label_audit",
    )
    artifacts = {}
    for name in artifact_names:
        path = tmp_path / name
        if name != "directional_trial_inventory":
            path.write_bytes(b"audit")
        artifacts[name] = str(path)
    directional_inventory = {
        "evaluation_fingerprint": "evaluation",
        "status": "verified",
    }
    directional_inventory["inventory_sha256"] = canonical_sha256(
        directional_inventory
    )
    (tmp_path / "directional_trial_inventory").write_text(
        json.dumps(directional_inventory),
        encoding="utf-8",
    )
    minute_identity = "m" * 64
    entry_fingerprint = "e" * 64
    context_fingerprint = "c" * 64
    for artifact_name, payload in (
        (
            "minute_store_provenance",
            {
                "identity_verified": True,
                "minute_store_identity_sha256": minute_identity,
            },
        ),
        (
            "entry_validation_provenance",
            {
                "status": "verified",
                "entry_validation_fingerprint": entry_fingerprint,
            },
        ),
        (
            "context_audit_provenance",
            {
                "status": "verified",
                "context_audit_fingerprint": context_fingerprint,
            },
        ),
    ):
        path = tmp_path / artifact_name
        path.write_text(json.dumps(payload), encoding="utf-8")
        artifacts[artifact_name] = str(path)
    (tmp_path / "source_provenance.json").write_text(
        json.dumps(
            {
                "experiment_fingerprint_verified": True,
                "experiment_fingerprint": "source-experiment",
                "canonical_source_sha256": "s" * 64,
                "source_grain": "checkpoint_candidate",
                "canonical_rows": 40_631,
            }
        ),
        encoding="utf-8",
    )
    short = tmp_path / "short.parquet"
    medium = tmp_path / "medium.parquet"
    short.write_bytes(b"short")
    medium.write_bytes(b"medium")
    artifacts["oos_predictions_by_label"] = {
        "short_15m": str(short),
        "medium_60m": str(medium),
    }
    summary = {
        "status": "complete_research_only",
        "fair_kronos_evaluation_cutoff_verified": True,
        "evaluation_start_date": "2024-07-01",
        "label_engine": "exact-clock",
        "builder_realized_columns_used": False,
        "common_support_challenger_selection_verified": True,
        "evaluation_fingerprint": "evaluation",
        "source_experiment_fingerprint": "source-experiment",
        "canonical_source_sha256": "s" * 64,
        "minute_store_identity_sha256": minute_identity,
        "entry_validation_fingerprint": entry_fingerprint,
        "context_audit_fingerprint": context_fingerprint,
        "directional_trial_inventory_sha256": (
            directional_inventory["inventory_sha256"]
        ),
        "labels": {
            "short_15m": {"horizon_minutes": 15},
            "medium_60m": {"horizon_minutes": 60},
        },
        "artifacts": artifacts,
        "live_or_order_endpoints_used": False,
    }
    assert _direction_summary_audit(summary)["status"] == "pass"
    del summary["labels"]["short_15m"]
    assert _direction_summary_audit(summary)["status"] == "fail"


def test_replay_audit_uses_writer_artifact_names(
    tmp_path,
    monkeypatch,
) -> None:
    import pandas as pd

    gates = pd.DataFrame(
        {
            "gate": sorted(EXPECTED_GATES),
            "passed": [False] + [True] * 17,
            "observed_numeric": [0.0] * 18,
            "observed_text": [""] * 18,
            "threshold_numeric": [0.0] * 18,
        }
    )
    gate_path = tmp_path / "promotion_gates.parquet"
    gate_path.write_bytes(b"gate-placeholder")
    monkeypatch.setattr(
        "experiments.audit_frozen_pipeline_verdict.pd.read_parquet",
        lambda path: gates,
    )
    policy_records = [
        {"policy_id": "p2", "threshold": 0.6},
        {"policy_id": "p1", "threshold": 0.5},
    ]
    (tmp_path / "policy_trial_inventory.json").write_text(
        json.dumps(
            {
                "unique_policy_variants": 2,
                "policies": policy_records,
            }
        ),
        encoding="utf-8",
    )
    sorted_policy_records = sorted(
        policy_records,
        key=lambda row: row["policy_id"],
    )
    for name in (
        "frozen_fold_policies.parquet",
        "test_portfolio_accepted.parquet",
        "test_trade_cadence_by_session.parquet",
    ):
        (tmp_path / name).write_bytes(b"artifact")
    directional_hash = "d" * 64
    global_inventory = {
        "status": "verified",
        "selected_directional_horizon": "short_15m",
        "directional_inventory_sha256": directional_hash,
        "upstream_unique_variant_count": 3,
        "downstream_unique_policy_variants": 2,
        "downstream_policy_grid_sha256": canonical_sha256(
            sorted_policy_records
        ),
        "combined_search_path_count": 6,
    }
    global_inventory["inventory_sha256"] = canonical_sha256(
        global_inventory
    )
    (tmp_path / "global_trial_inventory.json").write_text(
        json.dumps(global_inventory),
        encoding="utf-8",
    )
    (tmp_path / "search_adjusted_sharpe.json").write_text(
        json.dumps(
            {
                "global_trial_inventory_sha256": (
                    global_inventory["inventory_sha256"]
                ),
                "global_combined_search_path_count": 6,
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "summary.json").write_text(
        json.dumps(
            {
                "status": "historical_research_only",
                "promotion_verdict": "REJECT",
                "promotion_all_gates_pass": False,
                "promotion_gate_count": 18,
                "promotion_gate_pass_count": 17,
                "input_artifact_audit": {
                    "status": "complete_inputs_verified",
                    "full_history_scope_verified": True,
                    "directional_horizon": "short_15m",
                    "directional_trial_inventory_sha256": (
                        directional_hash
                    ),
                    "prediction_sha256": "p" * 64,
                    "option_label_sha256": "o" * 64,
                },
                "global_trial_inventory_status": "verified",
                "global_trial_inventory_sha256": (
                    global_inventory["inventory_sha256"]
                ),
                "required_minimum_daily_trades": 3,
                "no_forced_trade_policy": True,
                "promotion_target": "no_order_shadow_only",
                "live_promotion_authorized": False,
                "live_or_broker_api_used": False,
                "outer_test_portfolio_accepted": 0,
                "portfolio": {},
            }
        ),
        encoding="utf-8",
    )
    assert _replay_audit("short_15m", tmp_path)["status"] == "pass"
    assert (
        _replay_audit(
            "short_15m",
            tmp_path,
            expected_prediction_sha256="x" * 64,
        )["status"]
        == "fail"
    )
    policy_records[0]["threshold"] = 0.99
    (tmp_path / "policy_trial_inventory.json").write_text(
        json.dumps(
            {
                "unique_policy_variants": 2,
                "policies": policy_records,
            }
        ),
        encoding="utf-8",
    )
    assert _replay_audit("short_15m", tmp_path)["status"] == "fail"


def test_full_completion_audit_accepts_evidence_complete_reject(
    tmp_path,
    monkeypatch,
) -> None:
    audit_root = tmp_path / "audits"
    audit_root.mkdir()
    for name in REQUIRED_AUDITS:
        payload = {"status": "pass"}
        if name == "running_checkpoint_kronos_audit.json":
            payload["snapshot"] = {
                "completed_batches": 5_190,
                "total_expected_batches": 5_190,
                "completed_rows": 40_631,
                "total_expected_rows": 40_631,
            }
        if name == "frozen_option_plan_progress_audit.json":
            payload["progress_snapshot"] = {
                "finalized_rows": 158_760,
                "missing_label_files": 0,
                "label_hash_failures": 0,
            }
        if name == "frozen_pipeline_capability_audit.json":
            payload["source_hashes"] = {
                str(path): sha256(path)
                for path in CAPABILITY_SOURCE_PATHS
            }
        (audit_root / name).write_text(
            json.dumps(payload),
            encoding="utf-8",
        )

    direction_root = tmp_path / "direction"
    direction_root.mkdir()
    direction_artifacts = {}
    for name in (
        "oos_predictions",
        "fold_metrics",
        "reliability",
        "validation_leaderboard",
        "metrics",
        "feature_audit",
        "exact_clock_label_audit",
    ):
        path = direction_root / name
        path.write_bytes(b"direction")
        direction_artifacts[name] = str(path)
    directional_inventory = {
        "status": "verified",
        "evaluation_fingerprint": "evaluation",
    }
    directional_inventory["inventory_sha256"] = canonical_sha256(
        directional_inventory
    )
    directional_inventory_path = (
        direction_root / "directional_trial_inventory.json"
    )
    directional_inventory_path.write_text(
        json.dumps(directional_inventory),
        encoding="utf-8",
    )
    direction_artifacts["directional_trial_inventory"] = str(
        directional_inventory_path
    )
    minute_identity = "m" * 64
    entry_fingerprint = "e" * 64
    context_fingerprint = "c" * 64
    for artifact_name, payload in (
        (
            "minute_store_provenance",
            {
                "identity_verified": True,
                "minute_store_identity_sha256": minute_identity,
            },
        ),
        (
            "entry_validation_provenance",
            {
                "status": "verified",
                "entry_validation_fingerprint": entry_fingerprint,
            },
        ),
        (
            "context_audit_provenance",
            {
                "status": "verified",
                "context_audit_fingerprint": context_fingerprint,
            },
        ),
    ):
        path = direction_root / f"{artifact_name}.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        direction_artifacts[artifact_name] = str(path)
    (direction_root / "source_provenance.json").write_text(
        json.dumps(
            {
                "experiment_fingerprint_verified": True,
                "experiment_fingerprint": "source-experiment",
                "canonical_source_sha256": "s" * 64,
                "source_grain": "checkpoint_candidate",
                "canonical_rows": 40_631,
            }
        ),
        encoding="utf-8",
    )
    prediction_map = {}
    for label in ("short_15m", "medium_60m"):
        path = direction_root / f"{label}.parquet"
        path.write_bytes(label.encode())
        prediction_map[label] = str(path)
    direction_artifacts["oos_predictions_by_label"] = prediction_map
    direction_summary = {
        "status": "complete_research_only",
        "evaluation_fingerprint": "evaluation",
        "source_experiment_fingerprint": "source-experiment",
        "canonical_source_sha256": "s" * 64,
        "minute_store_identity_sha256": minute_identity,
        "entry_validation_fingerprint": entry_fingerprint,
        "context_audit_fingerprint": context_fingerprint,
        "evaluation_start_date": "2024-07-01",
        "fair_kronos_evaluation_cutoff_verified": True,
        "label_engine": "exact_clock_one_minute_v1",
        "builder_realized_columns_used": False,
        "common_support_challenger_selection_verified": True,
        "directional_trial_inventory_sha256": (
            directional_inventory["inventory_sha256"]
        ),
        "labels": {
            "short_15m": {"horizon_minutes": 15},
            "medium_60m": {"horizon_minutes": 60},
        },
        "artifacts": direction_artifacts,
        "live_or_order_endpoints_used": False,
    }
    (direction_root / "summary.json").write_text(
        json.dumps(direction_summary),
        encoding="utf-8",
    )

    option_root = tmp_path / "option"
    option_root.mkdir()
    manifest = option_root / "manifest.parquet"
    manifest_csv = option_root / "manifest.csv.gz"
    manifest.write_bytes(b"manifest")
    manifest_csv.write_bytes(b"manifest-csv")
    option_summary = {
        "status": "complete",
        "freeze_id": "c481976f42fd267e740cb99a",
        "frozen_plan_manifest_sha256": (
            "bd975beddc4ad66954ea7d1813cd6a95"
            "efa5b18b89e6268430c2212a2e058a2c"
        ),
        "rows": 158_760,
        "source_setup_events_total": 79_380,
        "label_variants_requested": 158_760,
        "label_variants_processed": 158_760,
        "moneyness_variants": ["ATM", "ITM1"],
        "archive_status_counts": {"complete": 158_760},
        "terminal_integrity_audit": {
            "all_plan_rows_accounted_for": True
        },
        "historical_endpoint_only": True,
        "orders_or_live_quotes_used": False,
        "manifest_parquet": str(manifest),
        "manifest_csv": str(manifest_csv),
        "manifest_parquet_sha256": sha256(manifest),
        "manifest_csv_sha256": sha256(manifest_csv),
    }
    (option_root / "summary.json").write_text(
        json.dumps(option_summary),
        encoding="utf-8",
    )

    replay_root = tmp_path / "replays"
    for label in ("short_15m", "medium_60m"):
        root = replay_root / label
        root.mkdir(parents=True)
        policy_records = [
            {"policy_id": "p2", "threshold": 0.6},
            {"policy_id": "p1", "threshold": 0.5},
        ]
        (root / "policy_trial_inventory.json").write_text(
            json.dumps(
                {
                    "unique_policy_variants": 2,
                    "policies": policy_records,
                }
            ),
            encoding="utf-8",
        )
        sorted_policy_records = sorted(
            policy_records,
            key=lambda row: row["policy_id"],
        )
        for name in (
            "promotion_gates.parquet",
            "frozen_fold_policies.parquet",
            "test_portfolio_accepted.parquet",
            "test_trade_cadence_by_session.parquet",
        ):
            (root / name).write_bytes(b"replay")
        global_inventory = {
            "status": "verified",
            "selected_directional_horizon": label,
            "directional_inventory_sha256": (
                directional_inventory["inventory_sha256"]
            ),
            "upstream_unique_variant_count": 3,
            "downstream_unique_policy_variants": 2,
            "downstream_policy_grid_sha256": canonical_sha256(
                sorted_policy_records
            ),
            "combined_search_path_count": 6,
        }
        global_inventory["inventory_sha256"] = canonical_sha256(
            global_inventory
        )
        (root / "global_trial_inventory.json").write_text(
            json.dumps(global_inventory),
            encoding="utf-8",
        )
        (root / "search_adjusted_sharpe.json").write_text(
            json.dumps(
                {
                    "global_trial_inventory_sha256": (
                        global_inventory["inventory_sha256"]
                    ),
                    "global_combined_search_path_count": 6,
                }
            ),
            encoding="utf-8",
        )
        (root / "summary.json").write_text(
            json.dumps(
                {
                    "status": "historical_research_only",
                    "promotion_verdict": "REJECT",
                    "promotion_all_gates_pass": False,
                    "promotion_gate_count": 18,
                    "promotion_gate_pass_count": 17,
                    "directional_horizon": label,
                    "input_artifact_audit": {
                        "status": "complete_inputs_verified",
                        "full_history_scope_verified": True,
                        "directional_horizon": label,
                        "directional_trial_inventory_sha256": (
                            directional_inventory["inventory_sha256"]
                        ),
                        "prediction_sha256": sha256(
                            Path(prediction_map[label])
                        ),
                        "option_label_sha256": sha256(manifest),
                    },
                    "global_trial_inventory_status": "verified",
                    "global_trial_inventory_sha256": (
                        global_inventory["inventory_sha256"]
                    ),
                    "required_minimum_daily_trades": 3,
                    "no_forced_trade_policy": True,
                    "promotion_target": "no_order_shadow_only",
                    "live_promotion_authorized": False,
                    "live_or_broker_api_used": False,
                    "outer_test_portfolio_accepted": 0,
                    "outer_test_signal_counterfactual_coverage": 1.0,
                    "portfolio": {
                        "total_net_r": -1.0,
                        "total_net_pnl_rupees": -100.0,
                        "max_drawdown_pct": 1.0,
                    },
                    "search_adjusted_sharpe": {
                        "global_search_adjusted_probability": 0.2
                    },
                }
            ),
            encoding="utf-8",
        )

    gates = pd.DataFrame(
        {
            "gate": sorted(EXPECTED_GATES),
            "passed": [False] + [True] * 17,
            "observed_numeric": [0.0] * 18,
            "observed_text": [""] * 18,
            "threshold_numeric": [0.0] * 18,
        }
    )
    setup_ids = np.repeat(
        np.array(
            [f"setup-{index}" for index in range(79_380)],
            dtype=object,
        ),
        2,
    )
    variants = np.tile(np.array(["ATM", "ITM1"], dtype=object), 79_380)
    manifest_frame = pd.DataFrame(
        {
            "candidate_id": [
                f"{setup}|moneyness={variant.lower()}"
                for setup, variant in zip(setup_ids, variants)
            ],
            "setup_candidate_id": setup_ids,
            "moneyness_variant": variants,
            "archive_status": "complete",
            "historical_only": True,
            "orders_or_live_quotes_used": False,
        }
    )
    def fake_read_parquet(path, *args, **kwargs):
        if Path(path).name == "manifest.parquet":
            columns = kwargs.get("columns")
            return (
                manifest_frame.loc[:, columns].copy()
                if columns
                else manifest_frame.copy()
            )
        return gates

    monkeypatch.setattr(
        "experiments.audit_frozen_pipeline_verdict.pd.read_parquet",
        fake_read_parquet,
    )
    monkeypatch.setattr(
        "experiments.audit_frozen_pipeline_verdict.pd.read_csv",
        lambda path, usecols=None, **kwargs: (
            manifest_frame.loc[:, usecols].copy()
            if usecols
            else manifest_frame.copy()
        ),
    )
    result = run(
        direction_root=direction_root,
        option_root=option_root,
        replay_root=replay_root,
        audit_root=audit_root,
        output=tmp_path / "verdict.json",
        report=tmp_path / "verdict.md",
    )
    assert result["status"] == "complete"
    assert result["historical_backtest_complete"] is True
    assert result["promotion_verdict"] == "REJECT"
    assert result["live_trading_authorized"] is False
    assert result["order_endpoints_authorized"] is False
    manifest_frame.loc[1, "candidate_id"] = manifest_frame.loc[
        0, "candidate_id"
    ]
    assert _option_summary_audit(option_summary)["status"] == "fail"
