"""Produce the final evidence-bound historical PROMOTE/REJECT verdict."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data_cache" / "option_mover"
AUDIT_ROOT = CACHE / "audits"
DIRECTION_ROOT = (
    CACHE
    / "kronos_first"
    / "direction_evaluations"
    / "full_fno_checkpoint_refresh_20240701_mini_p16_gpu-ca6fb0c35684"
    / "frozen_oos_20240701"
)
OPTION_ROOT = (
    CACHE
    / "historical_option_labels"
    / "frozen_full_runs"
    / "freeze_c481976f42fd267e740cb99a"
)
REPLAY_ROOT = (
    CACHE
    / "historical_portfolio_replays"
    / "freeze_c481976f42fd267e740cb99a"
)
DEFAULT_OUTPUT = AUDIT_ROOT / "frozen_pipeline_final_verdict.json"
DEFAULT_REPORT = AUDIT_ROOT / "frozen_pipeline_final_verdict.md"
REQUIRED_AUDITS = (
    "frozen_mover_cadence_ranking_audit.json",
    "frozen_setup_ledger_audit.json",
    "frozen_option_plan_progress_audit.json",
    "frozen_replay_framework_audit.json",
    "running_checkpoint_kronos_audit.json",
    "frozen_pipeline_capability_audit.json",
)
EXPECTED_GATES = {
    "base_cost_total_net_r_positive",
    "base_cost_total_net_pnl_positive",
    "tick_stress_total_net_r_positive",
    "session_bootstrap_mean_net_r_ci_low_positive",
    "signal_option_label_coverage",
    "input_full_history_scope_verified",
    "forecast_stale_setup_rejection",
    "outer_test_fold_overlap_check",
    "validation_chronological_partition",
    "validation_selected_fold_fraction",
    "downstream_deflated_sharpe_probability",
    "global_trial_inventory_search_adjustment",
    "global_search_adjusted_probability",
    "maximum_drawdown_pct",
    "minimum_outer_test_trades",
    "minimum_outer_test_traded_sessions",
    "minimum_outer_test_sessions",
    "minimum_daily_trade_cadence",
}
EXPECTED_DIRECTION_LABEL_HORIZONS = {
    "short_15m": 15,
    "medium_60m": 60,
}
EXPECTED_OPTION_FREEZE_ID = "c481976f42fd267e740cb99a"
EXPECTED_OPTION_PLAN_SHA256 = (
    "bd975beddc4ad66954ea7d1813cd6a95"
    "efa5b18b89e6268430c2212a2e058a2c"
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_sha256(payload: object) -> str:
    return hashlib.sha256(
        json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"JSON object required: {path}")
    return value


def write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def write_json_atomic(path: Path, value: dict[str, Any]) -> None:
    write_text_atomic(
        path,
        json.dumps(value, indent=2, sort_keys=True, default=str) + "\n",
    )


def _finite(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def _option_summary_audit(summary: dict[str, Any]) -> dict[str, Any]:
    manifest_path = Path(str(summary.get("manifest_parquet", "")))
    csv_path = Path(str(summary.get("manifest_csv", "")))
    manifest_content_checks = {
        "exact_manifest_rows": False,
        "unique_candidate_ids": False,
        "exact_atm_itm1_setup_pairs": False,
        "candidate_id_encodes_moneyness": False,
        "strictly_historical_no_order_rows": False,
        "archive_counts_match_summary": False,
        "csv_matches_parquet_manifest": False,
    }
    if manifest_path.is_file():
        try:
            manifest = pd.read_parquet(
                manifest_path,
                columns=[
                    "candidate_id",
                    "setup_candidate_id",
                    "moneyness_variant",
                    "archive_status",
                    "historical_only",
                    "orders_or_live_quotes_used",
                ],
            )
            variants = manifest["moneyness_variant"].astype(str).str.upper()
            pair_sets = manifest.assign(
                __variant=variants
            ).groupby("setup_candidate_id", dropna=False)[
                "__variant"
            ].agg(set)
            raw_candidate_ids = manifest["candidate_id"]
            candidate_ids = raw_candidate_ids.astype(str)
            expected_suffix = variants.str.lower().map(
                lambda value: f"|moneyness={value}"
            )
            archive_counts = {
                str(key): int(value)
                for key, value in manifest["archive_status"]
                .astype(str)
                .value_counts(dropna=False)
                .items()
            }
            manifest_content_checks = {
                "exact_manifest_rows": len(manifest) == 158_760,
                "unique_candidate_ids": bool(
                    raw_candidate_ids.notna().all()
                    and candidate_ids.nunique() == len(manifest)
                ),
                "exact_atm_itm1_setup_pairs": bool(
                    len(pair_sets) == 79_380
                    and pair_sets.map(
                        lambda value: value == {"ATM", "ITM1"}
                    ).all()
                ),
                "candidate_id_encodes_moneyness": bool(
                    all(
                        candidate_id.endswith(suffix)
                        for candidate_id, suffix in zip(
                            candidate_ids,
                            expected_suffix,
                        )
                    )
                ),
                "strictly_historical_no_order_rows": bool(
                    manifest["historical_only"]
                    .fillna(False)
                    .astype(bool)
                    .all()
                    and not manifest["orders_or_live_quotes_used"]
                    .fillna(True)
                    .astype(bool)
                    .any()
                ),
                "archive_counts_match_summary": (
                    archive_counts
                    == summary.get("archive_status_counts")
                ),
                "csv_matches_parquet_manifest": False,
            }
            if csv_path.is_file():
                selected_columns = [
                    "candidate_id",
                    "setup_candidate_id",
                    "moneyness_variant",
                    "archive_status",
                    "historical_only",
                    "orders_or_live_quotes_used",
                ]
                csv_manifest = pd.read_csv(
                    csv_path,
                    usecols=selected_columns,
                )
                manifest_content_checks[
                    "csv_matches_parquet_manifest"
                ] = bool(
                    len(csv_manifest) == len(manifest)
                    and all(
                        csv_manifest[column]
                        .fillna("")
                        .astype(str)
                        .equals(
                            manifest[column]
                            .fillna("")
                            .astype(str)
                        )
                        for column in selected_columns
                    )
                )
        except (
            KeyError,
            OSError,
            TypeError,
            ValueError,
        ):
            pass
    checks = {
        "status_complete": summary.get("status") == "complete",
        "exact_frozen_identity": (
            summary.get("freeze_id") == EXPECTED_OPTION_FREEZE_ID
            and summary.get("frozen_plan_manifest_sha256")
            == EXPECTED_OPTION_PLAN_SHA256
        ),
        "exact_full_rows": summary.get("rows") == 158_760,
        "exact_setup_and_variant_scope": (
            summary.get("source_setup_events_total") == 79_380
            and summary.get("label_variants_requested") == 158_760
            and summary.get("label_variants_processed") == 158_760
            and set(summary.get("moneyness_variants", []))
            == {"ATM", "ITM1"}
        ),
        "all_plan_rows_accounted": summary.get(
            "terminal_integrity_audit", {}
        ).get("all_plan_rows_accounted_for")
        is True,
        "historical_endpoint_only": (
            summary.get("historical_endpoint_only") is True
        ),
        "orders_disabled": (
            summary.get("orders_or_live_quotes_used") is False
        ),
        "manifest_exists": manifest_path.is_file(),
        "csv_exists": csv_path.is_file(),
        "manifest_hash_matches": bool(
            manifest_path.is_file()
            and sha256(manifest_path)
            == summary.get("manifest_parquet_sha256")
        ),
        "csv_hash_matches": bool(
            csv_path.is_file()
            and sha256(csv_path) == summary.get("manifest_csv_sha256")
        ),
        **manifest_content_checks,
    }
    return {
        "status": "pass" if all(checks.values()) else "fail",
        "checks": checks,
        "summary": summary,
    }


def _direction_summary_audit(summary: dict[str, Any]) -> dict[str, Any]:
    artifacts = summary.get("artifacts", {})
    labels = summary.get("labels", {})
    prediction_map = artifacts.get("oos_predictions_by_label", {})
    inventory_path = Path(
        str(artifacts.get("directional_trial_inventory", ""))
    )
    inventory: dict[str, Any] = {}
    inventory_hash_valid = False
    if inventory_path.is_file():
        inventory = read_json(inventory_path)
        inventory_payload = dict(inventory)
        declared_hash = str(
            inventory_payload.pop("inventory_sha256", "")
        )
        inventory_hash_valid = bool(
            declared_hash
            and declared_hash == canonical_sha256(inventory_payload)
            and declared_hash
            == summary.get("directional_trial_inventory_sha256")
            and inventory.get("evaluation_fingerprint")
            == summary.get("evaluation_fingerprint")
        )
    provenance_paths = {
        "minute": Path(
            str(artifacts.get("minute_store_provenance", ""))
        ),
        "entry": Path(
            str(artifacts.get("entry_validation_provenance", ""))
        ),
        "context": Path(
            str(artifacts.get("context_audit_provenance", ""))
        ),
        "source": inventory_path.parent / "source_provenance.json",
    }
    provenance: dict[str, dict[str, Any]] = {}
    for name, path in provenance_paths.items():
        try:
            provenance[name] = read_json(path) if path.is_file() else {}
        except (OSError, ValueError, json.JSONDecodeError):
            provenance[name] = {}
    provenance_chain_valid = bool(
        provenance["minute"].get("identity_verified") is True
        and provenance["minute"].get("minute_store_identity_sha256")
        == summary.get("minute_store_identity_sha256")
        and provenance["entry"].get("status") == "verified"
        and provenance["entry"].get("entry_validation_fingerprint")
        == summary.get("entry_validation_fingerprint")
        and provenance["context"].get("status") == "verified"
        and provenance["context"].get("context_audit_fingerprint")
        == summary.get("context_audit_fingerprint")
        and provenance["source"].get(
            "experiment_fingerprint_verified"
        )
        is True
        and provenance["source"].get("experiment_fingerprint")
        == summary.get("source_experiment_fingerprint")
        and provenance["source"].get("canonical_source_sha256")
        == summary.get("canonical_source_sha256")
        and provenance["source"].get("source_grain")
        == "checkpoint_candidate"
        and provenance["source"].get("canonical_rows") == 40_631
    )
    required_artifacts = (
        "oos_predictions",
        "fold_metrics",
        "reliability",
        "validation_leaderboard",
        "directional_trial_inventory",
        "metrics",
        "feature_audit",
        "exact_clock_label_audit",
        "minute_store_provenance",
        "entry_validation_provenance",
        "context_audit_provenance",
    )
    checks = {
        "complete_research_only": (
            summary.get("status") == "complete_research_only"
        ),
        "fair_cutoff_verified": (
            summary.get("fair_kronos_evaluation_cutoff_verified") is True
            and summary.get("evaluation_start_date") == "2024-07-01"
        ),
        "exact_clock_labels": bool(summary.get("label_engine")),
        "builder_realized_columns_excluded": (
            summary.get("builder_realized_columns_used") is False
        ),
        "common_support_selection": (
            summary.get(
                "common_support_challenger_selection_verified"
            )
            is True
        ),
        "trial_inventory_present": bool(
            summary.get("directional_trial_inventory_sha256")
        ),
        "directional_trial_inventory_hash_verified": (
            inventory_hash_valid
        ),
        "direction_provenance_chain_verified": provenance_chain_valid,
        "all_artifacts_exist": all(
            Path(str(artifacts.get(name, ""))).is_file()
            for name in required_artifacts
        ),
        "exact_preregistered_horizons": bool(
            isinstance(labels, dict)
            and set(labels) == set(EXPECTED_DIRECTION_LABEL_HORIZONS)
            and all(
                isinstance(labels.get(name), dict)
                and labels[name].get("horizon_minutes") == horizon
                for name, horizon in (
                    EXPECTED_DIRECTION_LABEL_HORIZONS.items()
                )
            )
        ),
        "exact_prediction_artifacts_exist": bool(
            isinstance(prediction_map, dict)
            and set(prediction_map)
            == set(EXPECTED_DIRECTION_LABEL_HORIZONS)
            and all(
                Path(str(value)).is_file()
                for value in prediction_map.values()
            )
        ),
        "live_and_orders_disabled": (
            summary.get("live_or_order_endpoints_used") is False
        ),
    }
    return {
        "status": "pass" if all(checks.values()) else "fail",
        "checks": checks,
        "summary": summary,
    }


def _replay_audit(
    label_name: str,
    root: Path,
    *,
    expected_prediction_sha256: str | None = None,
    expected_option_label_sha256: str | None = None,
) -> dict[str, Any]:
    summary_path = root / "summary.json"
    gate_path = root / "promotion_gates.parquet"
    summary = read_json(summary_path)
    gates = pd.read_parquet(gate_path)
    global_inventory_path = root / "global_trial_inventory.json"
    global_inventory = read_json(global_inventory_path)
    global_inventory_payload = dict(global_inventory)
    declared_global_hash = str(
        global_inventory_payload.pop("inventory_sha256", "")
    )
    global_inventory_hash_valid = bool(
        declared_global_hash
        and declared_global_hash
        == canonical_sha256(global_inventory_payload)
        and declared_global_hash
        == summary.get("global_trial_inventory_sha256")
        and global_inventory.get("status") == "verified"
        and global_inventory.get("selected_directional_horizon")
        == label_name
        and global_inventory.get("directional_inventory_sha256")
        == summary.get("input_artifact_audit", {}).get(
            "directional_trial_inventory_sha256"
        )
    )
    search_adjusted = read_json(root / "search_adjusted_sharpe.json")
    policy_inventory = read_json(root / "policy_trial_inventory.json")
    policy_records = policy_inventory.get("policies", [])
    sorted_policy_records = (
        sorted(
            policy_records,
            key=lambda row: str(row.get("policy_id", "")),
        )
        if isinstance(policy_records, list)
        and all(isinstance(row, dict) for row in policy_records)
        else []
    )
    policy_ids = [
        str(row.get("policy_id", "")) for row in sorted_policy_records
    ]
    downstream_policy_inventory_valid = bool(
        sorted_policy_records
        and all(policy_ids)
        and len(policy_ids) == len(set(policy_ids))
        and policy_inventory.get("unique_policy_variants")
        == len(sorted_policy_records)
        and global_inventory.get("downstream_unique_policy_variants")
        == len(sorted_policy_records)
        and global_inventory.get("downstream_policy_grid_sha256")
        == canonical_sha256(sorted_policy_records)
        and global_inventory.get("combined_search_path_count")
        == (
            int(global_inventory.get("upstream_unique_variant_count", 0))
            * len(sorted_policy_records)
        )
        and search_adjusted.get("global_combined_search_path_count")
        == global_inventory.get("combined_search_path_count")
    )
    input_audit = summary.get("input_artifact_audit", {})
    recorded_prediction_sha256 = str(
        input_audit.get("prediction_sha256", "")
    )
    recorded_option_label_sha256 = str(
        input_audit.get("option_label_sha256", "")
    )
    gate_names = set(gates["gate"].astype(str))
    gate_passes = bool(
        len(gates) == 18
        and gate_names == EXPECTED_GATES
        and gates["passed"].astype(bool).all()
    )
    expected_verdict = (
        "PROMOTE_TO_NO_ORDER_SHADOW_ONLY" if gate_passes else "REJECT"
    )
    checks = {
        "historical_research_only": (
            summary.get("status") == "historical_research_only"
        ),
        "exact_18_gate_contract": bool(
            len(gates) == 18 and gate_names == EXPECTED_GATES
        ),
        "summary_gate_count_matches": (
            summary.get("promotion_gate_count") == len(gates)
            and summary.get("promotion_gate_pass_count")
            == int(gates["passed"].astype(bool).sum())
        ),
        "verdict_matches_realized_gates": (
            summary.get("promotion_verdict") == expected_verdict
            and summary.get("promotion_all_gates_pass") is gate_passes
        ),
        "prediction_horizon_matches": (
            summary.get("directional_horizon") == label_name
            or input_audit.get("directional_horizon") == label_name
        ),
        "input_artifact_audit_complete": (
            input_audit.get("status") == "complete_inputs_verified"
            and input_audit.get("full_history_scope_verified") is True
        ),
        "prediction_artifact_hash_matches": (
            len(recorded_prediction_sha256) == 64
            and (
                expected_prediction_sha256 is None
                or recorded_prediction_sha256
                == expected_prediction_sha256
            )
        ),
        "option_manifest_hash_matches": (
            len(recorded_option_label_sha256) == 64
            and (
                expected_option_label_sha256 is None
                or recorded_option_label_sha256
                == expected_option_label_sha256
            )
        ),
        "global_inventory_verified": (
            summary.get("global_trial_inventory_status") == "verified"
            and bool(summary.get("global_trial_inventory_sha256"))
            and global_inventory_hash_valid
            and search_adjusted.get("global_trial_inventory_sha256")
            == declared_global_hash
        ),
        "downstream_policy_inventory_verified": (
            downstream_policy_inventory_valid
        ),
        "minimum_three_trade_rule": (
            summary.get("required_minimum_daily_trades") == 3
            and summary.get("no_forced_trade_policy") is True
        ),
        "no_live_promotion": (
            summary.get("promotion_target") == "no_order_shadow_only"
            and summary.get("live_promotion_authorized") is False
            and summary.get("live_or_broker_api_used") is False
        ),
        "all_required_artifacts_exist": all(
            (root / name).is_file()
            for name in (
                "summary.json",
                "promotion_gates.parquet",
                "policy_trial_inventory.json",
                "global_trial_inventory.json",
                "search_adjusted_sharpe.json",
                "frozen_fold_policies.parquet",
                "test_portfolio_accepted.parquet",
                "test_trade_cadence_by_session.parquet",
            )
        ),
    }
    failed_gates = gates.loc[
        ~gates["passed"].astype(bool),
        ["gate", "observed_numeric", "observed_text", "threshold_numeric"],
    ].to_dict("records")
    portfolio = summary.get("portfolio", {})
    return {
        "status": "pass" if all(checks.values()) else "fail",
        "checks": checks,
        "label_name": label_name,
        "promotion_verdict": summary.get("promotion_verdict"),
        "all_gates_pass": gate_passes,
        "failed_gates": failed_gates,
        "metrics": {
            "outer_test_portfolio_accepted": summary.get(
                "outer_test_portfolio_accepted"
            ),
            "outer_test_signal_counterfactual_coverage": _finite(
                summary.get("outer_test_signal_counterfactual_coverage")
            ),
            "required_trade_cadence_session_coverage": _finite(
                summary.get("required_trade_cadence_session_coverage")
            ),
            "total_net_r": _finite(portfolio.get("total_net_r")),
            "total_net_pnl_rupees": _finite(
                portfolio.get("total_net_pnl_rupees")
            ),
            "max_drawdown_pct": _finite(
                portfolio.get("max_drawdown_pct")
            ),
            "global_search_adjusted_probability": _finite(
                summary.get("search_adjusted_sharpe", {}).get(
                    "global_search_adjusted_probability"
                )
            ),
        },
        "summary_sha256": sha256(summary_path),
        "promotion_gates_sha256": sha256(gate_path),
    }


def build_report(result: dict[str, Any]) -> str:
    lines = [
        "# Frozen NSE F&O mover pipeline — final historical verdict",
        "",
        f"**Verdict:** `{result['promotion_verdict']}`",
        "",
        (
            "This verdict is historical research evidence only. It does not "
            "authorize live trading or any broker/order endpoint."
        ),
        "",
        "## Completion evidence",
        "",
        f"- Structural audits: {result['structural_audits']['status']}",
        f"- Direction evaluation: {result['direction']['status']}",
        f"- Frozen option dataset: {result['option_labels']['status']}",
        f"- Replay horizons audited: {len(result['replays'])}",
        "",
        "## Horizon results",
        "",
        "| Horizon | Verdict | Trades | Coverage | Net R | Net P&L | Max DD |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for label, replay in sorted(result["replays"].items()):
        metrics = replay["metrics"]
        lines.append(
            "| "
            + " | ".join(
                [
                    label,
                    str(replay["promotion_verdict"]),
                    str(metrics["outer_test_portfolio_accepted"]),
                    str(
                        metrics[
                            "outer_test_signal_counterfactual_coverage"
                        ]
                    ),
                    str(metrics["total_net_r"]),
                    str(metrics["total_net_pnl_rupees"]),
                    str(metrics["max_drawdown_pct"]),
                ]
            )
            + " |"
        )
        if replay["failed_gates"]:
            lines.extend(
                [
                    "",
                    f"Failed gates for `{label}`:",
                    "",
                    *[
                        f"- `{row['gate']}`"
                        for row in replay["failed_gates"]
                    ],
                ]
            )
    lines.extend(
        [
            "",
            "## Safety boundary",
            "",
            "- Live trading authorized: **No**",
            "- Order endpoints authorized: **No**",
            "- Maximum promotion target: **No-order shadow only**",
            "",
        ]
    )
    return "\n".join(lines)


def run(
    *,
    direction_root: Path = DIRECTION_ROOT,
    option_root: Path = OPTION_ROOT,
    replay_root: Path = REPLAY_ROOT,
    audit_root: Path = AUDIT_ROOT,
    output: Path = DEFAULT_OUTPUT,
    report: Path = DEFAULT_REPORT,
) -> dict[str, Any]:
    audit_paths = [audit_root / name for name in REQUIRED_AUDITS]
    required = [
        *audit_paths,
        direction_root / "summary.json",
        option_root / "summary.json",
    ]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            f"final verdict prerequisites incomplete: {missing}"
        )

    audits = {path.name: read_json(path) for path in audit_paths}
    checkpoint_snapshot = audits[
        "running_checkpoint_kronos_audit.json"
    ].get("snapshot", {})
    option_progress_snapshot = audits[
        "frozen_option_plan_progress_audit.json"
    ].get("progress_snapshot", {})
    capability_hashes = audits[
        "frozen_pipeline_capability_audit.json"
    ].get("source_hashes", {})
    terminal_audit_checks = {
        "checkpoint_kronos_all_batches": (
            checkpoint_snapshot.get("completed_batches")
            == checkpoint_snapshot.get("total_expected_batches")
            == 5_190
        ),
        "checkpoint_kronos_all_rows": (
            checkpoint_snapshot.get("completed_rows")
            == checkpoint_snapshot.get("total_expected_rows")
            == 40_631
        ),
        "option_plan_all_rows_finalized": (
            option_progress_snapshot.get("finalized_rows") == 158_760
        ),
        "option_label_files_complete_and_hash_valid": (
            option_progress_snapshot.get("missing_label_files") == 0
            and option_progress_snapshot.get("label_hash_failures") == 0
        ),
        "capability_audit_matches_current_sources": bool(
            isinstance(capability_hashes, dict)
            and capability_hashes
            and all(
                Path(str(path)).is_file()
                and sha256(Path(str(path))) == expected_hash
                for path, expected_hash in capability_hashes.items()
            )
        ),
    }
    structural_status = (
        "pass"
        if (
            all(value.get("status") == "pass" for value in audits.values())
            and all(terminal_audit_checks.values())
        )
        else "fail"
    )
    direction = _direction_summary_audit(
        read_json(direction_root / "summary.json")
    )
    option_labels = _option_summary_audit(
        read_json(option_root / "summary.json")
    )
    direction_summary = direction["summary"]
    prediction_map = direction_summary.get("artifacts", {}).get(
        "oos_predictions_by_label", {}
    )
    if (
        not isinstance(prediction_map, dict)
        or set(prediction_map) != set(EXPECTED_DIRECTION_LABEL_HORIZONS)
    ):
        raise ValueError(
            "direction summary must contain exactly the preregistered "
            "short_15m and medium_60m prediction artifacts"
        )

    replays: dict[str, Any] = {}
    option_manifest_path = Path(
        str(option_labels["summary"].get("manifest_parquet", ""))
    )
    option_manifest_sha256 = sha256(option_manifest_path)
    for label_name in sorted(prediction_map):
        root = replay_root / str(label_name)
        if not (root / "summary.json").is_file():
            raise FileNotFoundError(
                f"replay is incomplete for {label_name}: {root}"
            )
        replays[str(label_name)] = _replay_audit(
            str(label_name),
            root,
            expected_prediction_sha256=sha256(
                Path(str(prediction_map[label_name]))
            ),
            expected_option_label_sha256=option_manifest_sha256,
        )

    evidence_complete = bool(
        structural_status == "pass"
        and direction["status"] == "pass"
        and option_labels["status"] == "pass"
        and replays
        and all(value["status"] == "pass" for value in replays.values())
    )
    any_horizon_promotes = any(
        value["promotion_verdict"]
        == "PROMOTE_TO_NO_ORDER_SHADOW_ONLY"
        and value["all_gates_pass"]
        for value in replays.values()
    )
    verdict = (
        "PROMOTE_TO_NO_ORDER_SHADOW_ONLY"
        if evidence_complete and any_horizon_promotes
        else "REJECT"
    )
    result = {
        "status": (
            "complete" if evidence_complete else "failed_completion_audit"
        ),
        "audit_version": "frozen_pipeline_final_verdict_v1",
        "promotion_verdict": verdict,
        "promotion_rule": (
            "PROMOTE_TO_NO_ORDER_SHADOW_ONLY only when every completion "
            "audit passes and at least one preregistered horizon passes all "
            "18 gates after global upstream x downstream trial correction; "
            "otherwise REJECT"
        ),
        "structural_audits": {
            "status": structural_status,
            "terminal_checks": terminal_audit_checks,
            "artifacts": {
                name: {
                    "path": str(audit_root / name),
                    "sha256": sha256(audit_root / name),
                    "status": value.get("status"),
                }
                for name, value in audits.items()
            },
        },
        "direction": {
            "status": direction["status"],
            "checks": direction["checks"],
            "summary_path": str(direction_root / "summary.json"),
            "summary_sha256": sha256(
                direction_root / "summary.json"
            ),
        },
        "option_labels": {
            "status": option_labels["status"],
            "checks": option_labels["checks"],
            "summary_path": str(option_root / "summary.json"),
            "summary_sha256": sha256(option_root / "summary.json"),
        },
        "replays": replays,
        "historical_backtest_complete": evidence_complete,
        "profitability_claim": (
            "supported_for_no_order_shadow_only"
            if verdict == "PROMOTE_TO_NO_ORDER_SHADOW_ONLY"
            else "not_supported"
        ),
        "live_trading_authorized": False,
        "order_endpoints_authorized": False,
        "maximum_promotion_target": "no_order_shadow_only",
    }
    write_json_atomic(output, result)
    write_text_atomic(report, build_report(result))
    print(json.dumps(result, indent=2, sort_keys=True))
    if not evidence_complete:
        raise SystemExit(1)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--direction-root", type=Path, default=DIRECTION_ROOT)
    parser.add_argument("--option-root", type=Path, default=OPTION_ROOT)
    parser.add_argument("--replay-root", type=Path, default=REPLAY_ROOT)
    parser.add_argument("--audit-root", type=Path, default=AUDIT_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args()
    run(
        direction_root=args.direction_root,
        option_root=args.option_root,
        replay_root=args.replay_root,
        audit_root=args.audit_root,
        output=args.output,
        report=args.report,
    )


if __name__ == "__main__":
    main()
