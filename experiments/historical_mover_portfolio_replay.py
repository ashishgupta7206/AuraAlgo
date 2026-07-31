"""Historical-only mover option portfolio integration.

This command reads completed artifacts from disk.  It has no Dhan client,
network, live-mode, or order imports.  Crucially, the prediction artifact must
contain row-level ``validation`` and ``test`` roles for every evaluation fold;
the command refuses to tune a policy from outer-test rows.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from experiments.freeze_mover_option_plan import verify_frozen_plan
from kronos_dhan.historical_mover_replay import (
    HistoricalMoverReplayResult,
    MoverReplayPolicy,
    PolicySearchConfig,
    combine_global_trial_inventory,
    make_policy_grid,
    run_historical_mover_replay,
)
from kronos_dhan.historical_option_dataset import (
    LABEL_ENGINE_VERSION,
    PREREGISTERED_MONEYNESS_VARIANTS,
)
from kronos_dhan.minute_csv import write_json_atomic
from kronos_dhan.portfolio_replay import PortfolioReplayConfig


DEFAULT_GRID = {
    "probability_thresholds": [0.50, 0.60],
    "top_ks": [2, 3, 5, 10],
    "minimum_evs": [0.00, 0.10],
    "expected_cost_rs": [0.075],
    "rr_schedules": ["adaptive_55_65_75", "adaptive_60_70_80"],
    "setup_gates": [
        "all_aligned",
        "pullback_structure",
        "opening",
        "vwap",
        "direct_mover_continuation",
    ],
    # Selection is deliberately performed on the conservative tick-stress
    # outcome.  Base/1.5x/2x remain post-selection diagnostics, not competing
    # variants where the optimistic base case would be mechanically dominant.
    "cost_scenarios": ["tick_stress"],
    "probability_columns": ["probability_lower"],
    "moneyness_variants": ["ATM", "ITM1"],
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_sha256(payload: object) -> str:
    return hashlib.sha256(
        json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()


def _read_summary(path: Path, *, artifact: str) -> dict:
    if not path.exists():
        raise FileNotFoundError(
            f"{artifact} requires sibling summary.json: {path}"
        )
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"invalid {artifact} summary {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"{artifact} summary must contain a JSON object")
    return payload


def _recover_frozen_terminal_lineage(
    label_summary: dict,
    *,
    labels_path: Path,
) -> tuple[dict, dict | None]:
    """Bind a reduced terminal summary to its frozen full-ledger plan."""

    frozen_plan_audit = label_summary.get("frozen_plan_audit")
    if not frozen_plan_audit:
        return label_summary, None
    freeze = verify_frozen_plan(Path(frozen_plan_audit))
    if (
        label_summary.get("freeze_id") != freeze.get("freeze_id")
        or label_summary.get("frozen_plan_manifest_sha256")
        != freeze["artifacts"]["plan_manifest"]["sha256"]
    ):
        raise ValueError(
            "terminal option summary is not bound to its frozen plan"
        )
    declared_manifest = Path(
        label_summary.get("manifest_parquet", "")
    ).resolve()
    if (
        declared_manifest != labels_path
        or label_summary.get("manifest_parquet_sha256")
        != _sha256(labels_path)
    ):
        raise ValueError(
            "terminal option manifest differs from its terminal summary"
        )
    artifact = freeze["artifacts"]["plan_summary"]
    source_path = Path(artifact["path"]).resolve()
    source_sha256 = str(artifact["sha256"])
    if (
        not source_path.is_file()
        or _sha256(source_path) != source_sha256
    ):
        raise ValueError("hash-bound frozen plan summary is unavailable")
    source = _read_summary(
        source_path,
        artifact="frozen option plan",
    )
    setup_events = int(freeze["manifest_audit"]["setup_events"])
    plan_rows = int(freeze["manifest_audit"]["rows"])
    lineage = {
        "setup_ledger_final": True,
        "full_history_confirmed": True,
        "full_history_scope_verified": True,
        "selection_filters_active": False,
        "max_events": None,
        "event_cap": None,
        "events_requested": setup_events,
        "source_setup_events_total": setup_events,
        "source_setup_event_ids_unique": setup_events,
        "rows_emitted": plan_rows,
        "moneyness_variant_count": len(
            PREREGISTERED_MONEYNESS_VARIANTS
        ),
    }
    mismatches = {
        key: {"expected": value, "actual": source.get(key)}
        for key, value in {
            "status": "plan_only",
            "plan_only": True,
            **lineage,
        }.items()
        if source.get(key) != value
    }
    terminal_mismatches = {
        key: {"expected": value, "actual": label_summary.get(key)}
        for key, value in lineage.items()
        if key in label_summary and label_summary.get(key) != value
    }
    manifest_checks = freeze["manifest_audit"]["checks"]
    if (
        mismatches
        or terminal_mismatches
        or freeze["manifest_audit"].get("final") is not True
        or not all(bool(value) for value in manifest_checks.values())
        or plan_rows
        != setup_events * len(PREREGISTERED_MONEYNESS_VARIANTS)
        or int(label_summary.get("rows", -1)) != plan_rows
        or int(label_summary.get("label_variants_requested", -1))
        != plan_rows
        or int(label_summary.get("label_variants_processed", -1))
        != plan_rows
    ):
        raise ValueError(
            "frozen plan does not prove terminal replay lineage: "
            f"source={mismatches}, terminal={terminal_mismatches}"
        )
    enriched = {**label_summary, **lineage}
    provenance = {
        "source": "hash_bound_frozen_plan_summary",
        "freeze_id": freeze["freeze_id"],
        "frozen_plan_audit": str(Path(frozen_plan_audit).resolve()),
        "frozen_plan_payload_sha256": freeze["payload_sha256"],
        "frozen_plan_summary": str(source_path),
        "frozen_plan_summary_sha256": source_sha256,
        "frozen_plan_manifest_sha256": (
            freeze["artifacts"]["plan_manifest"]["sha256"]
        ),
    }
    return enriched, provenance


def audit_historical_replay_inputs(
    predictions_path: Path,
    labels_path: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Fail closed on partial, capped, or unregistered replay artifacts."""

    predictions_path = Path(predictions_path).resolve()
    labels_path = Path(labels_path).resolve()
    if not predictions_path.exists():
        raise FileNotFoundError(f"direction predictions missing: {predictions_path}")
    if not labels_path.exists():
        raise FileNotFoundError(f"option labels missing: {labels_path}")
    prediction_summary_path = predictions_path.parent / "summary.json"
    label_summary_path = labels_path.parent / "summary.json"
    prediction_summary = _read_summary(
        prediction_summary_path, artifact="direction predictions"
    )
    label_summary = _read_summary(
        label_summary_path, artifact="historical option labels"
    )
    label_summary, frozen_lineage = _recover_frozen_terminal_lineage(
        label_summary,
        labels_path=labels_path,
    )
    if prediction_summary.get("status") != "complete_research_only":
        raise ValueError("direction evaluation summary is not complete_research_only")
    if (
        prediction_summary.get("evaluation_start_date") != "2024-07-01"
        or prediction_summary.get("kronos_pretraining_end_date")
        != "2024-06-30"
        or prediction_summary.get(
            "fair_kronos_evaluation_cutoff_verified"
        )
        is not True
    ):
        raise ValueError(
            "direction evaluation is not the frozen post-pretraining "
            "2024-07-01 fair comparison"
        )
    provenance_fingerprints = {
        "minute_store_identity_sha256": prediction_summary.get(
            "minute_store_identity_sha256"
        ),
        "entry_validation_fingerprint": prediction_summary.get(
            "entry_validation_fingerprint"
        ),
        "context_audit_fingerprint": prediction_summary.get(
            "context_audit_fingerprint"
        ),
    }
    invalid_fingerprints = [
        name
        for name, value in provenance_fingerprints.items()
        if len(str(value or "")) != 64
    ]
    if invalid_fingerprints:
        raise ValueError(
            "direction evaluation lacks verified data/context "
            f"fingerprints: {sorted(invalid_fingerprints)}"
        )
    if (
        prediction_summary.get("label_engine")
        != "exact_clock_one_minute_v1"
        or prediction_summary.get("builder_realized_columns_used")
        is not False
        or prediction_summary.get("entry_validation_status")
        != "verified"
        or prediction_summary.get("context_audit_status") != "verified"
        or prediction_summary.get(
            "common_support_challenger_selection_verified"
        )
        is not True
        or prediction_summary.get("numeric_imputation_allowed") is not False
    ):
        raise ValueError(
            "direction evaluation lacks exact-clock/common-support "
            "data-quality verification"
        )
    directional_inventory_path = Path(
        prediction_summary.get("artifacts", {}).get(
            "directional_trial_inventory", ""
        )
    )
    if not directional_inventory_path.is_file():
        raise FileNotFoundError(
            "directional trial inventory artifact is missing"
        )
    directional_inventory = _read_summary(
        directional_inventory_path,
        artifact="directional trial inventory",
    )
    inventory_without_hash = dict(directional_inventory)
    declared_directional_inventory_hash = str(
        inventory_without_hash.pop("inventory_sha256", "")
    )
    if (
        not declared_directional_inventory_hash
        or declared_directional_inventory_hash
        != _canonical_sha256(inventory_without_hash)
        or prediction_summary.get("directional_trial_inventory_sha256")
        != declared_directional_inventory_hash
        or directional_inventory.get("evaluation_fingerprint")
        != prediction_summary.get("evaluation_fingerprint")
        or directional_inventory.get("evaluation_start_date")
        != "2024-07-01"
        or directional_inventory.get(
            "fair_kronos_evaluation_cutoff_verified"
        )
        is not True
        or directional_inventory.get("label_engine")
        != "exact_clock_one_minute_v1"
        or directional_inventory.get("builder_realized_columns_used")
        is not False
        or directional_inventory.get(
            "minute_store_identity_sha256"
        )
        != provenance_fingerprints["minute_store_identity_sha256"]
        or directional_inventory.get(
            "entry_validation_fingerprint"
        )
        != provenance_fingerprints["entry_validation_fingerprint"]
        or directional_inventory.get("context_audit_fingerprint")
        != provenance_fingerprints["context_audit_fingerprint"]
        or directional_inventory.get(
            "common_support_challenger_selection_verified"
        )
        is not True
    ):
        raise ValueError(
            "directional trial inventory hash/fingerprint/cutoff mismatch"
        )
    leaderboard_path = Path(
        prediction_summary.get("artifacts", {}).get(
            "validation_leaderboard", ""
        )
    )
    if (
        not leaderboard_path.is_file()
        or directional_inventory.get(
            "validation_leaderboard_sha256"
        )
        != _sha256(leaderboard_path)
    ):
        raise ValueError(
            "directional validation leaderboard hash mismatch"
        )
    registered = prediction_summary.get("artifacts", {}).get(
        "oos_predictions_by_label", {}
    )
    registered_paths = {
        str(Path(value).resolve()) for value in registered.values()
    }
    if str(predictions_path) not in registered_paths:
        raise ValueError(
            "prediction parquet is not a registered single-horizon replay artifact"
        )
    predictions = pd.read_parquet(predictions_path)
    prediction_source_grain = str(
        prediction_summary.get(
            "canonical_source_grain", "first_entry_episode"
        )
    )
    prediction_canonical_key = str(
        prediction_summary.get("canonical_key", "episode_id")
    )
    if prediction_source_grain not in {
        "first_entry_episode",
        "checkpoint_candidate",
    }:
        raise ValueError("direction prediction source grain is unsupported")
    expected_prediction_key = (
        "checkpoint_candidate_id"
        if prediction_source_grain == "checkpoint_candidate"
        else "episode_id"
    )
    if (
        prediction_canonical_key != expected_prediction_key
        or prediction_summary.get("prediction_join_columns")
        != [expected_prediction_key]
        or expected_prediction_key not in predictions
        or predictions[expected_prediction_key].isna().any()
        or set(
            predictions.get(
                "prediction_source_grain",
                pd.Series(dtype="string"),
            )
            .dropna()
            .astype(str)
        )
        != {prediction_source_grain}
        or set(
            predictions.get(
                "prediction_canonical_key",
                pd.Series(dtype="string"),
            )
            .dropna()
            .astype(str)
        )
        != {expected_prediction_key}
    ):
        raise ValueError(
            "direction predictions do not match their declared canonical "
            "source grain/key"
        )
    prediction_grain = [
        "label_name",
        "evaluation_fold",
        "split_role",
        expected_prediction_key,
    ]
    if predictions.duplicated(prediction_grain).any():
        raise ValueError(
            "direction predictions duplicate their canonical replay grain"
        )
    quality_columns = {
        "horizon_minutes",
        "policy_context_eligible",
        "context_audit_status",
        "nse_entry_validation_eligible",
        "source_common_feature_support",
    }
    missing_quality = quality_columns.difference(predictions.columns)
    if missing_quality:
        raise ValueError(
            "direction predictions omit data-quality eligibility: "
            f"{sorted(missing_quality)}"
        )
    scored = predictions["score_status"].astype(str).eq("scored")
    invalid_scored_quality = scored & ~(
        predictions["policy_context_eligible"].fillna(False).astype(bool)
        & predictions["nse_entry_validation_eligible"]
        .fillna(False)
        .astype(bool)
        & predictions["source_common_feature_support"]
        .fillna(False)
        .astype(bool)
        & predictions["context_audit_status"].astype(str).eq("pass")
    )
    if invalid_scored_quality.any():
        raise ValueError(
            "scored direction predictions include ineligible context/data "
            "rows"
        )
    label_names = set(predictions.get("label_name", pd.Series(dtype=str)).dropna())
    if len(label_names) != 1:
        raise ValueError(
            "replay requires exactly one predeclared directional horizon"
        )
    directional_labels = {
        str(row.get("label_name"))
        for row in directional_inventory.get(
            "labels_and_horizons_searched", []
        )
    }
    selected_label_name = str(next(iter(label_names)))
    if selected_label_name not in directional_labels:
        raise ValueError(
            "selected prediction horizon is absent from trial inventory"
        )
    folded = predictions[predictions["evaluation_fold"].notna()]
    role_sets = folded.groupby("evaluation_fold")["split_role"].agg(
        lambda values: set(values.astype(str))
    )
    if role_sets.empty or not role_sets.map(
        lambda roles: {"validation", "test"}.issubset(roles)
    ).all():
        raise ValueError("prediction folds do not all contain validation and test")
    inventory_selected_folds = {
        int(row["fold"])
        for row in directional_inventory.get("folds", [])
        if str(row.get("label_name")) == selected_label_name
    }
    if inventory_selected_folds != {
        int(value) for value in role_sets.index
    }:
        raise ValueError(
            "prediction folds differ from directional trial inventory"
        )

    if label_summary.get("status") != "complete":
        raise ValueError(
            "option-label run is not complete; capped, paused, plan-only, and "
            "retryable manifests cannot be replayed"
        )
    if not bool(label_summary.get("setup_ledger_final")):
        raise ValueError("option labels were not built from a final setup ledger")
    if label_summary.get("label_engine_version") != LABEL_ENGINE_VERSION:
        raise ValueError(
            "option-label engine version is missing, stale, or incompatible"
        )
    if (
        label_summary.get("full_history_confirmed") is not True
        or label_summary.get("full_history_scope_verified") is not True
        or label_summary.get("selection_filters_active") is not False
        or label_summary.get("max_events") is not None
        or label_summary.get("event_cap") is not None
    ):
        raise ValueError(
            "option-label run is capped or filtered; replay requires the "
            "verified full setup ledger"
        )
    setup_requested = int(label_summary.get("events_requested", -1))
    source_setup_total = int(
        label_summary.get("source_setup_events_total", -1)
    )
    source_unique_setup_ids = int(
        label_summary.get("source_setup_event_ids_unique", -1)
    )
    if (
        setup_requested < 1
        or setup_requested != source_setup_total
        or source_unique_setup_ids != source_setup_total
    ):
        raise ValueError(
            "option-label full-history setup count/identity is inconsistent"
        )
    requested = int(
        label_summary.get("label_variants_requested", setup_requested)
    )
    processed = int(
        label_summary.get(
            "label_variants_processed",
            label_summary.get("events_processed", -1),
        )
    )
    emitted = int(label_summary.get("rows_emitted", -1))
    if requested < 1 or processed != requested or emitted != requested:
        raise ValueError(
            "option-label manifest does not contain every requested label variant"
        )
    labels = pd.read_parquet(labels_path)
    if len(labels) != requested:
        raise ValueError("option-label parquet row count differs from its summary")
    if (
        "candidate_id" not in labels
        or labels["candidate_id"].isna().any()
        or labels["candidate_id"].astype(str).duplicated().any()
    ):
        raise ValueError("option-label candidate ids must be non-null and unique")
    if "episode_id" not in labels or labels["episode_id"].astype(str).eq("").any():
        raise ValueError("every option-label row must retain its episode_id")
    expected_moneyness = {
        str(value).upper()
        for value in PREREGISTERED_MONEYNESS_VARIANTS
    }
    declared_moneyness = label_summary.get("moneyness_variants", [])
    if {
        str(value).upper() for value in declared_moneyness
    } != expected_moneyness:
        raise ValueError(
            "historical labels must contain exactly preregistered ATM and ITM1 variants"
        )
    if int(label_summary.get("moneyness_variant_count", -1)) != 2:
        raise ValueError("option-label moneyness_variant_count must equal 2")
    if requested != setup_requested * 2:
        raise ValueError(
            "option-label variant count must equal two variants per setup"
        )
    schema_required = {
        "setup_candidate_id",
        "moneyness_variant",
        "input_fingerprint",
        "fingerprint_scope",
        "label_engine_version",
        "cost_model_policy",
        "label_config_json",
        "cost_model_json",
        "policy_data_eligible",
        "historical_only",
        "orders_or_live_quotes_used",
    }
    schema_missing = schema_required.difference(labels.columns)
    if schema_missing:
        raise ValueError(
            "option-label schema=2 fields missing: "
            f"{sorted(schema_missing)}"
        )
    if (
        labels["input_fingerprint"].isna().any()
        or labels["input_fingerprint"].astype(str).str.strip().eq("").any()
    ):
        raise ValueError("option-label rows have empty fingerprints")
    if labels["fingerprint_scope"].isna().any():
        raise ValueError("option-label rows omit fingerprint_scope")
    valid_fingerprint_scopes = {
        "planning_status_without_option_path",
        "full_option_path",
    }
    if not set(labels["fingerprint_scope"].astype(str)).issubset(
        valid_fingerprint_scopes
    ):
        raise ValueError("option-label rows contain an unknown fingerprint_scope")
    if labels["cost_model_policy"].isna().any():
        raise ValueError("option-label rows omit cost_model_policy")
    if not labels["label_engine_version"].eq(LABEL_ENGINE_VERSION).all():
        raise ValueError(
            "option-label rows mix or omit label engine versions"
        )
    for identity_column in ("setup_candidate_id",):
        if (
            labels[identity_column].isna().any()
            or labels[identity_column].astype(str).str.strip().eq("").any()
        ):
            raise ValueError(
                f"option-label {identity_column} must be non-null and non-empty"
            )
    if (
        ~labels["historical_only"].fillna(False).astype(bool)
    ).any() or labels["orders_or_live_quotes_used"].fillna(True).astype(bool).any():
        raise ValueError("option labels are not strictly historical-only")
    observed_moneyness = set(
        labels["moneyness_variant"].dropna().astype(str).str.upper()
    )
    if observed_moneyness != expected_moneyness:
        raise ValueError(
            "option-label parquet does not contain both ATM and ITM1"
        )
    if prediction_source_grain == "checkpoint_candidate":
        completion_sources = {
            "signal_complete_time",
            "underlying_entry_time",
            "eligible_from",
            "signal_time",
        }.intersection(labels.columns)
        if not completion_sources:
            raise ValueError(
                "checkpoint replay requires a causal setup completion "
                "timestamp source"
            )
    expected_candidate_id = (
        labels["setup_candidate_id"].astype(str)
        + "|moneyness="
        + labels["moneyness_variant"].astype(str).str.lower()
    )
    if not labels["candidate_id"].astype(str).eq(
        expected_candidate_id
    ).all():
        raise ValueError(
            "option-label candidate_id does not encode its moneyness variant"
        )
    variant_sets = labels.assign(
        __moneyness=labels["moneyness_variant"].astype(str).str.upper()
    ).groupby("setup_candidate_id")["__moneyness"].agg(set)
    if (
        len(variant_sets) != setup_requested
        or not variant_sets.map(lambda values: values == expected_moneyness).all()
    ):
        raise ValueError(
            "every setup_candidate_id must contain exactly ATM and ITM1"
        )
    for json_column in ("label_config_json", "cost_model_json"):
        if labels[json_column].isna().any():
            raise ValueError(
                f"option-label rows omit {json_column}"
            )
        for raw in (
            labels[json_column]
            .dropna()
            .astype(str)
            .unique()
        ):
            try:
                decoded = json.loads(raw)
            except Exception as exc:
                raise ValueError(
                    f"option-label {json_column} is invalid JSON"
                ) from exc
            if not isinstance(decoded, dict) or not decoded:
                raise ValueError(
                    f"option-label {json_column} must be a non-empty object"
                )
    audit = {
        "status": "complete_inputs_verified",
        "prediction_path": str(predictions_path),
        "prediction_sha256": _sha256(predictions_path),
        "prediction_summary": str(prediction_summary_path),
        "directional_horizon": next(iter(label_names)),
        "directional_trial_inventory": directional_inventory,
        "directional_trial_inventory_path": str(
            directional_inventory_path
        ),
        "directional_trial_inventory_sha256": (
            declared_directional_inventory_hash
        ),
        "prediction_rows": int(len(predictions)),
        "prediction_folds": int(len(role_sets)),
        "prediction_source_grain": prediction_source_grain,
        "prediction_canonical_key": prediction_canonical_key,
        "option_label_path": str(labels_path),
        "option_label_sha256": _sha256(labels_path),
        "option_label_summary": str(label_summary_path),
        "option_label_rows": int(len(labels)),
        "option_label_variants_requested": requested,
        "setup_events_requested": setup_requested,
        "source_setup_events_total": source_setup_total,
        "full_history_scope_verified": True,
        "moneyness_variants": (
            sorted(str(value).upper() for value in declared_moneyness)
            if declared_moneyness is not None
            else []
        ),
        "setup_ledger_final": True,
        "frozen_terminal_lineage": frozen_lineage,
    }
    return predictions, labels, audit


def load_policy_grid(path: Path | None) -> tuple[MoverReplayPolicy, ...]:
    payload = (
        json.loads(Path(path).read_text(encoding="utf-8"))
        if path is not None
        else DEFAULT_GRID
    )
    required = set(DEFAULT_GRID)
    missing = required.difference(payload)
    if missing:
        raise ValueError(f"policy-grid JSON missing: {sorted(missing)}")
    return make_policy_grid(
        probability_thresholds=payload["probability_thresholds"],
        top_ks=payload["top_ks"],
        minimum_evs=payload["minimum_evs"],
        expected_cost_rs=payload["expected_cost_rs"],
        rr_schedules=payload["rr_schedules"],
        setup_gates=payload["setup_gates"],
        cost_scenarios=payload["cost_scenarios"],
        probability_columns=payload["probability_columns"],
        moneyness_variants=payload["moneyness_variants"],
    )


def _write_table(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)
    frame.to_csv(
        path.with_suffix(".csv.gz"),
        index=False,
        compression="gzip",
    )


def write_historical_replay_artifacts(
    result: HistoricalMoverReplayResult,
    output: Path,
    *,
    policies: tuple[MoverReplayPolicy, ...],
) -> None:
    """Persist the complete trial inventory and untouched-test audit."""

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    tables = {
        "merged_prediction_option_audit": result.merged,
        "validation_policy_leaderboard": result.policy_leaderboard,
        "frozen_fold_policies": result.fold_policies,
        "test_all_candidates": result.test_diagnostics,
        "test_policy_selected": result.test_selected,
        "test_portfolio_accepted": result.test_accepted,
        "test_rejected": result.test_rejected,
        "test_individual_setup_counterfactuals": (
            result.setup_counterfactuals
        ),
        "test_all_candidate_selection_attribution": (
            result.all_candidate_selection_attribution
        ),
        "portfolio_decisions": result.portfolio.decisions,
        "portfolio_equity_curve": result.portfolio.equity_curve,
        "portfolio_daily_metrics": result.portfolio.daily_metrics,
        "portfolio_rejection_summary": result.portfolio.rejection_summary,
        "stage_diagnostics": result.stage_diagnostics,
        "reason_diagnostics": result.reason_diagnostics,
        "session_block_bootstrap_ci": result.bootstrap_ci,
        "accepted_trade_cost_stress": result.cost_stress_diagnostics,
        "validation_chronological_partition": (
            result.validation_partition_audit
        ),
        "option_hit_calibration_audit": (
            result.option_hit_calibration_audit
        ),
        "option_hit_calibration_evaluation": (
            result.option_hit_calibration_evaluation
        ),
        "test_trade_cadence_by_session": result.trade_cadence_by_session,
        "promotion_gates": result.promotion_gates,
    }
    for name, frame in tables.items():
        _write_table(frame, output / f"{name}.parquet")
    for name, frame in result.breakdowns.items():
        _write_table(frame, output / f"breakdown_{name}.parquet")

    policy_inventory = {
        "unique_policy_variants": len(
            {policy.policy_id for policy in policies}
        ),
        "fold_policy_evaluations": result.summary[
            "validation_policy_evaluations_tried"
        ],
        "policies": [
            {"policy_id": policy.policy_id, **asdict(policy)}
            for policy in policies
        ],
        "outer_test_choices_frozen": True,
    }
    write_json_atomic(output / "policy_trial_inventory.json", policy_inventory)
    write_json_atomic(
        output / "search_adjusted_sharpe.json",
        result.search_adjusted_sharpe,
    )
    write_json_atomic(
        output / "global_trial_inventory.json",
        result.global_trial_inventory,
    )
    write_json_atomic(output / "summary.json", result.summary)


def run(
    *,
    predictions_path: Path,
    labels_path: Path,
    output: Path,
    policies: tuple[MoverReplayPolicy, ...],
    join_columns: tuple[str, ...],
    portfolio_config: PortfolioReplayConfig,
    search_config: PolicySearchConfig,
    bootstrap_samples: int,
    bootstrap_seed: int,
    minimum_required_daily_trades: int,
) -> HistoricalMoverReplayResult:
    predictions, labels, input_audit = audit_historical_replay_inputs(
        predictions_path,
        labels_path,
    )
    selected_horizons = set(
        predictions["label_name"].dropna().astype(str)
    )
    if len(selected_horizons) != 1:
        raise ValueError("global inventory requires one selected horizon")
    global_trial_inventory = combine_global_trial_inventory(
        directional_inventory=input_audit[
            "directional_trial_inventory"
        ],
        policies=policies,
        selected_directional_horizon=next(iter(selected_horizons)),
        outer_folds=sorted(
            pd.to_numeric(
                predictions["evaluation_fold"], errors="coerce"
            )
            .dropna()
            .astype(int)
            .unique()
        ),
        prediction_sha256=input_audit["prediction_sha256"],
        option_label_sha256=input_audit["option_label_sha256"],
    )
    result = run_historical_mover_replay(
        predictions,
        labels,
        policies=policies,
        portfolio_config=portfolio_config,
        search_config=search_config,
        join_columns=join_columns,
        bootstrap_samples=bootstrap_samples,
        bootstrap_seed=bootstrap_seed,
        minimum_required_daily_trades=minimum_required_daily_trades,
        input_scope_verified=True,
        global_trial_inventory=global_trial_inventory,
    )
    result.summary["input_artifact_audit"] = input_audit
    write_historical_replay_artifacts(result, output, policies=policies)
    print(json.dumps(result.summary, indent=2, default=str))
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--option-labels", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--policy-grid", type=Path)
    parser.add_argument(
        "--join-columns",
        default="episode_id",
        help=(
            "comma-separated keys for legacy first-entry predictions; "
            "checkpoint-grain predictions are auto-detected and causally "
            "joined as-of signal completion"
        ),
    )
    parser.add_argument("--initial-equity", type=float, default=1_000_000.0)
    parser.add_argument("--max-simultaneous", type=int, default=5)
    parser.add_argument("--max-per-symbol", type=int, default=1)
    parser.add_argument("--max-daily-trades", type=int, default=10)
    parser.add_argument("--max-daily-risk", type=float)
    parser.add_argument("--minimum-validation-trades", type=int, default=30)
    parser.add_argument("--minimum-validation-sessions", type=int, default=20)
    parser.add_argument(
        "--minimum-counterfactual-coverage", type=float, default=0.95
    )
    parser.add_argument(
        "--minimum-mean-session-net-r", type=float, default=0.0
    )
    parser.add_argument(
        "--target-calibration-fraction", type=float, default=0.5
    )
    parser.add_argument(
        "--minimum-target-calibration-rows", type=int, default=50
    )
    parser.add_argument(
        "--minimum-target-calibration-sessions", type=int, default=10
    )
    parser.add_argument(
        "--minimum-target-class-count", type=int, default=5
    )
    parser.add_argument(
        "--minimum-policy-selection-sessions", type=int, default=10
    )
    parser.add_argument(
        "--target-calibration-shrinkage", type=float, default=25.0
    )
    parser.add_argument("--bootstrap-samples", type=int, default=2_000)
    parser.add_argument("--bootstrap-seed", type=int, default=73)
    parser.add_argument(
        "--minimum-required-daily-trades", type=int, default=3
    )
    args = parser.parse_args()

    policies = load_policy_grid(args.policy_grid)
    join_columns = tuple(
        item.strip()
        for item in args.join_columns.split(",")
        if item.strip()
    )
    portfolio = PortfolioReplayConfig(
        initial_equity_rupees=args.initial_equity,
        max_simultaneous_positions=args.max_simultaneous,
        max_positions_per_symbol=args.max_per_symbol,
        max_daily_trades=args.max_daily_trades,
        max_daily_risk_rupees=args.max_daily_risk,
    )
    search = PolicySearchConfig(
        minimum_validation_trades=args.minimum_validation_trades,
        minimum_validation_sessions=args.minimum_validation_sessions,
        minimum_counterfactual_coverage=(
            args.minimum_counterfactual_coverage
        ),
        minimum_mean_session_net_r=args.minimum_mean_session_net_r,
        allow_abstain=True,
        target_calibration_fraction=args.target_calibration_fraction,
        minimum_target_calibration_rows=(
            args.minimum_target_calibration_rows
        ),
        minimum_target_calibration_sessions=(
            args.minimum_target_calibration_sessions
        ),
        minimum_target_class_count=args.minimum_target_class_count,
        minimum_policy_selection_sessions=(
            args.minimum_policy_selection_sessions
        ),
        target_calibration_shrinkage=args.target_calibration_shrinkage,
    )
    run(
        predictions_path=args.predictions,
        labels_path=args.option_labels,
        output=args.output,
        policies=policies,
        join_columns=join_columns,
        portfolio_config=portfolio,
        search_config=search,
        bootstrap_samples=args.bootstrap_samples,
        bootstrap_seed=args.bootstrap_seed,
        minimum_required_daily_trades=(
            args.minimum_required_daily_trades
        ),
    )


if __name__ == "__main__":
    main()
