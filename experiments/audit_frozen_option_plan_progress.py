"""Audit the frozen option plan and its immutable acquisition prefix."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import sys
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.supervise_frozen_mover_option_history import (
    _load_plan_frame,
    verify_frozen_plan,
)


RUN_ROOT = (
    ROOT
    / "data_cache"
    / "option_mover"
    / "historical_option_labels"
    / "runs"
    / "run_d7dd4ab256b6dc64428b"
)
DEFAULT_FREEZE = (
    RUN_ROOT / "frozen_plan_provenance_c481976f42fd267e740cb99a.json"
)
DEFAULT_PROGRESS = (
    ROOT
    / "data_cache"
    / "option_mover"
    / "historical_option_labels"
    / "frozen_progress"
    / "progress_c481976f42fd267e740cb99a.sqlite3"
)
DEFAULT_OUTPUT = (
    ROOT
    / "data_cache"
    / "option_mover"
    / "audits"
    / "frozen_option_plan_progress_audit.json"
)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json_atomic(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, default=str),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def json_objects(values: pd.Series) -> list[dict[str, Any]]:
    return [
        json.loads(value)
        for value in values.dropna().astype(str).drop_duplicates()
    ]


def run(
    *,
    freeze_path: Path = DEFAULT_FREEZE,
    progress_path: Path = DEFAULT_PROGRESS,
    output: Path = DEFAULT_OUTPUT,
    deep_hash_prefix: bool = True,
) -> dict[str, Any]:
    freeze = verify_frozen_plan(freeze_path)
    plan = _load_plan_frame(freeze)
    acquisition_order = dict(plan.attrs["acquisition_order_audit"])

    label_configs = json_objects(plan["label_config_json"])
    cost_models = json_objects(plan["cost_model_json"])
    planned = plan["archive_status"].astype(str).eq("planned")
    planned_rows = plan.loc[planned].copy()
    candidates = planned_rows["candidate"].map(json.loads)
    metadata = planned_rows["contract_metadata"].map(json.loads)

    signal_start = pd.to_datetime(planned_rows["signal_time"])
    signal_complete = pd.Series(
        pd.to_datetime(
            [value["signal_complete_time"] for value in candidates]
        ),
        index=planned_rows.index,
    )
    option_entry = pd.to_datetime(planned_rows["underlying_entry_time"])
    entry_session = pd.Series(
        pd.to_datetime([value["entry_session"] for value in metadata]),
        index=planned_rows.index,
    ).dt.normalize()
    second_session = pd.Series(
        pd.to_datetime(
            [value["second_holding_session"] for value in metadata]
        ),
        index=planned_rows.index,
    ).dt.normalize()
    snapshot_date = pd.Series(
        pd.to_datetime([value["snapshot_date"] for value in metadata]),
        index=planned_rows.index,
    ).dt.normalize()
    survives_through = pd.Series(
        pd.to_datetime(
            [
                value["contract_survival_required_through"]
                for value in metadata
            ]
        ),
        index=planned_rows.index,
    ).dt.normalize()
    expiry = pd.to_datetime(planned_rows["contract_expiry"]).dt.normalize()
    request_start = pd.to_datetime(planned_rows["request_start"]).dt.normalize()
    request_end = pd.to_datetime(
        planned_rows["request_end_exclusive"]
    ).dt.normalize()

    with sqlite3.connect(progress_path) as connection:
        progress = pd.read_sql_query(
            """
            SELECT work_index, candidate_id, input_fingerprint,
                   completion_kind, archive_status, label_path,
                   label_sha256, finalized_at
            FROM finalized ORDER BY work_index
            """,
            connection,
        )
        metadata_rows = dict(
            connection.execute("SELECT key, value FROM metadata").fetchall()
        )
    prefix = plan.iloc[: len(progress)]
    contiguous = progress["work_index"].tolist() == list(
        range(len(progress))
    )
    candidate_match = bool(
        np.array_equal(
            progress["candidate_id"].astype(str).to_numpy(),
            prefix["candidate_id"].astype(str).to_numpy(),
        )
    )
    fingerprint_match = bool(
        np.array_equal(
            progress["input_fingerprint"].astype(str).to_numpy(),
            prefix["input_fingerprint"].astype(str).to_numpy(),
        )
    )
    immutable = progress["completion_kind"].eq("immutable_label")
    diagnostic = progress["completion_kind"].eq("manifest_diagnostic")
    deep_hash_failures = 0
    missing_label_files = 0
    if deep_hash_prefix:
        for row in progress.loc[immutable].itertuples(index=False):
            path = Path(str(row.label_path))
            if not path.is_file():
                missing_label_files += 1
            elif file_sha256(path) != str(row.label_sha256):
                deep_hash_failures += 1

    setup_variant_counts = (
        plan.groupby("setup_candidate_id")["moneyness_variant"]
        .agg(lambda values: set(values.astype(str)))
    )
    declared_directions = candidates.map(
        lambda value: str(value["declared_direction"])
    )
    option_types = planned_rows["option_type"].astype(str).str.lower()
    direction_type_match = bool(
        np.array_equal(
            declared_directions.to_numpy(), option_types.to_numpy()
        )
    )
    expected_roll = expiry.ne(
        pd.Series(
            pd.to_datetime(
                [value["front_expiry"] for value in metadata]
            ),
            index=planned_rows.index,
        ).dt.normalize()
    )

    checks = {
        "freeze_status_and_all_manifest_checks_pass": bool(
            freeze.get("status") == "frozen"
            and all(freeze["manifest_audit"]["checks"].values())
        ),
        "exact_158760_rows_and_79380_setup_pairs": bool(
            len(plan) == 158_760
            and plan["setup_candidate_id"].nunique() == 79_380
        ),
        "exact_atm_itm1_pair_for_every_setup": bool(
            setup_variant_counts.map(
                lambda values: values == {"ATM", "ITM1"}
            ).all()
        ),
        "candidate_and_input_fingerprints_are_unique": bool(
            plan["candidate_id"].nunique() == len(plan)
            and plan["input_fingerprint"].nunique() == len(plan)
        ),
        "all_rows_are_historical_only_and_no_order": bool(
            plan["historical_only"].fillna(False).astype(bool).all()
            and not plan["orders_or_live_quotes_used"]
            .fillna(True)
            .astype(bool)
            .any()
        ),
        "label_engine_is_fixed_latency_stress_v7": bool(
            plan["label_engine_version"]
            .astype(str)
            .eq(
                "fixed_strike_long_option_v7_endpoint_one_based_"
                "expiry_latency_stress"
            )
            .all()
        ),
        "one_minute_after_completed_five_minute_signal": bool(
            (signal_complete - signal_start)
            .dt.total_seconds()
            .eq(5 * 60)
            .all()
            and (option_entry - signal_complete)
            .dt.total_seconds()
            .eq(60)
            .all()
        ),
        "entry_and_exit_span_exactly_two_trading_sessions": bool(
            entry_session.eq(request_start).all()
            and second_session.gt(entry_session).all()
            and request_end.eq(second_session + pd.Timedelta(days=1)).all()
        ),
        "contract_metadata_is_strictly_point_in_time": bool(
            snapshot_date.lt(entry_session).all()
        ),
        "contract_survives_through_second_session": bool(
            survives_through.eq(second_session).all()
            and expiry.ge(second_session).all()
        ),
        "expiry_code_is_one_based_near_or_next": bool(
            set(
                pd.to_numeric(
                    planned_rows["expiry_code"], errors="raise"
                ).astype(int)
            )
            <= {1, 2}
        ),
        "roll_flag_matches_selected_nonfront_expiry": bool(
            np.array_equal(
                expected_roll.to_numpy(),
                planned_rows["request_crosses_front_expiry"]
                .astype(bool)
                .to_numpy(),
            )
        ),
        "option_type_matches_frozen_signal_direction": (
            direction_type_match
        ),
        "label_policy_requires_full_path_and_latency": bool(
            len(label_configs) == 2
            and all(
                config.get("minimum_fixed_path_coverage") == 1.0
                and config.get("minimum_entry_latency_minutes") == 1
                and config.get("latency_stress_additional_minutes") == 1
                and config.get("signal_bar_minutes") == 5
                for config in label_configs
            )
        ),
        "liquidity_policy_is_pre_entry_only": bool(
            len(label_configs) == 2
            and all(
                config.get("minimum_pre_entry_volume") == 1_000.0
                and config.get("minimum_pre_entry_oi") == 5_000.0
                for config in label_configs
            )
        ),
        "date_aware_nse_cost_policy_is_frozen": bool(
            plan["cost_model_policy"]
            .astype(str)
            .eq("leg_date_aware_nse_options_statutory_v2")
            .all()
            and len(cost_models) >= 1
            and all(
                model.get("brokerage_per_order") == 20.0
                and model.get("slippage_pct_per_side") == 0.5
                for model in cost_models
            )
        ),
        "mature_first_order_preserves_complete_identity_set": bool(
            acquisition_order["identity_set_preserved"]
            and acquisition_order["archive_maturity_gate_unchanged"]
            and acquisition_order["deferred_recent_rows"] == 224
            and acquisition_order["nondeferred_rows"] == 158_536
        ),
        "progress_is_exact_contiguous_acquisition_prefix": bool(
            contiguous and candidate_match and fingerprint_match
        ),
        "progress_rows_are_unique": bool(
            progress["candidate_id"].nunique() == len(progress)
            and progress["input_fingerprint"].nunique() == len(progress)
        ),
        "diagnostics_have_no_fake_label_artifact": bool(
            progress.loc[diagnostic, "label_path"].isna().all()
            and progress.loc[diagnostic, "label_sha256"].isna().all()
        ),
        "immutable_labels_have_recorded_artifact_hashes": bool(
            progress.loc[immutable, "label_path"].notna().all()
            and progress.loc[immutable, "label_sha256"].notna().all()
        ),
        "immutable_label_files_exist": missing_label_files == 0,
        "immutable_label_hashes_match": deep_hash_failures == 0,
        "progress_metadata_binds_exact_freeze": bool(
            metadata_rows.get("freeze_id") == freeze["freeze_id"]
            and metadata_rows.get("plan_manifest_sha256")
            == freeze["artifacts"]["plan_manifest"]["sha256"]
            and metadata_rows.get("total_rows") == str(len(plan))
        ),
    }
    result = {
        "status": "pass" if all(checks.values()) else "fail",
        "audit_version": "frozen_option_plan_progress_v1",
        "freeze_id": freeze["freeze_id"],
        "checks": checks,
        "plan": {
            "rows": int(len(plan)),
            "setup_candidates": int(
                plan["setup_candidate_id"].nunique()
            ),
            "planned_acquisition_rows": int(planned.sum()),
            "diagnostic_or_unavailable_rows": int((~planned).sum()),
            "moneyness_variants": sorted(
                plan["moneyness_variant"].astype(str).unique()
            ),
            "expiry_code_counts": {
                str(int(key)): int(value)
                for key, value in planned_rows["expiry_code"]
                .astype(int)
                .value_counts()
                .items()
            },
            "request_calendar_day_counts": {
                str(int(key)): int(value)
                for key, value in (
                    (request_end - request_start).dt.days
                )
                .value_counts()
                .items()
            },
            "label_config": label_configs,
            "cost_model_versions": cost_models,
        },
        "acquisition_order": acquisition_order,
        "progress_snapshot": {
            "finalized_rows": int(len(progress)),
            "immutable_labels": int(immutable.sum()),
            "manifest_diagnostics": int(diagnostic.sum()),
            "archive_status_counts": {
                str(key): int(value)
                for key, value in progress["archive_status"]
                .value_counts(dropna=False)
                .items()
            },
            "deep_hash_prefix": bool(deep_hash_prefix),
            "missing_label_files": int(missing_label_files),
            "label_hash_failures": int(deep_hash_failures),
        },
        "future_setup_or_option_outcomes_used_for_selection": False,
        "historical_endpoint_only": True,
        "live_or_order_endpoints_used": False,
        "promotion_verdict": "REJECT_PENDING_COMPLETE_BACKTEST",
    }
    write_json_atomic(output, result)
    print(json.dumps(result, indent=2, sort_keys=True))
    if result["status"] != "pass":
        raise SystemExit(1)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze", type=Path, default=DEFAULT_FREEZE)
    parser.add_argument("--progress", type=Path, default=DEFAULT_PROGRESS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--skip-deep-hash-prefix", action="store_true")
    args = parser.parse_args()
    run(
        freeze_path=args.freeze,
        progress_path=args.progress,
        output=args.output,
        deep_hash_prefix=not args.skip_deep_hash_prefix,
    )


if __name__ == "__main__":
    main()
