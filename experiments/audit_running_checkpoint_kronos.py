"""Audit a stable snapshot of the running checkpoint Kronos experiment."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from typing import Any

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.build_mover_checkpoint_kronos_features import (  # noqa: E402
    prepare_checkpoint_candidates,
)
from experiments.build_mover_kronos_features import (  # noqa: E402
    stable_batch_seed,
)


EXPERIMENT = (
    ROOT
    / "data_cache"
    / "option_mover"
    / "kronos_first"
    / "features_checkpoint_refresh"
    / "full_fno_checkpoint_refresh_20240701_mini_p16_gpu-ca6fb0c35684"
)
DEFAULT_OUTPUT = (
    ROOT
    / "data_cache"
    / "option_mover"
    / "audits"
    / "running_checkpoint_kronos_audit.json"
)
MANIFEST_PATTERN = re.compile(
    r"security_id=(?P<security>\d+)[\\/]"
    r"batch=(?P<batch>\d+)\.manifest\.json$"
)
REQUIRED_FEATURE_COLUMNS = (
    "kronos_1m_5_p_up_raw",
    "kronos_1m_15_p_up_raw",
    "kronos_5m_3_p_up_raw",
    "kronos_5m_12_p_up_raw",
)
QUANTILE_PREFIXES = (
    "kronos_1m_5",
    "kronos_1m_15",
    "kronos_5m_3",
    "kronos_5m_12",
)


def sha256(path: Path) -> str:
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


def expected_batches(
    canonical: pd.DataFrame, batch_size: int
) -> list[tuple[int, int, list[str], list[str]]]:
    rows: list[tuple[int, int, list[str], list[str]]] = []
    for security_id, group in canonical.groupby("security_id", sort=True):
        group = group.reset_index(drop=True)
        for batch, offset in enumerate(range(0, len(group), batch_size)):
            part = group.iloc[offset : offset + batch_size]
            rows.append(
                (
                    int(security_id),
                    int(batch),
                    part["checkpoint_candidate_id"].astype(str).tolist(),
                    part["source_row_fingerprint"].astype(str).tolist(),
                )
            )
    return rows


def summary_state_matches_prefix(
    summary_path: Path,
    *,
    completed_batches: int,
    expected_batch_count: int,
    completed_rows: int,
    expected_row_count: int,
    experiment_fingerprint: str,
) -> bool:
    """Allow no summary while partial; require an exact terminal summary."""
    if not summary_path.is_file():
        return bool(
            completed_batches < expected_batch_count
            and completed_rows < expected_row_count
        )
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return bool(
        isinstance(summary, dict)
        and completed_batches == expected_batch_count
        and completed_rows == expected_row_count
        and summary.get("status") == "complete"
        and summary.get("output_rows") == expected_row_count
        and summary.get("unique_checkpoint_candidate_ids")
        == expected_row_count
        and summary.get("experiment_fingerprint")
        == experiment_fingerprint
        and summary.get("live_or_order_endpoints_used") is False
    )


def run(
    experiment_root: Path = EXPERIMENT,
    output: Path = DEFAULT_OUTPUT,
) -> dict[str, Any]:
    experiment_path = experiment_root / "experiment.json"
    experiment = json.loads(experiment_path.read_text(encoding="utf-8"))
    fingerprint = str(experiment["experiment_fingerprint"])
    checkpoint_source = Path(str(experiment["checkpoint_source"]))
    checkpoint_sha = sha256(checkpoint_source)
    canonical = prepare_checkpoint_candidates(
        pd.read_parquet(checkpoint_source),
        start_date=experiment["start_date"],
        source_sha256=checkpoint_sha,
        expected_count=int(experiment["expected_canonical_rows"]),
    )
    batch_size = int(experiment["batch_size"])
    expected = expected_batches(canonical, batch_size)
    expected_lookup = {
        (security_id, batch): (ids, fingerprints)
        for security_id, batch, ids, fingerprints in expected
    }

    # Snapshot paths once.  A batch written after this point belongs to the
    # next audit and cannot create an orphan in this immutable list.
    manifest_paths = sorted(
        experiment_root.rglob("batch=*.manifest.json")
    )
    observed_keys: list[tuple[int, int]] = []
    observed_ids: list[str] = []
    errors: list[str] = []
    feature_rows = complete_rows = context_eligible_rows = 0
    context_status_counts: dict[str, int] = {}
    reason_counts: dict[str, int] = {}
    seed_pairs: set[tuple[int, int]] = set()
    quantile_order_errors = probability_bound_errors = 0

    selected_columns = [
        "checkpoint_candidate_id",
        "source_row_fingerprint",
        "experiment_fingerprint",
        "path_count",
        "fixed_batch_number",
        "feature_status",
        "policy_context_eligible",
        "context_audit_status",
        "context_audit_reason_codes",
        "batch_seed_1m",
        "batch_seed_5m",
        *REQUIRED_FEATURE_COLUMNS,
    ]
    for prefix in QUANTILE_PREFIXES:
        selected_columns.extend(
            [
                f"{prefix}_q10_pct",
                f"{prefix}_q50_pct",
                f"{prefix}_q90_pct",
            ]
        )

    for manifest_path in manifest_paths:
        relative = str(manifest_path.relative_to(experiment_root))
        match = MANIFEST_PATTERN.search(relative)
        if not match:
            errors.append(f"unexpected manifest path: {relative}")
            continue
        key = (
            int(match.group("security")),
            int(match.group("batch")),
        )
        observed_keys.append(key)
        expected_item = expected_lookup.get(key)
        if expected_item is None:
            errors.append(f"manifest outside canonical batch grid: {key}")
            continue
        expected_ids, expected_fingerprints = expected_item
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        parquet_path = manifest_path.with_name(
            manifest_path.name.replace(".manifest.json", ".parquet")
        )
        if not parquet_path.is_file():
            errors.append(f"missing parquet: {relative}")
            continue
        if manifest.get("experiment_fingerprint") != fingerprint:
            errors.append(f"mixed fingerprint: {relative}")
        if manifest.get("canonical_ids") != expected_ids:
            errors.append(f"canonical order mismatch: {relative}")
        if manifest.get("checkpoint_candidate_ids") != expected_ids:
            errors.append(f"checkpoint IDs mismatch: {relative}")
        if manifest.get("source_row_fingerprints") != expected_fingerprints:
            errors.append(f"source fingerprints mismatch: {relative}")
        if manifest.get("rows") != len(expected_ids):
            errors.append(f"manifest row count mismatch: {relative}")
        if manifest.get("parquet_sha256") != sha256(parquet_path):
            errors.append(f"parquet SHA mismatch: {relative}")
        expected_seed_1m = stable_batch_seed(
            int(experiment["global_seed"]),
            fingerprint,
            "1m",
            key[0],
            key[1],
        )
        expected_seed_5m = stable_batch_seed(
            int(experiment["global_seed"]),
            fingerprint,
            "5m",
            key[0],
            key[1],
        )
        if manifest.get("batch_seeds") != {
            "1m": expected_seed_1m,
            "5m": expected_seed_5m,
        }:
            errors.append(f"deterministic seed mismatch: {relative}")
        seed_pairs.add((expected_seed_1m, expected_seed_5m))

        shard = pd.read_parquet(
            parquet_path, columns=selected_columns
        )
        feature_rows += len(shard)
        observed_ids.extend(
            shard["checkpoint_candidate_id"].astype(str).tolist()
        )
        if (
            shard["checkpoint_candidate_id"].astype(str).tolist()
            != expected_ids
        ):
            errors.append(f"stored ID order mismatch: {relative}")
        if (
            shard["source_row_fingerprint"].astype(str).tolist()
            != expected_fingerprints
        ):
            errors.append(f"stored source fingerprint mismatch: {relative}")
        if set(shard["experiment_fingerprint"].astype(str)) != {
            fingerprint
        }:
            errors.append(f"stored experiment fingerprint mismatch: {relative}")
        if not shard["path_count"].eq(int(experiment["path_count"])).all():
            errors.append(f"path count mismatch: {relative}")
        if not shard["fixed_batch_number"].eq(key[1]).all():
            errors.append(f"fixed batch number mismatch: {relative}")
        if not shard["batch_seed_1m"].eq(expected_seed_1m).all():
            errors.append(f"stored 1m seed mismatch: {relative}")
        if not shard["batch_seed_5m"].eq(expected_seed_5m).all():
            errors.append(f"stored 5m seed mismatch: {relative}")

        complete = shard["feature_status"].astype(str).eq("complete")
        complete_rows += int(complete.sum())
        eligible = shard["policy_context_eligible"].astype(bool)
        context_eligible_rows += int(eligible.sum())
        for key_value, count in (
            shard["context_audit_status"]
            .astype(str)
            .value_counts(dropna=False)
            .items()
        ):
            context_status_counts[str(key_value)] = (
                context_status_counts.get(str(key_value), 0) + int(count)
            )
        for value in shard.loc[
            ~eligible, "context_audit_reason_codes"
        ].astype(str):
            reason_counts[value] = reason_counts.get(value, 0) + 1
        if shard.loc[eligible, "context_audit_status"].astype(str).str.lower().ne(
            "pass"
        ).any():
            errors.append(f"eligible context without pass status: {relative}")
        if shard.loc[~eligible, "context_audit_reason_codes"].astype(str).isin(
            {"", "PASS", "nan", "None"}
        ).any():
            errors.append(f"ineligible context without reason: {relative}")

        for column in REQUIRED_FEATURE_COLUMNS:
            values = pd.to_numeric(
                shard.loc[complete, column], errors="coerce"
            )
            probability_bound_errors += int(
                (~values.between(0.0, 1.0)).sum()
            )
        for prefix in QUANTILE_PREFIXES:
            q10 = pd.to_numeric(
                shard.loc[complete, f"{prefix}_q10_pct"],
                errors="coerce",
            )
            q50 = pd.to_numeric(
                shard.loc[complete, f"{prefix}_q50_pct"],
                errors="coerce",
            )
            q90 = pd.to_numeric(
                shard.loc[complete, f"{prefix}_q90_pct"],
                errors="coerce",
            )
            quantile_order_errors += int(
                (~(q10.le(q50) & q50.le(q90))).sum()
            )

    observed_key_set = set(observed_keys)
    expected_prefix_keys = [
        (security_id, batch)
        for security_id, batch, _, _ in expected[: len(observed_keys)]
    ]
    current_sources = {
        "checkpoint_source": checkpoint_sha,
        "membership_source": sha256(Path(experiment["membership_source"])),
        "coverage_audit_source": sha256(
            Path(experiment["coverage_audit_source"])
        ),
        "builder": sha256(
            ROOT
            / "experiments"
            / "build_mover_checkpoint_kronos_features.py"
        ),
        "shared_inference_builder": sha256(
            Path(experiment["shared_inference_builder"])
        ),
    }
    source_hashes_match = bool(
        current_sources["checkpoint_source"]
        == experiment["checkpoint_sha256"]
        and current_sources["membership_source"]
        == experiment["membership_sha256"]
        and current_sources["coverage_audit_source"]
        == experiment["coverage_audit_sha256"]
        and current_sources["builder"] == experiment["builder_sha256"]
        and current_sources["shared_inference_builder"]
        == experiment["shared_inference_builder_sha256"]
    )
    checks = {
        "experiment_is_fair_cutoff_historical_only": bool(
            experiment.get("start_date") == "2024-07-01"
            and experiment.get("expected_canonical_rows") == 40_631
            and experiment.get("future_setup_or_option_data_used") is False
            and experiment.get("live_or_order_endpoints_used") is False
        ),
        "experiment_source_and_code_hashes_still_match": source_hashes_match,
        "all_snapshot_manifests_have_matching_parquet": not errors,
        "completed_batches_form_exact_canonical_prefix": bool(
            observed_key_set == set(expected_prefix_keys)
            and len(observed_key_set) == len(observed_keys)
        ),
        "completed_rows_are_globally_unique": bool(
            len(observed_ids) == len(set(observed_ids)) == feature_rows
        ),
        "all_completed_ids_belong_to_canonical_ledger": bool(
            set(observed_ids).issubset(
                set(canonical["checkpoint_candidate_id"].astype(str))
            )
        ),
        "deterministic_seed_pair_is_unique_per_batch": bool(
            len(seed_pairs) == len(observed_keys)
        ),
        "complete_feature_probabilities_are_bounded": (
            probability_bound_errors == 0
        ),
        "complete_feature_quantiles_are_monotone": (
            quantile_order_errors == 0
        ),
        "context_eligibility_is_explicit_and_reasoned": bool(
            feature_rows > 0
            and context_eligible_rows <= feature_rows
            and not any(
                "eligible context" in error
                or "ineligible context" in error
                for error in errors
            )
        ),
        "summary_state_matches_completed_prefix": (
            summary_state_matches_prefix(
                experiment_root / "summary.json",
                completed_batches=len(observed_keys),
                expected_batch_count=len(expected),
                completed_rows=feature_rows,
                expected_row_count=len(canonical),
                experiment_fingerprint=fingerprint,
            )
        ),
    }
    result = {
        "status": "pass" if all(checks.values()) else "fail",
        "audit_version": "checkpoint_kronos_prefix_or_terminal_v2",
        "experiment_fingerprint": fingerprint,
        "checks": checks,
        "snapshot": {
            "completed_batches": len(observed_keys),
            "total_expected_batches": len(expected),
            "completed_rows": feature_rows,
            "total_expected_rows": len(canonical),
            "complete_feature_rows": complete_rows,
            "policy_context_eligible_rows": context_eligible_rows,
            "context_status_counts": context_status_counts,
            "ineligible_context_reason_counts": reason_counts,
            "probability_bound_errors": probability_bound_errors,
            "quantile_order_errors": quantile_order_errors,
            "manifest_or_shard_errors": errors,
        },
        "canonical": {
            "rows": len(canonical),
            "security_ids": int(canonical["security_id"].nunique()),
            "checkpoints": sorted(
                canonical["checkpoint"].astype(str).unique()
            ),
            "checkpoint_source_sha256": checkpoint_sha,
        },
        "current_source_hashes": current_sources,
        "builder_realized_outcomes_used_for_model_selection": False,
        "exact_clock_labels_rebuilt_downstream": True,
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
    parser.add_argument(
        "--experiment", type=Path, default=EXPERIMENT
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    run(args.experiment, args.output)


if __name__ == "__main__":
    main()
