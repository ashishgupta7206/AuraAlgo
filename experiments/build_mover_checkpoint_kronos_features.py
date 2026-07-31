"""Deterministic Kronos features refreshed for every accumulated checkpoint.

This is the corrected checkpoint-grain companion to
``build_mover_kronos_features.py``.  The original first-entry builder is kept
immutable because it may be running as a frozen baseline experiment.

The canonical input is ``candidate_checkpoints.parquet``.  Every accumulated
candidate at every accepted hourly checkpoint receives a fresh 1m and 5m
forecast.  Rows before the fair post-Kronos-pretraining cutoff (2024-07-01) are
excluded.  No setup or option outcome is consulted.

The script reuses the frozen inference implementation from the original
builder, but owns its checkpoint-grain provenance, manifests, resume checks,
and strict reviewed-calendar context audit.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from experiments.build_mover_kronos_features import (  # noqa: E402
    _batch_paths,
    _minute_store_identity,
    _parse_horizons,
    _sha256_file,
    _static_provenance,
    _write_batch_atomic,
    build_feature_batch,
)
from kronos_dhan.config import CACHE_DIR, load_config  # noqa: E402
from kronos_dhan.context_cadence_audit import (  # noqa: E402
    audit_episode_contexts,
    build_reviewed_bar_schedule,
)
from kronos_dhan.kronos_model import KronosForecaster  # noqa: E402
from kronos_dhan.minute_csv import (  # noqa: E402
    read_security_csv,
    resample_one_to_five,
    write_json_atomic,
)
from kronos_dhan.mover_kronos import (  # noqa: E402
    MODEL_CONTEXT_BARS,
    contexts_for_decision,
)
from kronos_dhan.option_mover import CHECKPOINTS  # noqa: E402


CHECKPOINTS_SOURCE = (
    CACHE_DIR
    / "option_mover"
    / "kronos_first"
    / "candidate_checkpoints.parquet"
)
MINUTE_ROOT = CACHE_DIR / "option_mover" / "one_minute_csv"
MEMBERSHIP = CACHE_DIR / "fno_history" / "daily_membership.parquet"
COVERAGE_AUDIT = (
    CACHE_DIR
    / "option_mover"
    / "true_watchlists"
    / "coverage_audit.parquet"
)
OUT = (
    CACHE_DIR
    / "option_mover"
    / "kronos_first"
    / "features_checkpoint_refresh"
)

FAIR_START_DATE = pd.Timestamp("2024-07-01")
EXPECTED_FAIR_CANDIDATES = 40_631
CHECKPOINT_LABELS = tuple(value.strftime("%H:%M") for value in CHECKPOINTS)
SHARED_BUILDER = ROOT / "experiments" / "build_mover_kronos_features.py"
CONTEXT_AUDIT_MODULE = ROOT / "kronos_dhan" / "context_cadence_audit.py"

REQUIRED_CHECKPOINT_COLUMNS = frozenset(
    {
        "date",
        "checkpoint",
        "decision_time",
        "episode_id",
        "checkpoint_candidate_id",
        "symbol",
        "first_checkpoint",
        "first_side",
        "first_rank",
        "first_return_pct",
        "desired_direction",
        "desired_sign",
        "in_accumulated_pool",
        "in_exact_current_ten",
        "candidate_cohort",
        "new_this_checkpoint",
        "current_rank",
        "current_return_pct",
        "exact_current_count",
        "accumulated_count",
        "security_id",
    }
)


def _canonical_json(payload: Any) -> bytes:
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")


def _strict_boolean(series: pd.Series, *, column: str) -> pd.Series:
    """Normalize a boolean column without accepting arbitrary truthy strings."""

    if pd.api.types.is_bool_dtype(series.dtype):
        if series.isna().any():
            raise ValueError(f"{column} contains missing values")
        return series.astype(bool)
    normalized = series.astype("string").str.strip().str.lower()
    valid = normalized.isin({"true", "false", "1", "0", "yes", "no"})
    if normalized.isna().any() or not bool(valid.all()):
        invalid = sorted(normalized.loc[~valid].dropna().unique().tolist())
        raise ValueError(f"{column} contains invalid booleans: {invalid[:5]}")
    return normalized.isin({"true", "1", "yes"})


def _checkpoint_row_fingerprint(
    row: pd.Series,
    *,
    source_sha256: str,
) -> str:
    payload = {
        "checkpoint_candidate_id": str(row["checkpoint_candidate_id"]),
        "episode_id": str(row["episode_id"]),
        "decision_time": pd.Timestamp(row["decision_time"]).isoformat(),
        "symbol": str(row["symbol"]),
        "security_id": int(row["security_id"]),
        "desired_sign": int(row["desired_sign"]),
        "source_sha256": str(source_sha256),
    }
    return hashlib.sha256(_canonical_json(payload)).hexdigest()


def prepare_checkpoint_candidates(
    frame: pd.DataFrame,
    *,
    start_date: str | pd.Timestamp = FAIR_START_DATE,
    source_sha256: str,
    expected_count: int | None = EXPECTED_FAIR_CANDIDATES,
) -> pd.DataFrame:
    """Validate and return the frozen fair-cutoff checkpoint population."""

    start = pd.Timestamp(start_date).normalize()
    if start != FAIR_START_DATE:
        raise ValueError(
            "checkpoint-refresh experiment start_date is frozen at 2024-07-01"
        )
    missing = REQUIRED_CHECKPOINT_COLUMNS.difference(frame.columns)
    if missing:
        raise ValueError(
            f"checkpoint candidate ledger missing columns: {sorted(missing)}"
        )

    output = frame.copy()
    output["date"] = pd.to_datetime(
        output["date"], errors="coerce"
    ).dt.normalize()
    output["decision_time"] = pd.to_datetime(
        output["decision_time"], errors="coerce"
    )
    if output[["date", "decision_time"]].isna().any().any():
        raise ValueError("checkpoint ledger contains invalid dates")
    output["checkpoint"] = output["checkpoint"].astype("string").str.strip()
    invalid_checkpoints = sorted(
        set(output["checkpoint"].dropna()).difference(CHECKPOINT_LABELS)
    )
    if invalid_checkpoints or output["checkpoint"].isna().any():
        raise ValueError(f"unexpected checkpoints: {invalid_checkpoints}")
    output["symbol"] = (
        output["symbol"].astype("string").str.strip().str.upper()
    )
    output["episode_id"] = output["episode_id"].astype("string").str.strip()
    output["checkpoint_candidate_id"] = (
        output["checkpoint_candidate_id"].astype("string").str.strip()
    )
    if (
        output["symbol"].eq("").any()
        or output["episode_id"].eq("").any()
        or output["checkpoint_candidate_id"].eq("").any()
        or output[
            ["symbol", "episode_id", "checkpoint_candidate_id"]
        ].isna().any().any()
    ):
        raise ValueError("checkpoint identifiers and symbols must be non-empty")
    if output["checkpoint_candidate_id"].duplicated().any():
        raise ValueError("checkpoint_candidate_id must be globally unique")

    security = pd.to_numeric(output["security_id"], errors="coerce")
    sign = pd.to_numeric(output["desired_sign"], errors="coerce")
    if (
        security.isna().any()
        or (security <= 0).any()
        or sign.isna().any()
        or not sign.isin([-1, 1]).all()
    ):
        raise ValueError("checkpoint ledger has invalid security_id/desired_sign")
    output["security_id"] = security.astype(int)
    output["desired_sign"] = sign.astype(int)
    output["in_accumulated_pool"] = _strict_boolean(
        output["in_accumulated_pool"],
        column="in_accumulated_pool",
    )
    output["in_exact_current_ten"] = _strict_boolean(
        output["in_exact_current_ten"],
        column="in_exact_current_ten",
    )
    output["new_this_checkpoint"] = _strict_boolean(
        output["new_this_checkpoint"],
        column="new_this_checkpoint",
    )
    if not output["in_accumulated_pool"].all():
        raise ValueError("canonical checkpoint source contains non-accumulated rows")

    expected_decision = (
        output["date"]
        + pd.to_timedelta(output["checkpoint"].astype(str) + ":00")
    )
    if not output["decision_time"].eq(expected_decision).all():
        raise ValueError("decision_time does not equal date plus checkpoint")
    expected_ids = (
        output["date"].dt.strftime("%Y-%m-%d")
        + "|"
        + output["checkpoint"].astype(str)
        + "|"
        + output["symbol"].astype(str)
    )
    if not output["checkpoint_candidate_id"].astype(str).eq(expected_ids).all():
        raise ValueError(
            "checkpoint_candidate_id does not encode date/checkpoint/symbol"
        )
    if "candidate_key" in output and not output["candidate_key"].astype(str).eq(
        output["checkpoint_candidate_id"].astype(str)
    ).all():
        raise ValueError("candidate_key differs from checkpoint_candidate_id")

    output = output[
        output["decision_time"].dt.normalize().ge(start)
    ].copy()
    if output.empty:
        raise ValueError("no checkpoint candidates remain after fair cutoff")

    grain = ["date", "checkpoint"]
    counts = output.groupby(grain, sort=False).size()
    declared_counts = output.groupby(grain, sort=False)[
        "accumulated_count"
    ].agg(["first", "nunique"])
    if (
        not declared_counts["nunique"].eq(1).all()
        or not counts.eq(declared_counts["first"].astype(int)).all()
    ):
        raise ValueError("accumulated_count does not match checkpoint rows")
    exact_counts = output.groupby(grain, sort=False)[
        "in_exact_current_ten"
    ].sum()
    declared_exact = output.groupby(grain, sort=False)[
        "exact_current_count"
    ].agg(["first", "nunique"])
    if (
        not exact_counts.eq(10).all()
        or not declared_exact["nunique"].eq(1).all()
        or not declared_exact["first"].astype(int).eq(10).all()
    ):
        raise ValueError("every accepted checkpoint must retain its exact ten")
    first_rows = output.groupby("episode_id", sort=False)[
        "new_this_checkpoint"
    ].sum()
    # Episodes that entered before the fair cutoff legitimately have zero
    # ``new`` rows in the filtered table; no episode may enter twice.
    if first_rows.gt(1).any():
        raise ValueError("an episode is new at more than one checkpoint")

    if expected_count is not None and len(output) != int(expected_count):
        raise ValueError(
            f"fair checkpoint candidate count {len(output)} != "
            f"frozen expected {int(expected_count)}"
        )
    output["canonical_id"] = output["checkpoint_candidate_id"]
    output["source_row_fingerprint"] = output.apply(
        _checkpoint_row_fingerprint,
        axis=1,
        source_sha256=source_sha256,
    )
    if output["source_row_fingerprint"].duplicated().any():
        raise ValueError("source row fingerprints are not unique")
    return output.sort_values(
        ["security_id", "decision_time", "checkpoint_candidate_id"],
        kind="stable",
    ).reset_index(drop=True)


def load_reviewed_schedule():
    for path in (MEMBERSHIP, COVERAGE_AUDIT):
        if not path.exists():
            raise FileNotFoundError(path)
    return build_reviewed_bar_schedule(
        pd.read_parquet(MEMBERSHIP),
        pd.read_parquet(COVERAGE_AUDIT),
    )


def checkpoint_experiment_specification(
    *,
    name: str,
    forecaster: KronosForecaster,
    checkpoint_source_sha256: str,
    reviewed_schedule,
    horizons_1m: tuple[int, ...],
    horizons_5m: tuple[int, ...],
    path_count: int,
    batch_size: int,
    seed: int,
) -> tuple[dict, str]:
    """Freeze every source affecting checkpoint-grain inference or eligibility."""

    specification = {
        "schema": 2,
        "name": str(name),
        "source_grain": "checkpoint_candidate",
        "canonical_key": "checkpoint_candidate_id",
        "checkpoint_source": str(CHECKPOINTS_SOURCE),
        "checkpoint_sha256": str(checkpoint_source_sha256),
        "start_date": FAIR_START_DATE.date().isoformat(),
        "expected_canonical_rows": EXPECTED_FAIR_CANDIDATES,
        "minute_source": str(MINUTE_ROOT),
        "minute_store_identity": _minute_store_identity(MINUTE_ROOT),
        "context_bars": MODEL_CONTEXT_BARS,
        "horizons_1m": horizons_1m,
        "horizons_5m": horizons_5m,
        "path_count": int(path_count),
        "batch_size": int(batch_size),
        "global_seed": int(seed),
        "kronos": _static_provenance(forecaster),
        "builder_sha256": _sha256_file(Path(__file__).resolve()),
        "shared_inference_builder": str(SHARED_BUILDER),
        "shared_inference_builder_sha256": _sha256_file(SHARED_BUILDER),
        "mover_kronos_sha256": _sha256_file(
            ROOT / "kronos_dhan" / "mover_kronos.py"
        ),
        "minute_csv_sha256": _sha256_file(
            ROOT / "kronos_dhan" / "minute_csv.py"
        ),
        "membership_source": str(MEMBERSHIP),
        "membership_sha256": _sha256_file(MEMBERSHIP),
        "coverage_audit_source": str(COVERAGE_AUDIT),
        "coverage_audit_sha256": _sha256_file(COVERAGE_AUDIT),
        "reviewed_schedule_sha256": reviewed_schedule.fingerprint,
        "context_audit_module_sha256": _sha256_file(CONTEXT_AUDIT_MODULE),
        "context_audit_key": "checkpoint_candidate_id",
        "context_eligibility_column": "policy_context_eligible",
        "context_reason_column": "context_audit_reason_codes",
        "context_completion_semantics": {
            "1m": (
                "decision_time uses candles with start timestamp <= "
                "decision_time-1m; final context candle completes exactly at "
                "decision_time"
            ),
            "5m": (
                "decision_time uses candles with start timestamp <= "
                "decision_time-5m; final context candle completes exactly at "
                "decision_time"
            ),
            "setup_mapping": (
                "downstream replay attaches a setup to the latest accumulated "
                "checkpoint decision_time <= signal_complete_time"
            ),
            "forecast_validity": (
                "min(next checkpoint for the same episode, "
                "decision_time+60 minutes)"
            ),
        },
        "future_setup_or_option_data_used": False,
        "live_or_order_endpoints_used": False,
    }
    fingerprint = hashlib.sha256(_canonical_json(specification)).hexdigest()
    return specification, fingerprint


def attach_checkpoint_context_audit(
    features: pd.DataFrame,
    records: pd.DataFrame,
    *,
    one: pd.DataFrame,
    five: pd.DataFrame,
    reviewed_schedule,
) -> pd.DataFrame:
    """Embed one strict reviewed-calendar audit row per checkpoint feature row."""

    if features["checkpoint_candidate_id"].duplicated().any():
        raise ValueError("feature batch duplicates checkpoint_candidate_id")
    metadata = features.set_index("checkpoint_candidate_id", drop=False)
    audit_rows: list[dict[str, Any]] = []
    for record in records.itertuples(index=False):
        candidate_id = str(record.checkpoint_candidate_id)
        if candidate_id not in metadata.index:
            raise ValueError(f"feature batch omitted canonical id {candidate_id}")
        feature_row = metadata.loc[candidate_id]
        decision_time = pd.Timestamp(record.decision_time)
        contexts = contexts_for_decision(one, five, decision_time)
        audit = audit_episode_contexts(
            contexts,
            episode_id=candidate_id,
            security_id=int(record.security_id),
            decision_time=decision_time,
            schedule=reviewed_schedule,
            feature_metadata=feature_row,
        )
        audit["checkpoint_candidate_id"] = str(audit.pop("episode_id"))
        audit["episode_id"] = str(record.episode_id)
        audit_rows.append(audit)
    audits = pd.DataFrame(audit_rows)
    if (
        len(audits) != len(features)
        or audits["checkpoint_candidate_id"].duplicated().any()
        or set(audits["checkpoint_candidate_id"])
        != set(features["checkpoint_candidate_id"].astype(str))
    ):
        raise AssertionError("checkpoint context audit is not one-to-one")
    duplicate_columns = {
        "episode_id",
        "security_id",
        "decision_time",
    }.intersection(audits.columns)
    audit_payload = audits.drop(columns=sorted(duplicate_columns))
    output = features.merge(
        audit_payload,
        on="checkpoint_candidate_id",
        how="left",
        validate="one_to_one",
    )
    if output["policy_context_eligible"].isna().any():
        raise AssertionError("checkpoint context eligibility is missing")
    return output


def _completed_checkpoint_batch(
    data_path: Path,
    manifest_path: Path,
    expected_ids: list[str],
    experiment_fingerprint: str,
) -> bool:
    if not data_path.exists() or not manifest_path.exists():
        return False
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            manifest.get("experiment_fingerprint")
            != experiment_fingerprint
            or manifest.get("checkpoint_candidate_ids") != expected_ids
            or manifest.get("canonical_ids") != expected_ids
            or manifest.get("parquet_sha256") != _sha256_file(data_path)
        ):
            return False
        stored = pd.read_parquet(
            data_path,
            columns=[
                "checkpoint_candidate_id",
                "experiment_fingerprint",
                "source_row_fingerprint",
                "policy_context_eligible",
            ],
        )
        return (
            stored["checkpoint_candidate_id"].astype(str).tolist()
            == expected_ids
            and set(
                stored["experiment_fingerprint"].dropna().astype(str)
            )
            == {experiment_fingerprint}
            and stored["source_row_fingerprint"].notna().all()
            and stored["policy_context_eligible"].notna().all()
        )
    except Exception:
        return False


def preflight() -> dict:
    """Validate the exact 40,631-row source without loading Kronos or CUDA."""

    if not CHECKPOINTS_SOURCE.exists():
        raise FileNotFoundError(CHECKPOINTS_SOURCE)
    source_sha256 = _sha256_file(CHECKPOINTS_SOURCE)
    candidates = prepare_checkpoint_candidates(
        pd.read_parquet(CHECKPOINTS_SOURCE),
        start_date=FAIR_START_DATE,
        source_sha256=source_sha256,
        expected_count=EXPECTED_FAIR_CANDIDATES,
    )
    schedule = load_reviewed_schedule()
    minute_summary_path = MINUTE_ROOT / "summary.json"
    if not minute_summary_path.exists():
        raise FileNotFoundError(minute_summary_path)
    minute_summary = json.loads(minute_summary_path.read_text(encoding="utf-8"))
    if (
        minute_summary.get("status") != "complete"
        or minute_summary.get("live_or_order_endpoints_used") is not False
    ):
        raise ValueError("minute store is not complete historical-only data")
    checkpoint_counts = {
        str(key): int(value)
        for key, value in candidates.groupby("checkpoint").size().items()
    }
    payload = {
        "status": "preflight_pass",
        "source_grain": "checkpoint_candidate",
        "canonical_key": "checkpoint_candidate_id",
        "checkpoint_source": str(CHECKPOINTS_SOURCE),
        "checkpoint_sha256": source_sha256,
        "start_date": FAIR_START_DATE.date().isoformat(),
        "candidates": int(len(candidates)),
        "unique_checkpoint_candidate_ids": int(
            candidates["checkpoint_candidate_id"].nunique()
        ),
        "expected_candidates": EXPECTED_FAIR_CANDIDATES,
        "security_ids": int(candidates["security_id"].nunique()),
        "sessions": int(candidates["date"].nunique()),
        "first_decision_time": candidates["decision_time"].min().isoformat(),
        "last_decision_time": candidates["decision_time"].max().isoformat(),
        "checkpoint_counts": checkpoint_counts,
        "reviewed_schedule_sha256": schedule.fingerprint,
        "supported_schedule_sessions": int(len(schedule.supported_sessions)),
        "unsupported_schedule_sessions": int(
            len(schedule.unsupported_sessions)
        ),
        "context_eligibility_column": "policy_context_eligible",
        "context_reason_column": "context_audit_reason_codes",
        "context_endpoint_columns": [
            "context_1m_expected_first",
            "context_1m_expected_last",
            "context_1m_actual_first",
            "context_1m_actual_last",
            "context_5m_expected_first",
            "context_5m_expected_last",
            "context_5m_actual_first",
            "context_5m_actual_last",
        ],
        "context_completion_semantics": (
            "1m cutoff=decision-1m and 5m cutoff=decision-5m; both final "
            "candles complete exactly at decision_time"
        ),
        "minute_summary_sha256": _sha256_file(minute_summary_path),
        "minute_data_end": minute_summary.get("data_end_cap"),
        "live_or_order_endpoints_used": False,
        "gpu_loaded": False,
    }
    if (
        payload["candidates"] != EXPECTED_FAIR_CANDIDATES
        or payload["unique_checkpoint_candidate_ids"]
        != EXPECTED_FAIR_CANDIDATES
    ):
        raise AssertionError("checkpoint preflight cardinality mismatch")
    return payload


def run(
    *,
    name: str,
    model: str | None,
    model_revision: str | None,
    tokenizer_revision: str | None,
    paths: int,
    batch_size: int,
    horizons_1m: tuple[int, ...],
    horizons_5m: tuple[int, ...],
    seed: int,
    start_date: str | pd.Timestamp,
    limit: int | None,
    security_id: int | None,
    shard_index: int | None = None,
    shard_count: int = 1,
    deterministic_warn_only: bool = False,
) -> dict:
    if paths < 2 or batch_size < 1:
        raise ValueError("paths must be >=2 and batch size must be positive")
    if pd.Timestamp(start_date).normalize() != FAIR_START_DATE:
        raise ValueError("--start-date must equal the frozen 2024-07-01 cutoff")
    if int(shard_count) < 1:
        raise ValueError("shard_count must be positive")
    if shard_index is not None and not 0 <= int(shard_index) < int(shard_count):
        raise ValueError("shard_index must be in [0, shard_count)")
    if security_id is not None and shard_index is not None:
        raise ValueError("security_id and shard_index cannot be combined")
    if not CHECKPOINTS_SOURCE.exists():
        raise FileNotFoundError(
            "run build_mover_candidate_ledger.py before checkpoint refresh"
        )

    source_sha256 = _sha256_file(CHECKPOINTS_SOURCE)
    canonical = prepare_checkpoint_candidates(
        pd.read_parquet(CHECKPOINTS_SOURCE),
        start_date=start_date,
        source_sha256=source_sha256,
        expected_count=EXPECTED_FAIR_CANDIDATES,
    )
    reviewed_schedule = load_reviewed_schedule()

    cfg = load_config()
    kronos_cfg = dict(cfg["kronos"])
    if model:
        kronos_cfg["model"] = model
    if model_revision:
        kronos_cfg["model_revision"] = model_revision
    if tokenizer_revision:
        kronos_cfg["tokenizer_revision"] = tokenizer_revision
    kronos_cfg["context"] = MODEL_CONTEXT_BARS
    kronos_cfg["max_context"] = MODEL_CONTEXT_BARS
    kronos_cfg["random_seed"] = int(seed)
    kronos_cfg["deterministic_warn_only"] = bool(deterministic_warn_only)
    forecaster = KronosForecaster(kronos_cfg)
    forecaster._load()
    specification, fingerprint = checkpoint_experiment_specification(
        name=name,
        forecaster=forecaster,
        checkpoint_source_sha256=source_sha256,
        reviewed_schedule=reviewed_schedule,
        horizons_1m=horizons_1m,
        horizons_5m=horizons_5m,
        path_count=paths,
        batch_size=batch_size,
        seed=seed,
    )
    experiment_id = f"{name}-{fingerprint[:12]}"
    root = OUT / experiment_id
    root.mkdir(parents=True, exist_ok=True)
    write_json_atomic(
        root / "experiment.json",
        {
            **specification,
            "experiment_fingerprint": fingerprint,
            "experiment_id": experiment_id,
        },
    )

    candidates = canonical
    selected_security_ids: list[int] | None = None
    if shard_index is not None:
        all_security_ids = sorted(
            candidates["security_id"].astype(int).unique().tolist()
        )
        selected_security_ids = all_security_ids[
            int(shard_index) :: int(shard_count)
        ]
        candidates = candidates[
            candidates["security_id"].isin(selected_security_ids)
        ]
    if security_id is not None:
        candidates = candidates[
            candidates["security_id"].eq(int(security_id))
        ]
    if limit is not None:
        candidates = candidates.head(int(limit))
    candidates = candidates.sort_values(
        ["security_id", "decision_time", "checkpoint_candidate_id"],
        kind="stable",
    )

    total_batches = int(
        sum(
            np.ceil(len(group) / batch_size)
            for _, group in candidates.groupby("security_id")
        )
    )
    completed_batches = skipped_batches = failed_data_ids = 0
    output_rows = 0
    context_eligible_rows = 0
    batch_counter = 0
    for current_security_id, security_rows in candidates.groupby(
        "security_id", sort=True
    ):
        current_security_id = int(current_security_id)
        one = read_security_csv(MINUTE_ROOT, current_security_id)
        if one.empty:
            failed_data_ids += 1
        five = resample_one_to_five(one)
        for batch_number, offset in enumerate(
            range(0, len(security_rows), batch_size)
        ):
            batch_counter += 1
            records = security_rows.iloc[
                offset : offset + batch_size
            ].copy()
            expected_ids = records[
                "checkpoint_candidate_id"
            ].astype(str).tolist()
            data_path, manifest_path = _batch_paths(
                root, current_security_id, batch_number
            )
            if _completed_checkpoint_batch(
                data_path,
                manifest_path,
                expected_ids,
                fingerprint,
            ):
                cached = pd.read_parquet(
                    data_path,
                    columns=["policy_context_eligible"],
                )
                skipped_batches += 1
                output_rows += len(records)
                context_eligible_rows += int(
                    cached["policy_context_eligible"].fillna(False).sum()
                )
                print(
                    f"{batch_counter}/{total_batches} "
                    f"security={current_security_id} batch={batch_number} "
                    f"cache rows={len(records)}",
                    flush=True,
                )
                continue
            started = time.perf_counter()
            features, seeds = build_feature_batch(
                records,
                one,
                five,
                forecaster=forecaster,
                experiment_fingerprint=fingerprint,
                security_id=current_security_id,
                batch_number=batch_number,
                global_seed=seed,
                path_count=paths,
                horizons_1m=horizons_1m,
                horizons_5m=horizons_5m,
            )
            features = attach_checkpoint_context_audit(
                features,
                records,
                one=one,
                five=five,
                reviewed_schedule=reviewed_schedule,
            )
            if features[
                "checkpoint_candidate_id"
            ].astype(str).tolist() != expected_ids:
                raise AssertionError("feature output changed canonical row order")
            elapsed = time.perf_counter() - started
            eligible_count = int(
                features["policy_context_eligible"].fillna(False).sum()
            )
            _write_batch_atomic(
                features,
                data_path,
                manifest_path,
                {
                    "schema": 2,
                    "source_grain": "checkpoint_candidate",
                    "canonical_key": "checkpoint_candidate_id",
                    "experiment_fingerprint": fingerprint,
                    "security_id": current_security_id,
                    "fixed_batch_number": batch_number,
                    "checkpoint_candidate_ids": expected_ids,
                    "canonical_ids": expected_ids,
                    "episode_ids": features["episode_id"].astype(str).tolist(),
                    "source_row_fingerprints": features[
                        "source_row_fingerprint"
                    ].astype(str).tolist(),
                    "rows": len(features),
                    "complete_feature_rows": int(
                        features["feature_status"].eq("complete").sum()
                    ),
                    "policy_context_eligible_rows": eligible_count,
                    "reviewed_schedule_sha256": reviewed_schedule.fingerprint,
                    "batch_seeds": seeds,
                    "elapsed_seconds": elapsed,
                },
            )
            completed_batches += 1
            output_rows += len(features)
            context_eligible_rows += eligible_count
            print(
                f"{batch_counter}/{total_batches} "
                f"security={current_security_id} batch={batch_number} "
                f"rows={len(features)} "
                f"complete={features['feature_status'].eq('complete').sum()} "
                f"context_eligible={eligible_count} seconds={elapsed:.1f}",
                flush=True,
            )

    if output_rows != len(candidates):
        raise AssertionError("checkpoint feature output cardinality mismatch")
    selection_filters_active = bool(
        limit is not None
        or security_id is not None
        or shard_index is not None
    )
    if not selection_filters_active and output_rows != EXPECTED_FAIR_CANDIDATES:
        raise AssertionError("full checkpoint run did not cover 40,631 rows")
    summary = {
        "status": (
            "complete"
            if not selection_filters_active
            else "complete_shard"
            if shard_index is not None
            else "complete_subset"
        ),
        "source_grain": "checkpoint_candidate",
        "canonical_key": "checkpoint_candidate_id",
        "experiment_id": experiment_id,
        "experiment_fingerprint": fingerprint,
        "checkpoint_source": str(CHECKPOINTS_SOURCE),
        "checkpoint_sha256": source_sha256,
        "start_date": FAIR_START_DATE.date().isoformat(),
        "canonical_candidates_available": int(len(canonical)),
        "candidates_requested": int(len(candidates)),
        "output_rows": int(output_rows),
        "unique_checkpoint_candidate_ids": int(
            candidates["checkpoint_candidate_id"].nunique()
        ),
        "batches": total_batches,
        "batches_computed": completed_batches,
        "batches_reused": skipped_batches,
        "security_ids_with_no_csv": failed_data_ids,
        "security_ids_requested": int(
            candidates["security_id"].nunique()
        ),
        "policy_context_eligible_rows": int(context_eligible_rows),
        "reviewed_schedule_sha256": reviewed_schedule.fingerprint,
        "context_eligibility_column": "policy_context_eligible",
        "context_reason_column": "context_audit_reason_codes",
        "model": kronos_cfg["model"],
        "paths": paths,
        "horizons_1m": horizons_1m,
        "horizons_5m": horizons_5m,
        "shard_index": (
            int(shard_index) if shard_index is not None else None
        ),
        "shard_count": int(shard_count),
        "selection_filters_active": selection_filters_active,
        "future_setup_or_option_data_used": False,
        "live_or_order_endpoints_used": False,
    }
    summary_name = (
        "summary.json"
        if shard_index is None
        else (
            f"summary_shard={int(shard_index):02d}"
            f"-of-{int(shard_count):02d}.json"
        )
    )
    write_json_atomic(root / summary_name, summary)
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--name")
    parser.add_argument("--model")
    parser.add_argument("--model-revision")
    parser.add_argument("--tokenizer-revision")
    parser.add_argument("--paths", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--horizons-1m", type=_parse_horizons, default=(5, 15))
    parser.add_argument("--horizons-5m", type=_parse_horizons, default=(3, 12))
    parser.add_argument("--seed", type=int, default=20260728)
    parser.add_argument(
        "--start-date",
        default=FAIR_START_DATE.date().isoformat(),
        help="frozen fair-evaluation cutoff; must remain 2024-07-01",
    )
    parser.add_argument("--limit", type=int)
    parser.add_argument("--security-id", type=int)
    parser.add_argument("--shard-index", type=int)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--deterministic-warn-only", action="store_true")
    args = parser.parse_args()
    if args.preflight:
        print(json.dumps(preflight(), indent=2, default=str))
        return
    if not args.name:
        parser.error("--name is required unless --preflight is used")
    run(
        name=args.name,
        model=args.model,
        model_revision=args.model_revision,
        tokenizer_revision=args.tokenizer_revision,
        paths=args.paths,
        batch_size=args.batch_size,
        horizons_1m=tuple(args.horizons_1m),
        horizons_5m=tuple(args.horizons_5m),
        seed=args.seed,
        start_date=args.start_date,
        limit=args.limit,
        security_id=args.security_id,
        shard_index=args.shard_index,
        shard_count=args.shard_count,
        deterministic_warn_only=args.deterministic_warn_only,
    )


if __name__ == "__main__":
    main()
