"""Consolidate verified Kronos shards and evaluate mover direction OOS.

This experiment is historical research only.  It refuses mixed or incomplete
feature experiments, consolidates exactly one input row per canonical
first-entry episode or accumulated checkpoint candidate, and evaluates the
15-minute and 60-minute same-session directional outcomes with
:class:`NestedMoverDirectionModel`.  Its prediction artifact contains honest
row-level validation and test records for every outer fold, plus one explicit
residual record for source candidates that never enter a fold.

No broker module is imported and no live/order endpoint exists in this file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from typing import Sequence

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from kronos_dhan.config import CACHE_DIR
from kronos_dhan.minute_csv import read_security_csv, write_json_atomic
from kronos_dhan.ml.mover_direction_model import (
    DEFAULT_DIRECTION_LABELS,
    NestedMoverDirectionModel,
)

EPISODES = (
    CACHE_DIR / "option_mover" / "kronos_first" / "episodes.parquet"
)
EVALUATION_ROOT = (
    CACHE_DIR / "option_mover" / "kronos_first" / "direction_evaluations"
)
KRONOS_PRETRAINING_END_DATE = pd.Timestamp("2024-06-30")
FAIR_KRONOS_EVALUATION_START_DATE = pd.Timestamp("2024-07-01")
DEFAULT_ENTRY_VALIDATION_PATH = (
    CACHE_DIR
    / "option_mover"
    / "nse_daily_validation"
    / "final_entry"
    / "session_validation.csv"
)
EXACT_CLOCK_LABEL_ENGINE = "exact_clock_one_minute_v1"

ONE_MINUTE_WINDOWS = (5, 15, 30, 60, 375, 750, 1_500, 3_000, 6_000)
FIVE_MINUTE_WINDOWS = (3, 6, 12, 75, 150, 300, 512, 1_200)
VOLUME_WINDOWS = (20, 100, 375)

# Returns, the opening gap, and VWAP distance must be expressed in the
# candidate's frozen call/put direction.  The output names are intentionally
# distinct so the exact transformation is recorded in the feature schema.
BASELINE_DIRECTIONAL_SOURCES = (
    "first_return_pct",
    *tuple(
        f"history_1m_return_{window}_pct"
        for window in ONE_MINUTE_WINDOWS
    ),
    *tuple(
        f"history_5m_return_{window}_pct"
        for window in FIVE_MINUTE_WINDOWS
    ),
    "history_session_vwap_distance_pct",
    "history_gap_pct",
)

BASELINE_PASSTHROUGH_FEATURES = (
    "first_rank",
    "accumulated_count",
    "history_1m_history_rows",
    *tuple(
        f"history_1m_{stat}_{window}{'_pct' if stat in ('rv', 'range') else ''}"
        for window in ONE_MINUTE_WINDOWS
        for stat in ("rv", "range", "efficiency")
    ),
    *tuple(
        f"history_1m_{stat}_{window}"
        for window in VOLUME_WINDOWS
        for stat in ("volume_ratio", "volume_z")
    ),
    "history_5m_history_rows",
    *tuple(
        f"history_5m_{stat}_{window}{'_pct' if stat in ('rv', 'range') else ''}"
        for window in FIVE_MINUTE_WINDOWS
        for stat in ("rv", "range", "efficiency")
    ),
    *tuple(
        f"history_5m_{stat}_{window}"
        for window in VOLUME_WINDOWS
        for stat in ("volume_ratio", "volume_z")
    ),
    "history_minutes_from_open",
)

BASELINE_DERIVED_FEATURES = tuple(
    f"baseline_direction__{source}"
    for source in BASELINE_DIRECTIONAL_SOURCES
)
# The history builder caps raw frames at exactly 6,000 one-minute and 1,200
# five-minute rows.  A return over N bars needs N+1 closes under the frozen
# ``last / close[-N-1]`` definition, so these two maximum-window returns are
# structurally undefined.  Other maximum-window summaries (RV, range, and
# efficiency) use N rows and remain active.
STRUCTURALLY_UNAVAILABLE_BASELINE_FEATURES = (
    "baseline_direction__history_1m_return_6000_pct",
    "baseline_direction__history_5m_return_1200_pct",
)
BASELINE_FEATURES = (
    *BASELINE_PASSTHROUGH_FEATURES,
    *tuple(
        feature
        for feature in BASELINE_DERIVED_FEATURES
        if feature not in STRUCTURALLY_UNAVAILABLE_BASELINE_FEATURES
    ),
)

KRONOS_FEATURES = tuple(
    feature
    for timeframe, horizons in (("1m", (5, 15)), ("5m", (3, 12)))
    for horizon in horizons
    for feature in (
        f"kronos_{timeframe}_{horizon}_p_desired_raw",
        f"kronos_{timeframe}_{horizon}_direction_q10_pct",
        f"kronos_{timeframe}_{horizon}_direction_q50_pct",
        f"kronos_{timeframe}_{horizon}_direction_q90_pct",
        f"kronos_{timeframe}_{horizon}_dispersion_pct",
        f"kronos_{timeframe}_{horizon}_rv_q50_pct",
        f"kronos_{timeframe}_{horizon}_range_q50_pct",
    )
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_sha256(payload: object) -> str:
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _tree_sha256(
    items: Sequence[tuple[str, str, int]],
) -> str:
    digest = hashlib.sha256()
    for relative, sha256, size in items:
        encoded = str(relative).encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)
        digest.update(int(size).to_bytes(8, "big"))
        digest.update(bytes.fromhex(str(sha256)))
    return digest.hexdigest()


def _feature_manifest_tree_identity(
    experiment_root: Path,
) -> tuple[str, int]:
    paths = sorted(
        Path(experiment_root).rglob("batch=*.manifest.json"),
        key=lambda path: path.relative_to(experiment_root).as_posix(),
    )
    if not paths:
        raise ValueError("feature experiment contains no batch manifests")
    items = [
        (
            path.relative_to(experiment_root).as_posix(),
            _sha256_file(path),
            int(path.stat().st_size),
        )
        for path in paths
    ]
    return _tree_sha256(items), len(paths)


def _read_json(path: Path) -> dict:
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"invalid JSON manifest {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"JSON manifest must contain an object: {path}")
    return value


def _parquet_for_manifest(manifest_path: Path) -> Path:
    suffix = ".manifest.json"
    if not manifest_path.name.endswith(suffix):
        raise ValueError(f"unexpected shard manifest name: {manifest_path}")
    return manifest_path.with_name(
        manifest_path.name[: -len(suffix)] + ".parquet"
    )


def _require_hex_fingerprint(value: object, *, name: str) -> str:
    text = str(value or "")
    if len(text) != 64:
        raise ValueError(f"{name} is not a 64-character SHA-256")
    try:
        int(text, 16)
    except ValueError as exc:
        raise ValueError(f"{name} is not hexadecimal") from exc
    return text


def _recompute_experiment_fingerprint(experiment: dict) -> str:
    """Rebuild the feature builder's fingerprint from experiment.json."""

    specification = dict(experiment)
    specification.pop("experiment_fingerprint", None)
    specification.pop("experiment_id", None)
    encoded = json.dumps(
        specification,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def _minute_store_identity(root: Path) -> dict:
    """Hash the exact one-minute partitions and metadata used for labels."""

    root = Path(root)
    paths = sorted(
        root.glob("security_id=*/year=*.csv.gz"),
        key=lambda path: path.relative_to(root).as_posix(),
    )
    if not paths:
        raise FileNotFoundError(
            f"no one-minute partitions found under {root}"
        )
    digest = hashlib.sha256()
    total_bytes = 0
    for path in paths:
        relative = path.relative_to(root).as_posix().encode("utf-8")
        size = int(path.stat().st_size)
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        digest.update(size.to_bytes(8, "big"))
        digest.update(bytes.fromhex(_sha256_file(path)))
        total_bytes += size
    metadata: dict[str, str] = {}
    for name in (
        "download_manifest.csv",
        "download_requirements.csv",
        "summary.json",
        "symbol_mapping.csv",
    ):
        path = root / name
        if not path.exists():
            raise FileNotFoundError(
                f"minute-store metadata is missing: {path}"
            )
        metadata[name] = _sha256_file(path)
    return {
        "partition_count": len(paths),
        "partition_bytes": total_bytes,
        "partition_tree_sha256": digest.hexdigest(),
        "metadata_sha256": metadata,
    }


def verify_minute_store(
    experiment: dict,
    *,
    minute_root: Path | None = None,
) -> tuple[Path, dict]:
    """Fail closed unless the builder's exact minute store is unchanged."""

    declared_root = Path(str(experiment.get("minute_source") or ""))
    root = Path(minute_root) if minute_root is not None else declared_root
    expected = experiment.get("minute_store_identity")
    if not isinstance(expected, dict):
        raise ValueError(
            "feature experiment lacks minute_store_identity provenance"
        )
    actual = _minute_store_identity(root)
    if actual != expected:
        raise ValueError(
            "one-minute store identity differs from the feature experiment"
        )
    provenance = {
        "minute_source_declared": str(declared_root),
        "minute_source_verified": str(root),
        "minute_store_identity": actual,
        "minute_store_identity_sha256": _canonical_sha256(actual),
        "identity_verified": True,
    }
    return root, provenance


def load_verified_entry_validation(
    validation_path: Path,
    episodes: pd.DataFrame,
    *,
    evaluation_start_date: pd.Timestamp | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Attach final NSE intraday validation at session-symbol grain."""

    validation_path = Path(validation_path)
    summary_path = validation_path.with_name("summary.json")
    if not validation_path.exists() or not summary_path.exists():
        raise FileNotFoundError(
            "final NSE entry validation requires session_validation.csv "
            "and summary.json"
        )
    summary = _read_json(summary_path)
    if summary.get("status") != "complete":
        raise ValueError("final NSE entry validation is not complete")
    if bool(summary.get("live_or_order_endpoints_used", True)):
        raise ValueError(
            "final NSE entry validation is not historical-only"
        )
    validation = pd.read_csv(validation_path)
    required = {
        "date",
        "symbol",
        "security_id",
        "intraday_structure_status",
        "intraday_structure_reason_codes",
    }
    missing = required.difference(validation.columns)
    if missing:
        raise ValueError(
            "final NSE entry validation lacks columns: "
            f"{sorted(missing)}"
        )
    required_episodes = {"date", "symbol", "security_id"}
    missing_episodes = required_episodes.difference(episodes.columns)
    if missing_episodes:
        raise ValueError(
            "episode ledger lacks NSE validation keys: "
            f"{sorted(missing_episodes)}"
        )
    validation = validation.copy()
    validation["date"] = pd.to_datetime(
        validation["date"], errors="coerce"
    ).dt.normalize()
    validation["symbol"] = (
        validation["symbol"].astype("string").str.strip().str.upper()
    )
    if validation["date"].isna().any() or validation["symbol"].eq("").any():
        raise ValueError("final NSE entry validation contains invalid keys")
    key = ["date", "symbol"]
    if validation.duplicated(key).any():
        raise ValueError(
            "final NSE entry validation is not unique by date/symbol"
        )
    canonical = episodes.copy()
    canonical["date"] = pd.to_datetime(
        canonical["date"], errors="coerce"
    ).dt.normalize()
    canonical["symbol"] = (
        canonical["symbol"].astype("string").str.strip().str.upper()
    )
    if canonical["date"].isna().any() or canonical["symbol"].eq("").any():
        raise ValueError("episode ledger contains invalid NSE validation keys")
    canonical_key_rows = canonical[key].drop_duplicates()
    canonical_keys = pd.MultiIndex.from_frame(canonical_key_rows)
    validation_keys = pd.MultiIndex.from_frame(validation[key])
    canonical_key_set = set(canonical_keys)
    validation_key_set = set(validation_keys)
    missing_keys = canonical_key_set.difference(validation_key_set)
    extra_keys = validation_key_set.difference(canonical_key_set)
    if missing_keys:
        raise ValueError(
            "final NSE entry validation does not cover every evaluated "
            "episode: "
            f"missing={len(missing_keys)}, extra={len(extra_keys)}"
        )
    normalized_start: pd.Timestamp | None = None
    if evaluation_start_date is not None:
        parsed_start = pd.to_datetime(
            evaluation_start_date, errors="coerce"
        )
        if pd.isna(parsed_start):
            raise ValueError(
                "entry-validation evaluation_start_date is invalid"
            )
        normalized_start = pd.Timestamp(parsed_start).normalize()
    if extra_keys:
        if normalized_start is None:
            raise ValueError(
                "final NSE entry validation does not exactly cover "
                "episodes and no evaluation cutoff was supplied: "
                f"missing=0, extra={len(extra_keys)}"
            )
        extra_on_or_after_cutoff = {
            value
            for value in extra_keys
            if pd.Timestamp(value[0]).normalize() >= normalized_start
        }
        if extra_on_or_after_cutoff:
            raise ValueError(
                "final NSE entry validation has non-evaluated keys on or "
                "after the fair cutoff: "
                f"extra={len(extra_on_or_after_cutoff)}"
            )
    if int(summary.get("candidate_sessions", -1)) != len(validation):
        raise ValueError(
            "final NSE entry validation summary row count is inconsistent"
        )
    declared_passed = int(
        summary.get("intraday_structure_passed", -1)
    )
    actual_passed = int(
        validation["intraday_structure_status"]
        .astype(str)
        .str.lower()
        .eq("pass")
        .sum()
    )
    if declared_passed != actual_passed:
        raise ValueError(
            "final NSE entry validation pass count is inconsistent"
        )
    attachment = canonical[[*key, "security_id"]].merge(
        validation[
            [
                *key,
                "security_id",
                "intraday_structure_status",
                "intraday_structure_reason_codes",
            ]
        ],
        on=key,
        how="left",
        validate="many_to_one",
        suffixes=("_episode", "_validation"),
        sort=False,
    )
    episode_security = pd.to_numeric(
        attachment["security_id_episode"], errors="coerce"
    )
    validation_security = pd.to_numeric(
        attachment["security_id_validation"], errors="coerce"
    )
    if (
        episode_security.isna().any()
        or validation_security.isna().any()
        or not episode_security.astype(int).equals(
            validation_security.astype(int)
        )
    ):
        raise ValueError(
            "final NSE entry validation security_id differs from episodes"
        )
    attached = episodes.copy()
    attached["nse_entry_intraday_structure_status"] = attachment[
        "intraday_structure_status"
    ].astype(str).to_numpy()
    attached["nse_entry_intraday_structure_reason_codes"] = attachment[
        "intraday_structure_reason_codes"
    ].astype(str).to_numpy()
    attached["nse_entry_validation_eligible"] = (
        attached["nse_entry_intraday_structure_status"]
        .str.lower()
        .eq("pass")
    )
    fingerprint_payload = {
        "schema": 1,
        "validation_csv_sha256": _sha256_file(validation_path),
        "summary_sha256": _sha256_file(summary_path),
        "join_grain": key,
        "eligibility_column": "intraday_structure_status",
        "eligibility_value": "pass",
        "rows": int(len(validation)),
        "eligible_rows": actual_passed,
        "evaluated_key_rows": int(len(canonical_key_set)),
        "excluded_pre_cutoff_key_rows": int(len(extra_keys)),
        "evaluation_start_date": (
            normalized_start.isoformat()
            if normalized_start is not None
            else None
        ),
        "complete_evaluated_key_coverage": True,
    }
    provenance = {
        **fingerprint_payload,
        "validation_path": str(validation_path),
        "summary_path": str(summary_path),
        "entry_validation_fingerprint": _canonical_sha256(
            fingerprint_payload
        ),
        "status": "verified",
        "summary": summary,
    }
    return attached, provenance


def load_verified_context_audit(
    audit_path: Path,
    episodes: pd.DataFrame,
    *,
    source_experiment_fingerprint: str,
    source_manifest_tree_sha256: str,
    canonical_key: str = "episode_id",
) -> tuple[pd.DataFrame, dict]:
    """Attach the strict post-hoc 1m/5m context cadence eligibility."""

    audit_path = Path(audit_path)
    summary_path = audit_path.with_name("summary.json")
    if not audit_path.exists() or not summary_path.exists():
        raise FileNotFoundError(
            "context audit requires context_audit.parquet and summary.json"
        )
    summary = _read_json(summary_path)
    if summary.get("status") != "complete":
        raise ValueError("context audit summary is not complete")
    if bool(summary.get("live_or_order_endpoints_used", True)):
        raise ValueError("context audit is not historical-only")
    if summary.get("join_key") != [canonical_key]:
        raise ValueError(
            f"context audit join key is not {canonical_key}"
        )
    if summary.get("eligibility_column") != "policy_context_eligible":
        raise ValueError("context audit eligibility column is unexpected")
    if (
        summary.get("source_feature_experiment_fingerprint")
        != source_experiment_fingerprint
    ):
        raise ValueError(
            "context audit source feature fingerprint mismatch"
        )
    if (
        summary.get("source_feature_manifest_tree_sha256")
        != source_manifest_tree_sha256
    ):
        raise ValueError("context audit source manifest tree mismatch")
    audit_fingerprint = _require_hex_fingerprint(
        summary.get("audit_fingerprint"),
        name="context audit fingerprint",
    )
    artifacts = summary.get("artifacts")
    if not isinstance(artifacts, dict):
        raise ValueError("context audit summary lacks artifacts")
    declared_path = Path(str(artifacts.get("context_audit") or ""))
    if declared_path.resolve() != audit_path.resolve():
        raise ValueError(
            "context audit path differs from its summary declaration"
        )
    actual_sha = _sha256_file(audit_path)
    if artifacts.get("context_audit_sha256") != actual_sha:
        raise ValueError("context audit parquet SHA mismatch")
    audit = pd.read_parquet(audit_path)
    required = {
        canonical_key,
        "context_audit_status",
        "policy_context_eligible",
        "context_audit_fingerprint",
        "source_feature_experiment_fingerprint",
        "source_feature_manifest_tree_sha256",
    }
    missing = required.difference(audit.columns)
    if missing:
        raise ValueError(
            f"context audit lacks columns: {sorted(missing)}"
        )
    if int(summary.get("episodes", -1)) != len(audit):
        raise ValueError("context audit summary row count is inconsistent")
    audit = audit.copy()
    if audit[canonical_key].isna().any():
        raise ValueError("context audit canonical key cannot be null")
    audit[canonical_key] = audit[canonical_key].astype(str)
    if audit[canonical_key].duplicated().any():
        raise ValueError(
            "context audit canonical key must be unique"
        )
    if not pd.api.types.is_bool_dtype(
        audit["policy_context_eligible"].dtype
    ) or audit["policy_context_eligible"].isna().any():
        raise ValueError(
            "context audit eligibility must contain literal booleans"
        )
    for column, expected in (
        ("context_audit_fingerprint", audit_fingerprint),
        (
            "source_feature_experiment_fingerprint",
            source_experiment_fingerprint,
        ),
        (
            "source_feature_manifest_tree_sha256",
            source_manifest_tree_sha256,
        ),
    ):
        values = set(audit[column].dropna().astype(str))
        if values != {expected}:
            raise ValueError(f"context audit row provenance mismatch: {column}")
    canonical_ids = episodes[canonical_key].astype(str)
    if canonical_ids.duplicated().any():
        raise ValueError("episode ledger duplicates context audit join key")
    if set(canonical_ids) != set(audit[canonical_key]):
        raise ValueError(
            "context audit does not exactly cover feature episodes"
        )
    order = pd.Series(
        np.arange(len(canonical_ids), dtype=int),
        index=pd.Index(canonical_ids),
    )
    audit["__canonical_order"] = audit[canonical_key].map(order)
    audit = (
        audit.sort_values("__canonical_order", kind="stable")
        .drop(columns="__canonical_order")
        .reset_index(drop=True)
    )
    attached = episodes.copy()
    for column in audit.columns:
        if column == canonical_key:
            continue
        values = audit[column].reset_index(drop=True)
        if column in attached:
            existing = attached[column].reset_index(drop=True)
            if pd.api.types.is_datetime64_any_dtype(values) or (
                "time" in column or column.endswith("_first")
                or column.endswith("_last")
            ):
                equal = pd.to_datetime(
                    existing, errors="coerce"
                ).equals(pd.to_datetime(values, errors="coerce"))
            elif pd.api.types.is_bool_dtype(values.dtype):
                equal = existing.astype("boolean").equals(
                    values.astype("boolean")
                )
            else:
                equal = existing.astype("string").equals(
                    values.astype("string")
                )
            if not equal:
                raise ValueError(
                    f"embedded/external context audit mismatch: {column}"
                )
        else:
            attached[column] = values.to_numpy()
    provenance = {
        "status": "verified",
        "context_audit_path": str(audit_path),
        "context_audit_sha256": actual_sha,
        "context_audit_fingerprint": audit_fingerprint,
        "source_feature_experiment_fingerprint": (
            source_experiment_fingerprint
        ),
        "source_feature_manifest_tree_sha256": (
            source_manifest_tree_sha256
        ),
        "rows": int(len(audit)),
        "canonical_key": canonical_key,
        "eligible_rows": int(audit["policy_context_eligible"].sum()),
        "summary_path": str(summary_path),
        "summary_sha256": _sha256_file(summary_path),
        "summary": summary,
    }
    return attached, provenance


def verify_embedded_checkpoint_context_audit(
    features: pd.DataFrame,
    *,
    provenance: dict,
) -> tuple[pd.DataFrame, dict]:
    """Verify checkpoint builder's manifest-hashed in-row cadence audit."""

    if (
        provenance.get("source_grain") != "checkpoint_candidate"
        or provenance.get("canonical_key") != "checkpoint_candidate_id"
    ):
        raise ValueError(
            "embedded context audit is allowed only for checkpoint grain"
        )
    experiment = provenance["experiment"]
    declarations = {
        "context_audit_key": "checkpoint_candidate_id",
        "context_eligibility_column": "policy_context_eligible",
        "context_reason_column": "context_audit_reason_codes",
    }
    for field, expected in declarations.items():
        if experiment.get(field) != expected:
            raise ValueError(
                f"checkpoint feature experiment has invalid {field}"
            )
    audit_module_sha = _require_hex_fingerprint(
        experiment.get("context_audit_module_sha256"),
        name="context audit module SHA",
    )
    reviewed_schedule_sha = _require_hex_fingerprint(
        experiment.get("reviewed_schedule_sha256"),
        name="reviewed schedule SHA",
    )
    required = {
        "checkpoint_candidate_id",
        "context_audit_status",
        "context_audit_reason_codes",
        "policy_context_eligible",
        "reviewed_schedule_sha256",
        "context_1m_expected_first",
        "context_1m_expected_last",
        "context_1m_actual_first",
        "context_1m_actual_last",
        "context_5m_expected_first",
        "context_5m_expected_last",
        "context_5m_actual_first",
        "context_5m_actual_last",
    }
    missing = required.difference(features.columns)
    if missing:
        raise ValueError(
            "checkpoint feature shards lack embedded context audit fields: "
            f"{sorted(missing)}"
        )
    if (
        not pd.api.types.is_bool_dtype(
            features["policy_context_eligible"].dtype
        )
        or features["policy_context_eligible"].isna().any()
    ):
        raise ValueError(
            "embedded context eligibility must contain literal booleans"
        )
    status = features["context_audit_status"].astype("string").str.lower()
    reason = features["context_audit_reason_codes"].astype("string")
    eligible = features["policy_context_eligible"].astype(bool)
    if not status.isin({"pass", "quarantine", "unverifiable"}).all():
        raise ValueError("embedded context audit has unsupported status")
    if not np.array_equal(
        eligible.to_numpy(dtype=bool),
        status.eq("pass").to_numpy(dtype=bool),
    ):
        raise ValueError(
            "embedded context eligibility disagrees with audit status"
        )
    if not reason.loc[eligible].eq("PASS").all():
        raise ValueError(
            "eligible embedded context rows must have PASS reason"
        )
    schedule_values = set(
        features["reviewed_schedule_sha256"].dropna().astype(str)
    )
    if schedule_values != {reviewed_schedule_sha}:
        raise ValueError(
            "embedded context rows use a different reviewed schedule"
        )
    canonical = features["checkpoint_candidate_id"].astype(str)
    if canonical.isna().any() or canonical.duplicated().any():
        raise ValueError(
            "embedded context audit is not one row per checkpoint candidate"
        )
    fingerprint_payload = {
        "schema": 1,
        "storage": "feature_shard_embedded",
        "source_feature_experiment_fingerprint": provenance[
            "experiment_fingerprint"
        ],
        "source_feature_manifest_tree_sha256": provenance[
            "feature_manifest_tree_sha256"
        ],
        "canonical_key": "checkpoint_candidate_id",
        "rows": int(len(features)),
        "eligible_rows": int(eligible.sum()),
        "reviewed_schedule_sha256": reviewed_schedule_sha,
        "context_audit_module_sha256": audit_module_sha,
    }
    context_fingerprint = _canonical_sha256(fingerprint_payload)
    attached = features.copy()
    attached["context_audit_fingerprint"] = context_fingerprint
    audit_provenance = {
        **fingerprint_payload,
        "status": "verified",
        "context_audit_fingerprint": context_fingerprint,
        "context_audit_path": None,
        "context_audit_sha256": None,
        "summary_path": None,
        "summary_sha256": None,
        "summary": {
            "status": "complete",
            "storage": "feature_shard_embedded",
            "join_key": ["checkpoint_candidate_id"],
            "eligibility_column": "policy_context_eligible",
            "live_or_order_endpoints_used": False,
        },
    }
    return attached, audit_provenance


def build_exact_clock_direction_labels(
    frame: pd.DataFrame,
    *,
    minute_root: Path,
    minimum_move_bps: float = 0.0,
) -> tuple[pd.DataFrame, dict]:
    """Rebuild 15m/60m outcomes on strict consecutive one-minute clocks."""

    if minimum_move_bps < 0:
        raise ValueError("minimum_move_bps must be non-negative")
    required = {
        "security_id",
        "decision_time",
        "date",
        "desired_sign",
    }
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(
            f"exact-clock labels require columns: {sorted(missing)}"
        )
    decisions = pd.to_datetime(
        frame["decision_time"], errors="coerce"
    )
    sessions = pd.to_datetime(frame["date"], errors="coerce").dt.normalize()
    security_ids = pd.to_numeric(
        frame["security_id"], errors="coerce"
    )
    signs = pd.to_numeric(frame["desired_sign"], errors="coerce")
    if (
        decisions.isna().any()
        or sessions.isna().any()
        or security_ids.isna().any()
        or not signs.isin([-1, 1]).all()
    ):
        raise ValueError("invalid metadata for exact-clock direction labels")
    output = pd.DataFrame(index=frame.index)
    for spec in DEFAULT_DIRECTION_LABELS:
        prefix = f"label_{spec.name}"
        output[prefix] = np.nan
        output[f"{prefix}_end_time"] = pd.NaT
        output[f"{prefix}_status"] = "future_unavailable"
        output[f"{prefix}_reference_time"] = pd.NaT
        output[f"{prefix}_target_bar_time"] = pd.NaT
        output[f"{prefix}_expected_future_rows"] = int(
            spec.horizon_minutes
        )
        output[f"{prefix}_actual_future_rows"] = 0
        output[f"{prefix}_missing_future_rows"] = int(
            spec.horizon_minutes
        )
        output[f"{prefix}_raw_return_pct"] = np.nan
        output[f"{prefix}_direction_return_pct"] = np.nan

    threshold_pct = float(minimum_move_bps) / 100.0
    group_keys = security_ids.astype(int)
    for security_id, positions in frame.groupby(
        group_keys, sort=True
    ).groups.items():
        group_sessions = sessions.loc[positions]
        start = group_sessions.min()
        end = group_sessions.max() + pd.Timedelta(hours=23, minutes=59)
        minute = read_security_csv(
            minute_root,
            int(security_id),
            start=start,
            end=end,
        )
        for position in positions:
            decision = pd.Timestamp(decisions.loc[position])
            session = pd.Timestamp(sessions.loc[position])
            sign = int(signs.loc[position])
            reference_time = decision - pd.Timedelta(minutes=1)
            if decision.normalize() != session:
                for spec in DEFAULT_DIRECTION_LABELS:
                    output.loc[
                        position, f"label_{spec.name}_status"
                    ] = "decision_session_mismatch"
                continue
            reference_available = reference_time in minute.index
            for spec in DEFAULT_DIRECTION_LABELS:
                prefix = f"label_{spec.name}"
                horizon = int(spec.horizon_minutes)
                end_time = decision + pd.Timedelta(minutes=horizon)
                target_bar_time = end_time - pd.Timedelta(minutes=1)
                output.loc[position, f"{prefix}_reference_time"] = (
                    reference_time
                )
                output.loc[position, f"{prefix}_target_bar_time"] = (
                    target_bar_time
                )
                if end_time > session + pd.Timedelta(hours=15, minutes=30):
                    output.loc[position, f"{prefix}_status"] = (
                        "crosses_session_close"
                    )
                    continue
                if not reference_available:
                    output.loc[position, f"{prefix}_status"] = (
                        "reference_minute_unavailable"
                    )
                    continue
                expected = pd.date_range(
                    decision,
                    periods=horizon,
                    freq="1min",
                )
                actual = int(expected.isin(minute.index).sum())
                output.loc[
                    position, f"{prefix}_actual_future_rows"
                ] = actual
                output.loc[
                    position, f"{prefix}_missing_future_rows"
                ] = horizon - actual
                if actual != horizon:
                    output.loc[position, f"{prefix}_status"] = (
                        "future_grid_gap"
                    )
                    continue
                reference_close = float(
                    minute.loc[reference_time, "close"]
                )
                target_close = float(
                    minute.loc[target_bar_time, "close"]
                )
                raw_return = (
                    (target_close / reference_close - 1.0) * 100.0
                )
                directional_return = raw_return * sign
                output.loc[position, prefix] = float(
                    directional_return > threshold_pct
                )
                output.loc[position, f"{prefix}_end_time"] = end_time
                output.loc[position, f"{prefix}_status"] = "available"
                output.loc[
                    position, f"{prefix}_raw_return_pct"
                ] = raw_return
                output.loc[
                    position, f"{prefix}_direction_return_pct"
                ] = directional_return
    status_counts = {
        spec.name: {
            str(key): int(value)
            for key, value in output[
                f"label_{spec.name}_status"
            ].value_counts(dropna=False).items()
        }
        for spec in DEFAULT_DIRECTION_LABELS
    }
    audit = {
        "label_engine": EXACT_CLOCK_LABEL_ENGINE,
        "source": "verified_one_minute_csv",
        "builder_realized_columns_used": False,
        "reference_definition": "decision_time_minus_1m_close",
        "future_grid_definition": (
            "all consecutive 1m bars decision_time through "
            "decision_time+horizon-1m"
        ),
        "end_time_definition": "decision_time_plus_horizon",
        "missing_minute_policy": "censor",
        "minimum_move_bps": float(minimum_move_bps),
        "rows": int(len(frame)),
        "status_counts": status_counts,
    }
    return output, audit


def _datetime_metadata_equal(
    canonical: pd.Series,
    shard: pd.Series,
) -> bool:
    """Compare timestamp values without depending on parquet time units.

    PyArrow may restore the same timestamp values as datetime64[ms],
    datetime64[us], or datetime64[ns] depending on the source schema.
    ``Series.equals`` treats those resolutions as unequal even when every
    represented timestamp is identical.  Normalize both sides to nanoseconds
    and compare values only; invalid timestamps remain fail-closed.
    """

    if len(canonical) != len(shard):
        return False
    canonical_time = pd.to_datetime(canonical, errors="coerce")
    shard_time = pd.to_datetime(shard, errors="coerce")
    if canonical_time.isna().any() or shard_time.isna().any():
        return False
    try:
        canonical_ns = canonical_time.astype("datetime64[ns]").to_numpy()
        shard_ns = shard_time.astype("datetime64[ns]").to_numpy()
    except (TypeError, ValueError, OverflowError):
        return False
    return bool(np.array_equal(canonical_ns, shard_ns))


def load_verified_feature_experiment(
    experiment_root: Path,
    *,
    episodes_path: Path = EPISODES,
    candidate_checkpoints_path: Path | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Load a complete experiment after validating every provenance layer."""

    experiment_root = Path(experiment_root)
    episodes_path = Path(episodes_path)
    checkpoint_grain = candidate_checkpoints_path is not None
    canonical_path = (
        Path(candidate_checkpoints_path)
        if checkpoint_grain
        else episodes_path
    )
    canonical_key = (
        "checkpoint_candidate_id" if checkpoint_grain else "episode_id"
    )
    source_sha_field = (
        "checkpoint_sha256" if checkpoint_grain else "episode_sha256"
    )
    source_path_field = (
        "checkpoint_source" if checkpoint_grain else "episode_source"
    )
    summary_count_field = (
        "candidates_requested"
        if checkpoint_grain
        else "episodes_requested"
    )
    manifest_ids_fields = (
        ("canonical_ids", "checkpoint_candidate_ids")
        if checkpoint_grain
        else ("canonical_ids", "episode_ids")
    )
    experiment_path = experiment_root / "experiment.json"
    summary_path = experiment_root / "summary.json"
    if not experiment_path.exists() or not summary_path.exists():
        raise FileNotFoundError(
            "feature experiment requires experiment.json and summary.json"
        )
    if not canonical_path.exists():
        raise FileNotFoundError(
            f"canonical feature ledger missing: {canonical_path}"
        )
    experiment = _read_json(experiment_path)
    summary = _read_json(summary_path)
    fingerprint = _require_hex_fingerprint(
        experiment.get("experiment_fingerprint"),
        name="experiment_fingerprint",
    )
    recomputed_fingerprint = _recompute_experiment_fingerprint(experiment)
    if recomputed_fingerprint != fingerprint:
        raise ValueError(
            "experiment fingerprint does not match experiment.json "
            "specification"
        )
    experiment_id = str(experiment.get("experiment_id") or "")
    if not experiment_id.endswith(f"-{fingerprint[:12]}"):
        raise ValueError(
            "experiment_id is inconsistent with experiment fingerprint"
        )
    if summary.get("status") != "complete":
        raise ValueError("feature experiment summary is not complete")
    if summary.get("experiment_fingerprint") != fingerprint:
        raise ValueError("summary uses a different experiment fingerprint")
    if checkpoint_grain and (
        experiment.get("source_grain") != "checkpoint_candidate"
        or experiment.get("canonical_key") != canonical_key
        or experiment.get("future_setup_or_option_data_used") is not False
        or experiment.get("live_or_order_endpoints_used") is not False
    ):
        raise ValueError(
            "checkpoint feature experiment must declare its source grain, "
            "canonical key, and historical-only information set"
        )
    source_sha = _require_hex_fingerprint(
        experiment.get(source_sha_field),
        name=source_sha_field,
    )
    actual_source_sha = _sha256_file(canonical_path)
    if actual_source_sha != source_sha:
        raise ValueError(
            f"{'checkpoint' if checkpoint_grain else 'episode'} SHA does "
            "not match the feature experiment"
        )
    declared_source = str(experiment.get(source_path_field) or "")
    if not declared_source:
        raise ValueError(
            f"feature experiment lacks {source_path_field}"
        )
    horizons_1m = {int(value) for value in experiment.get("horizons_1m", [])}
    horizons_5m = {int(value) for value in experiment.get("horizons_5m", [])}
    if 15 not in horizons_1m or 12 not in horizons_5m:
        raise ValueError(
            "feature experiment lacks required 15m/60m forecast horizons"
        )

    canonical_source = pd.read_parquet(canonical_path)
    required_episode_columns = {
        canonical_key,
        "episode_id",
        "date",
        "decision_time",
        "symbol",
        "desired_direction",
        "desired_sign",
        "checkpoint",
    }
    missing = required_episode_columns.difference(canonical_source.columns)
    if missing:
        raise ValueError(
            f"canonical episode ledger missing columns: {sorted(missing)}"
        )
    source_canonical_rows = int(len(canonical_source))
    source_episode_count = int(
        canonical_source["episode_id"].astype(str).nunique()
    )
    if checkpoint_grain:
        experiment_start = pd.to_datetime(
            experiment.get("start_date"), errors="coerce"
        )
        if pd.isna(experiment_start):
            raise ValueError(
                "checkpoint feature experiment lacks a valid start_date"
            )
        experiment_start = pd.Timestamp(experiment_start).normalize()
        if experiment_start != FAIR_KRONOS_EVALUATION_START_DATE:
            raise ValueError(
                "checkpoint feature experiment must use the frozen "
                "2024-07-01 fair cutoff"
            )
        canonical_decision = pd.to_datetime(
            canonical_source["decision_time"], errors="coerce"
        )
        if canonical_decision.isna().any():
            raise ValueError(
                "canonical checkpoint ledger has invalid decision_time"
            )
        episodes = canonical_source.loc[
            canonical_decision.dt.normalize().ge(experiment_start)
        ].copy()
        expected_canonical_rows = int(
            experiment.get("expected_canonical_rows", -1)
        )
        if expected_canonical_rows != len(episodes):
            raise ValueError(
                "checkpoint experiment expected_canonical_rows differs "
                "from the fair-cutoff canonical ledger"
            )
    else:
        episodes = canonical_source.copy()
    episodes[canonical_key] = episodes[canonical_key].astype(str)
    if episodes[canonical_key].duplicated().any():
        raise ValueError(
            f"canonical ledger has duplicate {canonical_key} values"
        )
    canonical_ids = episodes[canonical_key].tolist()

    manifest_paths = sorted(experiment_root.rglob("batch=*.manifest.json"))
    data_paths = sorted(experiment_root.rglob("batch=*.parquet"))
    expected_data_paths = sorted(
        _parquet_for_manifest(path) for path in manifest_paths
    )
    if not manifest_paths:
        raise ValueError("feature experiment contains no batch shards")
    if data_paths != expected_data_paths:
        raise ValueError("orphan batch parquet or manifest detected")

    shards: list[pd.DataFrame] = []
    shard_audit: list[dict] = []
    for manifest_path, data_path in zip(manifest_paths, data_paths):
        manifest = _read_json(manifest_path)
        if manifest.get("experiment_fingerprint") != fingerprint:
            raise ValueError(
                f"mixed experiment fingerprint in {manifest_path}"
            )
        if not data_path.exists():
            raise FileNotFoundError(f"missing shard parquet: {data_path}")
        actual_sha = _sha256_file(data_path)
        if manifest.get("parquet_sha256") != actual_sha:
            raise ValueError(f"shard SHA mismatch: {data_path}")
        shard = pd.read_parquet(data_path)
        if (
            canonical_key not in shard
            or "episode_id" not in shard
            or "experiment_fingerprint" not in shard
        ):
            raise ValueError(f"shard lacks provenance columns: {data_path}")
        row_fingerprints = set(
            shard["experiment_fingerprint"].dropna().astype(str)
        )
        if row_fingerprints != {fingerprint}:
            raise ValueError(f"mixed row fingerprints in {data_path}")
        ids = shard[canonical_key].astype(str).tolist()
        if checkpoint_grain:
            if (
                manifest.get("source_grain") != "checkpoint_candidate"
                or manifest.get("canonical_key") != canonical_key
                or manifest.get("canonical_ids") != ids
                or manifest.get("checkpoint_candidate_ids") != ids
            ):
                raise ValueError(
                    "checkpoint shard grain/key/canonical order differs "
                    f"from manifest: {data_path}"
                )
            if "canonical_id" not in shard or not shard[
                "canonical_id"
            ].astype(str).eq(shard[canonical_key].astype(str)).all():
                raise ValueError(
                    f"checkpoint shard canonical_id mismatch: {data_path}"
                )
            episode_ids = shard["episode_id"].astype(str).tolist()
            if manifest.get("episode_ids") != episode_ids:
                raise ValueError(
                    f"checkpoint shard episode order differs: {data_path}"
                )
            if (
                "source_row_fingerprint" not in shard
                or shard["source_row_fingerprint"].isna().any()
                or manifest.get("source_row_fingerprints")
                != shard["source_row_fingerprint"].astype(str).tolist()
            ):
                raise ValueError(
                    "checkpoint source row fingerprints are missing or "
                    f"inconsistent: {data_path}"
                )
            if manifest.get("reviewed_schedule_sha256") != experiment.get(
                "reviewed_schedule_sha256"
            ):
                raise ValueError(
                    f"checkpoint reviewed schedule mismatch: {data_path}"
                )
            if (
                int(manifest.get("complete_feature_rows", -1))
                != int(shard["feature_status"].eq("complete").sum())
                or int(
                    manifest.get("policy_context_eligible_rows", -1)
                )
                != int(
                    shard["policy_context_eligible"]
                    .fillna(False)
                    .astype(bool)
                    .sum()
                )
            ):
                raise ValueError(
                    f"checkpoint manifest row diagnostics mismatch: {data_path}"
                )
        else:
            declared_ids = next(
                (
                    manifest.get(field)
                    for field in manifest_ids_fields
                    if manifest.get(field) is not None
                ),
                None,
            )
            if declared_ids != ids:
                raise ValueError(
                    "shard canonical order differs from manifest: "
                    f"{data_path}"
                )
        if int(manifest.get("rows", -1)) != len(shard):
            raise ValueError(f"shard row count differs from manifest: {data_path}")
        if shard[canonical_key].astype(str).duplicated().any():
            raise ValueError(
                f"duplicate canonical ids inside shard: {data_path}"
            )
        declared_security_id = manifest.get("security_id")
        if "security_id" in shard and len(shard):
            security_ids = set(
                pd.to_numeric(shard["security_id"], errors="coerce")
                .dropna()
                .astype(int)
            )
            if security_ids != {int(declared_security_id)}:
                raise ValueError(f"security id mismatch in {data_path}")
        shards.append(shard)
        shard_audit.append(
            {
                "manifest": str(manifest_path),
                "parquet": str(data_path),
                "parquet_sha256": actual_sha,
                "rows": int(len(shard)),
            }
        )

    consolidated = pd.concat(shards, ignore_index=True, sort=False)
    consolidated[canonical_key] = consolidated[canonical_key].astype(str)
    if consolidated[canonical_key].duplicated().any():
        duplicates = consolidated.loc[
            consolidated[canonical_key].duplicated(keep=False),
            canonical_key,
        ].unique()
        raise ValueError(
            "canonical candidates duplicated across shards: "
            f"{duplicates[:5].tolist()}"
        )
    if checkpoint_grain and consolidated[
        "source_row_fingerprint"
    ].astype(str).duplicated().any():
        raise ValueError(
            "checkpoint source row fingerprints duplicate across shards"
        )
    actual_ids = set(consolidated[canonical_key])
    expected_ids = set(canonical_ids)
    if actual_ids != expected_ids:
        missing_ids = sorted(expected_ids.difference(actual_ids))
        extra_ids = sorted(actual_ids.difference(expected_ids))
        raise ValueError(
            "feature experiment is not one row per canonical candidate: "
            f"missing={len(missing_ids)}, extra={len(extra_ids)}"
        )
    if (
        int(summary.get(summary_count_field, -1)) != len(episodes)
        or int(summary.get("output_rows", -1)) != len(episodes)
    ):
        raise ValueError(
            "summary row counts do not match canonical candidates"
        )
    if checkpoint_grain:
        if (
            summary.get("source_grain") != "checkpoint_candidate"
            or summary.get("canonical_key") != canonical_key
            or summary.get("checkpoint_sha256") != source_sha
            or int(
                summary.get("canonical_candidates_available", -1)
            )
            != len(episodes)
            or int(
                summary.get("unique_checkpoint_candidate_ids", -1)
            )
            != len(episodes)
            or summary.get("selection_filters_active") is not False
            or summary.get("future_setup_or_option_data_used") is not False
            or summary.get("live_or_order_endpoints_used") is not False
            or bool(summary.get("security_ids_with_no_csv"))
            or int(summary.get("policy_context_eligible_rows", -1))
            != int(
                consolidated["policy_context_eligible"]
                .fillna(False)
                .astype(bool)
                .sum()
            )
        ):
            raise ValueError(
                "checkpoint feature summary is not a complete, uncapped, "
                "historical-only canonical run"
            )
    order = pd.Series(
        np.arange(len(canonical_ids), dtype=int),
        index=pd.Index(canonical_ids),
    )
    consolidated["__canonical_order"] = consolidated[canonical_key].map(
        order
    )
    consolidated = consolidated.sort_values(
        "__canonical_order", kind="stable"
    ).drop(columns="__canonical_order").reset_index(drop=True)

    # The source hash proves which corrected ledger was used; these equality
    # checks also make accidental stale metadata inside a validly hashed shard
    # visible.
    comparable = [
        column
        for column in (
            "episode_id",
            "symbol",
            "checkpoint",
            "desired_direction",
            "desired_sign",
            "date",
            "decision_time",
            "security_id",
            "first_side",
            "first_rank",
            "first_return_pct",
            "accumulated_count",
        )
        if (
            column != canonical_key
            and column in episodes.columns
            and column in consolidated.columns
        )
    ]
    metadata = episodes[[canonical_key, *comparable]].merge(
        consolidated[[canonical_key, *comparable]],
        on=canonical_key,
        suffixes=("_canonical", "_shard"),
        validate="one_to_one",
    )
    for column in comparable:
        canonical = metadata[f"{column}_canonical"]
        shard = metadata[f"{column}_shard"]
        if column in {"date", "decision_time"}:
            equal = _datetime_metadata_equal(canonical, shard)
        elif column in {
            "desired_sign",
            "security_id",
            "first_rank",
            "first_return_pct",
            "accumulated_count",
        }:
            equal = bool(
                np.allclose(
                    pd.to_numeric(canonical, errors="coerce").to_numpy(
                        dtype=float
                    ),
                    pd.to_numeric(shard, errors="coerce").to_numpy(
                        dtype=float
                    ),
                    equal_nan=True,
                )
            )
        else:
            equal = canonical.astype(str).equals(shard.astype(str))
        if not equal:
            raise ValueError(
                f"shard {column} differs from canonical source"
            )
    manifest_tree_sha256, manifest_tree_count = (
        _feature_manifest_tree_identity(experiment_root)
    )
    provenance = {
        "experiment_id": experiment.get("experiment_id"),
        "experiment_fingerprint": fingerprint,
        "experiment_fingerprint_recomputed": recomputed_fingerprint,
        "experiment_fingerprint_verified": True,
        "canonical_source_path": str(canonical_path),
        "canonical_source_sha256": source_sha,
        "canonical_source_field": source_sha_field,
        "source_grain": (
            "checkpoint_candidate"
            if checkpoint_grain
            else "first_entry_episode"
        ),
        "canonical_key": canonical_key,
        "episode_sha256": (
            source_sha if not checkpoint_grain else None
        ),
        "checkpoint_sha256": (
            source_sha if checkpoint_grain else None
        ),
        "episodes": int(
            episodes["episode_id"].nunique()
        ),
        "canonical_rows": int(len(episodes)),
        "source_canonical_rows": source_canonical_rows,
        "source_episodes": source_episode_count,
        "shards": int(len(shards)),
        "feature_manifest_tree_sha256": manifest_tree_sha256,
        "feature_manifest_count": manifest_tree_count,
        "shard_audit": shard_audit,
        "experiment": experiment,
        "summary": summary,
    }
    return consolidated, provenance


def prepare_auditable_features(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Apply the frozen direction transformation and audit the exact schema."""

    required = {
        "desired_sign",
        *BASELINE_DIRECTIONAL_SOURCES,
        *BASELINE_PASSTHROUGH_FEATURES,
        *KRONOS_FEATURES,
    }
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(
            f"feature shards lack required model columns: {sorted(missing)}"
        )
    work = frame.copy()
    sign = pd.to_numeric(work["desired_sign"], errors="coerce")
    if not sign.isin([-1, 1]).all():
        raise ValueError("desired_sign must be -1 or +1 for every episode")
    transformations = {}
    for source in BASELINE_DIRECTIONAL_SOURCES:
        destination = f"baseline_direction__{source}"
        work[destination] = (
            pd.to_numeric(work[source], errors="coerce") * sign
        )
        transformations[destination] = f"{source} * desired_sign"
    for feature in (*BASELINE_PASSTHROUGH_FEATURES, *KRONOS_FEATURES):
        work[feature] = pd.to_numeric(work[feature], errors="coerce")

    feature_status = work.get(
        "feature_status", pd.Series("missing", index=work.index)
    ).astype(str)
    complete = feature_status.eq("complete")
    finite_by_feature: dict[str, pd.Series] = {}
    audit_rows = []
    for tier, features in (
        ("mover_history", BASELINE_FEATURES),
        ("kronos_increment", KRONOS_FEATURES),
    ):
        for feature in features:
            values = pd.to_numeric(work[feature], errors="coerce")
            finite = np.isfinite(values.to_numpy(dtype=float))
            finite_by_feature[feature] = pd.Series(
                finite, index=work.index
            )
            finite_complete = finite & complete.to_numpy()
            audit_rows.append(
                {
                    "tier": tier,
                    "feature": feature,
                    "rows": int(len(work)),
                    "finite_rows": int(finite.sum()),
                    "missing_or_nonfinite_rows": int((~finite).sum()),
                    "finite_complete_rows": int(finite_complete.sum()),
                }
            )
            if complete.any() and not finite_complete.any():
                raise ValueError(
                    f"feature is entirely unavailable on complete rows: {feature}"
                )
    baseline_complete = pd.concat(
        [finite_by_feature[feature] for feature in BASELINE_FEATURES],
        axis=1,
    ).all(axis=1)
    kronos_complete = pd.concat(
        [finite_by_feature[feature] for feature in KRONOS_FEATURES],
        axis=1,
    ).all(axis=1)
    work["__baseline_feature_set_complete"] = baseline_complete
    work["__kronos_feature_set_complete"] = complete & kronos_complete
    work["__common_feature_support"] = (
        complete & baseline_complete & kronos_complete
    )
    unavailable_reason = pd.Series("available", index=work.index, dtype=object)
    unavailable_reason.loc[~complete] = "feature_status_not_complete"
    unavailable_reason.loc[
        complete & ~baseline_complete
    ] = "baseline_feature_missing_or_nonfinite"
    unavailable_reason.loc[
        complete & baseline_complete & ~kronos_complete
    ] = "kronos_feature_missing_or_nonfinite"
    work["__common_feature_support_reason"] = unavailable_reason
    audit = {
        "baseline_features": list(BASELINE_FEATURES),
        "kronos_features": list(KRONOS_FEATURES),
        "structurally_unavailable_baseline_features": {
            feature: (
                "maximum-window return requires one more close than the "
                "frozen raw-history cap"
            )
            for feature in STRUCTURALLY_UNAVAILABLE_BASELINE_FEATURES
        },
        "structurally_unavailable_feature_finite_rows": {
            feature: int(
                np.isfinite(
                    pd.to_numeric(work[feature], errors="coerce").to_numpy(
                        dtype=float
                    )
                ).sum()
            )
            for feature in STRUCTURALLY_UNAVAILABLE_BASELINE_FEATURES
        },
        "directional_transformations": transformations,
        "rows": int(len(work)),
        "complete_feature_rows": int(complete.sum()),
        "baseline_only_support_rows": int(baseline_complete.sum()),
        "kronos_complete_rows": int(
            (complete & kronos_complete).sum()
        ),
        "common_support_rows": int(
            work["__common_feature_support"].sum()
        ),
        "common_support_fraction": (
            float(work["__common_feature_support"].mean())
            if len(work)
            else np.nan
        ),
        "common_support_required_for_challenger_selection": True,
        "numeric_imputation_allowed": False,
        "common_support_reason_counts": {
            str(key): int(value)
            for key, value in unavailable_reason.value_counts(
                dropna=False
            ).items()
        },
        "feature_rows": audit_rows,
    }
    return work, audit


def _json_safe(value):
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if math.isfinite(float(value)) else None
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    return value


def _write_parquet_atomic(frame: pd.DataFrame, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    frame.to_parquet(temporary, index=False)
    os.replace(temporary, path)


def evaluation_specification(
    *,
    provenance: dict,
    minute_provenance: dict,
    entry_validation_provenance: dict,
    context_audit_provenance: dict,
    minimum_move_bps: float,
    backends: Sequence[str],
    n_splits: int,
    embargo_days: float,
    min_fit_sessions: int,
    min_calibration_sessions: int,
    min_validation_sessions: int,
    min_test_sessions: int,
    evaluation_start_date: pd.Timestamp,
    seed: int,
    prediction_join_key: str = "episode_id",
) -> tuple[dict, str]:
    specification = {
        "schema": 3,
        "source_experiment_id": provenance["experiment_id"],
        "source_experiment_fingerprint": provenance[
            "experiment_fingerprint"
        ],
        "canonical_source_sha256": provenance.get(
            "canonical_source_sha256",
            provenance.get("episode_sha256"),
        ),
        "canonical_source_grain": provenance.get(
            "source_grain", "first_entry_episode"
        ),
        "canonical_key": provenance.get(
            "canonical_key", prediction_join_key
        ),
        "labels": [
            {
                "name": spec.name,
                "horizon_minutes": spec.horizon_minutes,
                "source": "verified_one_minute_csv",
                "label_engine": EXACT_CLOCK_LABEL_ENGINE,
            }
            for spec in DEFAULT_DIRECTION_LABELS
        ],
        "label_engine": EXACT_CLOCK_LABEL_ENGINE,
        "builder_realized_columns_used": False,
        "minute_store_identity_sha256": minute_provenance[
            "minute_store_identity_sha256"
        ],
        "entry_validation_fingerprint": entry_validation_provenance[
            "entry_validation_fingerprint"
        ],
        "context_audit_fingerprint": context_audit_provenance[
            "context_audit_fingerprint"
        ],
        "context_eligibility_column": "policy_context_eligible",
        "entry_validation_eligibility": (
            "intraday_structure_status == pass"
        ),
        "challenger_selection_support": (
            "common rows with complete finite baseline and Kronos features"
        ),
        "numeric_imputation_allowed": False,
        "minimum_move_bps": float(minimum_move_bps),
        "kronos_pretraining_end_date": (
            KRONOS_PRETRAINING_END_DATE.date().isoformat()
        ),
        "evaluation_start_date": (
            pd.Timestamp(evaluation_start_date).date().isoformat()
        ),
        "fair_kronos_evaluation_cutoff_verified": bool(
            pd.Timestamp(evaluation_start_date).normalize()
            >= FAIR_KRONOS_EVALUATION_START_DATE
        ),
        "baseline_features": list(BASELINE_FEATURES),
        "kronos_features": list(KRONOS_FEATURES),
        "backends": list(backends),
        "seed": int(seed),
        "n_splits": int(n_splits),
        "embargo_days": float(embargo_days),
        "minimum_sessions": {
            "fit": int(min_fit_sessions),
            "calibration": int(min_calibration_sessions),
            "validation": int(min_validation_sessions),
            "test": int(min_test_sessions),
        },
        "prediction_output": {
            "join_columns": [prediction_join_key],
            "combined_grain": [
                "label_name",
                "evaluation_fold",
                "split_role",
                prediction_join_key,
            ],
            "replay_file_grain": [
                "evaluation_fold",
                "split_role",
                prediction_join_key,
            ],
            "fold_roles": ["validation", "test"],
            "residual_role": "unscored",
            "one_replay_file_per_label": True,
        },
        "model_source_sha256": _sha256_file(
            ROOT / "kronos_dhan" / "ml" / "mover_direction_model.py"
        ),
        "evaluator_source_sha256": _sha256_file(Path(__file__).resolve()),
    }
    encoded = json.dumps(
        specification, sort_keys=True, separators=(",", ":")
    ).encode()
    fingerprint = hashlib.sha256(encoded).hexdigest()
    return specification, fingerprint


def run_evaluation(
    *,
    experiment_root: Path,
    episodes_path: Path = EPISODES,
    candidate_checkpoints_path: Path | None = None,
    entry_validation_path: Path = DEFAULT_ENTRY_VALIDATION_PATH,
    context_audit_path: Path | None = None,
    minute_root: Path | None = None,
    output_root: Path | None = None,
    minimum_move_bps: float = 0.0,
    backends: Sequence[str] = ("logistic", "histgb"),
    n_splits: int = 5,
    embargo_days: float = 2.0,
    min_fit_sessions: int = 30,
    min_calibration_sessions: int = 10,
    min_validation_sessions: int = 20,
    min_test_sessions: int = 10,
    seed: int = 42,
    start_date: str | pd.Timestamp | None = None,
) -> dict:
    """Consolidate, evaluate both horizons, and atomically persist artifacts."""

    if start_date is None:
        raise ValueError(
            "start_date is required; Kronos comparison must begin on or "
            "after 2024-07-01 because pretraining extends through June 2024"
        )
    evaluation_start_date = pd.to_datetime(
        start_date, errors="coerce"
    )
    if pd.isna(evaluation_start_date):
        raise ValueError("start_date is invalid")
    evaluation_start_date = pd.Timestamp(
        evaluation_start_date
    ).normalize()
    if evaluation_start_date < FAIR_KRONOS_EVALUATION_START_DATE:
        raise ValueError(
            "Kronos fair evaluation start_date cannot precede 2024-07-01"
        )
    features, provenance = load_verified_feature_experiment(
        experiment_root,
        episodes_path=episodes_path,
        candidate_checkpoints_path=candidate_checkpoints_path,
    )
    prediction_join_key = str(provenance["canonical_key"])
    verified_minute_root, minute_provenance = verify_minute_store(
        provenance["experiment"],
        minute_root=minute_root,
    )
    features, entry_validation_provenance = (
        load_verified_entry_validation(
            entry_validation_path,
            features,
            evaluation_start_date=evaluation_start_date,
        )
    )
    if context_audit_path is None:
        features, context_audit_provenance = (
            verify_embedded_checkpoint_context_audit(
                features,
                provenance=provenance,
            )
        )
    else:
        features, context_audit_provenance = load_verified_context_audit(
            context_audit_path,
            features,
            source_experiment_fingerprint=provenance[
                "experiment_fingerprint"
            ],
            source_manifest_tree_sha256=provenance[
                "feature_manifest_tree_sha256"
            ],
            canonical_key=prediction_join_key,
        )
    decision_time = pd.to_datetime(
        features["decision_time"], errors="coerce"
    )
    if decision_time.isna().any():
        raise ValueError("feature experiment contains invalid decision_time")
    features = features.loc[
        decision_time.dt.normalize().ge(evaluation_start_date)
    ].copy().reset_index(drop=True)
    if features.empty:
        raise ValueError("no feature rows remain after fair-evaluation cutoff")
    features, feature_audit = prepare_auditable_features(features)
    nse_entry_eligible = features[
        "nse_entry_validation_eligible"
    ].fillna(False).astype(bool)
    context_eligible = features[
        "policy_context_eligible"
    ].fillna(False).astype(bool)
    features["__evaluation_common_support"] = (
        features["__common_feature_support"].astype(bool)
        & nse_entry_eligible
        & context_eligible
    )
    feature_audit.update(
        {
            "kronos_pretraining_end_date": (
                KRONOS_PRETRAINING_END_DATE.date().isoformat()
            ),
            "evaluation_start_date": (
                evaluation_start_date.date().isoformat()
            ),
            "fair_kronos_evaluation_cutoff_verified": True,
            "post_cutoff_rows": int(len(features)),
            "nse_entry_validation_eligible_rows": int(
                nse_entry_eligible.sum()
            ),
            "evaluation_common_support_rows": int(
                features["__evaluation_common_support"].sum()
            ),
            "context_audit_eligible_rows": int(
                context_eligible.sum()
            ),
            "evaluation_common_support_fraction": (
                float(features["__evaluation_common_support"].mean())
                if len(features)
                else np.nan
            ),
        }
    )
    labels, label_audit = build_exact_clock_direction_labels(
        features,
        minute_root=verified_minute_root,
        minimum_move_bps=minimum_move_bps,
    )
    evaluation_spec, evaluation_fingerprint = evaluation_specification(
        provenance=provenance,
        minute_provenance=minute_provenance,
        entry_validation_provenance=entry_validation_provenance,
        context_audit_provenance=context_audit_provenance,
        minimum_move_bps=minimum_move_bps,
        backends=backends,
        n_splits=n_splits,
        embargo_days=embargo_days,
        min_fit_sessions=min_fit_sessions,
        min_calibration_sessions=min_calibration_sessions,
        min_validation_sessions=min_validation_sessions,
        min_test_sessions=min_test_sessions,
        evaluation_start_date=evaluation_start_date,
        seed=seed,
        prediction_join_key=prediction_join_key,
    )
    if output_root is None:
        experiment_name = str(
            provenance["experiment_id"] or Path(experiment_root).name
        )
        output_root = (
            EVALUATION_ROOT
            / experiment_name
            / f"directional-{evaluation_fingerprint[:12]}"
        )
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    write_json_atomic(
        output_root / "evaluation.json",
        _json_safe(
            {
                **evaluation_spec,
                "evaluation_fingerprint": evaluation_fingerprint,
                "output_root": str(output_root),
                "status": "research_only",
            }
        ),
    )
    write_json_atomic(
        output_root / "source_provenance.json",
        _json_safe(provenance),
    )
    write_json_atomic(
        output_root / "minute_store_provenance.json",
        _json_safe(minute_provenance),
    )
    write_json_atomic(
        output_root / "entry_validation_provenance.json",
        _json_safe(entry_validation_provenance),
    )
    write_json_atomic(
        output_root / "context_audit_provenance.json",
        _json_safe(context_audit_provenance),
    )
    write_json_atomic(
        output_root / "exact_clock_label_audit.json",
        _json_safe(label_audit),
    )
    write_json_atomic(
        output_root / "feature_audit.json",
        _json_safe(feature_audit),
    )

    common_support = features[
        "__evaluation_common_support"
    ].astype(bool)
    raw_feature_complete = features[
        "__common_feature_support"
    ].astype(bool)
    entry_validation_eligible = features[
        "nse_entry_validation_eligible"
    ].astype(bool)
    context_audit_eligible = features[
        "policy_context_eligible"
    ].astype(bool)
    all_oos: list[pd.DataFrame] = []
    metrics_by_label: dict[str, dict] = {}
    fold_metrics: list[dict] = []
    reliability: list[dict] = []
    leaderboard: list[dict] = []
    label_summaries: dict[str, dict] = {}

    for label_number, spec in enumerate(DEFAULT_DIRECTION_LABELS):
        label_column = f"label_{spec.name}"
        end_time_column = f"label_{spec.name}_end_time"
        status_column = f"label_{spec.name}_status"
        evaluation_label = f"__evaluation_{label_column}"
        evaluation_end = f"__evaluation_{end_time_column}"
        model_frame = pd.concat(
            [
                features,
                labels,
                pd.DataFrame(
                    {
                        evaluation_label: labels[label_column].where(
                            common_support
                        ),
                        evaluation_end: labels[end_time_column],
                    },
                    index=features.index,
                ),
            ],
            axis=1,
        ).copy()
        model = NestedMoverDirectionModel(
            seed=int(seed) + label_number * 1_000,
            backends=tuple(backends),
        )
        oos = model.evaluate(
            model_frame,
            label_column=evaluation_label,
            end_time_column=evaluation_end,
            baseline_features=BASELINE_FEATURES,
            kronos_features=KRONOS_FEATURES,
            n_splits=n_splits,
            embargo_days=embargo_days,
            min_fit_sessions=min_fit_sessions,
            min_calibration_sessions=min_calibration_sessions,
            min_validation_sessions=min_validation_sessions,
            min_test_sessions=min_test_sessions,
        )
        oos.insert(0, "label_name", spec.name)
        oos.insert(1, "horizon_minutes", int(spec.horizon_minutes))
        oos["prediction_source_grain"] = provenance["source_grain"]
        oos["prediction_canonical_key"] = prediction_join_key
        source_positions = oos["source_position"].astype(int).to_numpy()
        oos["outcome_label"] = labels.iloc[source_positions][
            label_column
        ].to_numpy()
        oos["outcome_status"] = labels.iloc[source_positions][
            status_column
        ].astype(str).to_numpy()
        for suffix in (
            "reference_time",
            "target_bar_time",
            "expected_future_rows",
            "actual_future_rows",
            "missing_future_rows",
            "raw_return_pct",
            "direction_return_pct",
        ):
            source_column = f"{label_column}_{suffix}"
            oos[f"outcome_{suffix}"] = labels.iloc[source_positions][
                source_column
            ].to_numpy()
        oos["source_feature_status"] = features.iloc[source_positions][
            "feature_status"
        ].astype(str).to_numpy()
        oos["source_common_feature_support"] = features.iloc[
            source_positions
        ]["__common_feature_support"].astype(bool).to_numpy()
        oos["source_common_feature_support_reason"] = features.iloc[
            source_positions
        ]["__common_feature_support_reason"].astype(str).to_numpy()
        oos["nse_entry_validation_eligible"] = features.iloc[
            source_positions
        ]["nse_entry_validation_eligible"].astype(bool).to_numpy()
        oos["nse_entry_intraday_structure_status"] = features.iloc[
            source_positions
        ]["nse_entry_intraday_structure_status"].astype(str).to_numpy()
        oos["nse_entry_intraday_structure_reason_codes"] = features.iloc[
            source_positions
        ]["nse_entry_intraday_structure_reason_codes"].astype(str).to_numpy()
        oos["policy_context_eligible"] = features.iloc[
            source_positions
        ]["policy_context_eligible"].astype(bool).to_numpy()
        oos["context_audit_status"] = features.iloc[
            source_positions
        ]["context_audit_status"].astype(str).to_numpy()
        feature_unavailable_by_source = (
            labels[label_column].notna() & ~raw_feature_complete
        )
        feature_unavailable = feature_unavailable_by_source.iloc[
            source_positions
        ].to_numpy()
        oos.loc[feature_unavailable, "score_status"] = (
            "feature_unavailable"
        )
        entry_invalid_by_source = (
            labels[label_column].notna() & ~entry_validation_eligible
        )
        entry_invalid = entry_invalid_by_source.iloc[
            source_positions
        ].to_numpy()
        oos.loc[entry_invalid, "score_status"] = (
            "nse_entry_validation_failed"
        )
        context_invalid_by_source = (
            labels[label_column].notna() & ~context_audit_eligible
        )
        context_invalid = context_invalid_by_source.iloc[
            source_positions
        ].to_numpy()
        oos.loc[context_invalid, "score_status"] = (
            "context_audit_ineligible"
        )
        eligible_by_source = (
            labels[label_column].notna() & common_support
        )
        oos["evaluation_eligible"] = eligible_by_source.iloc[
            source_positions
        ].to_numpy()
        all_oos.append(oos)
        metrics_by_label[spec.name] = model.metrics
        for row in model.metrics.get("folds", []):
            flat = {
                key: value
                for key, value in row.items()
                if key != "reliability"
            }
            flat["label_name"] = spec.name
            fold_metrics.append(flat)
            for bin_row in row.get("reliability", []):
                reliability.append(
                    {
                        "label_name": spec.name,
                        "fold": row.get("fold"),
                        "probability_lower_fit_role": row.get(
                            "probability_lower_fit_role",
                            "calibration",
                        ),
                        **bin_row,
                    }
                )
        for row in model.metrics.get("validation_leaderboard", []):
            leaderboard.append({"label_name": spec.name, **row})
        label_summaries[spec.name] = {
            "horizon_minutes": int(spec.horizon_minutes),
            "label_engine": EXACT_CLOCK_LABEL_ENGINE,
            "builder_realized_columns_used": False,
            "outcome_status_counts": {
                str(key): int(value)
                for key, value in labels[status_column]
                .value_counts(dropna=False)
                .items()
            },
            "evaluation_eligible": int(
                (labels[label_column].notna() & common_support).sum()
            ),
            "nse_entry_validation_failed_with_label": int(
                entry_invalid_by_source.sum()
            ),
            "feature_unavailable_with_label": int(
                feature_unavailable_by_source.sum()
            ),
            "context_audit_ineligible_with_label": int(
                context_invalid_by_source.sum()
            ),
            "score_status_counts": {
                str(key): int(value)
                for key, value in oos["score_status"]
                .value_counts(dropna=False)
                .items()
            },
            "split_role_counts": {
                str(key): int(value)
                for key, value in oos["split_role"]
                .value_counts(dropna=False)
                .items()
            },
            "chosen_oos": model.metrics.get("chosen_oos", {}),
            "chosen_validation": model.metrics.get(
                "chosen_validation", {}
            ),
            "challenger_oos": model.metrics.get("challenger_oos", {}),
        }

    combined_oos = pd.concat(all_oos, ignore_index=True, sort=False)
    replay_required = {
        "label_name",
        prediction_join_key,
        "episode_id",
        "evaluation_fold",
        "split_role",
        "score_status",
        "probability",
        "probability_lower",
        "decision_time",
        "date",
        "checkpoint",
        "symbol",
    }
    missing_replay_columns = replay_required.difference(
        combined_oos.columns
    )
    if missing_replay_columns:
        raise ValueError(
            "direction evaluation artifact is not replay-compatible; "
            f"missing {sorted(missing_replay_columns)}"
        )
    prediction_grain = [
        "label_name",
        "evaluation_fold",
        "split_role",
        prediction_join_key,
    ]
    if combined_oos.duplicated(prediction_grain).any():
        duplicate = combined_oos.loc[
            combined_oos.duplicated(prediction_grain, keep=False),
            prediction_grain,
        ].head(5)
        raise ValueError(
            "direction evaluation rows are not unique at "
            "label/fold/split/canonical-candidate grain: "
            f"{duplicate.to_dict(orient='records')}"
        )
    folded = combined_oos[
        combined_oos["evaluation_fold"].notna()
    ]
    unexpected_roles = set(
        folded["split_role"].dropna().astype(str)
    ).difference({"validation", "test"})
    if unexpected_roles:
        raise ValueError(
            "folded direction predictions contain unsupported roles: "
            f"{sorted(unexpected_roles)}"
        )
    role_coverage = folded.groupby(
        ["label_name", "evaluation_fold"], dropna=False
    )["split_role"].agg(lambda values: set(values.astype(str)))
    incomplete_roles = role_coverage[
        ~role_coverage.map(
            lambda roles: {"validation", "test"}.issubset(roles)
        )
    ]
    if not incomplete_roles.empty:
        raise ValueError(
            "direction evaluation fold lacks validation/test rows: "
            f"{incomplete_roles.to_dict()}"
        )
    invalid_scored = combined_oos["score_status"].eq("scored") & ~(
        combined_oos["split_role"].isin(["validation", "test"])
        & combined_oos["evaluation_fold"].notna()
        & combined_oos["probability"].notna()
        & combined_oos["probability_lower"].notna()
    )
    if invalid_scored.any():
        raise ValueError(
            "scored direction rows must have a fold, validation/test role, "
            "probability, and probability lower bound"
        )
    _write_parquet_atomic(
        combined_oos, output_root / "oos_predictions.parquet"
    )
    prediction_artifacts_by_label: dict[str, str] = {}
    for spec in DEFAULT_DIRECTION_LABELS:
        label_predictions = combined_oos[
            combined_oos["label_name"].eq(spec.name)
        ].copy()
        label_path = (
            output_root / f"oos_predictions_{spec.name}.parquet"
        )
        _write_parquet_atomic(label_predictions, label_path)
        prediction_artifacts_by_label[spec.name] = str(label_path)
    _write_parquet_atomic(
        pd.DataFrame(fold_metrics), output_root / "fold_metrics.parquet"
    )
    _write_parquet_atomic(
        pd.DataFrame(reliability), output_root / "reliability.parquet"
    )
    leaderboard_frame = pd.DataFrame(leaderboard)
    successful_leaderboard = leaderboard_frame[
        leaderboard_frame["status"].eq("ok")
    ]
    support_counts = successful_leaderboard.groupby(
        ["label_name", "fold"], dropna=False
    )["n"].nunique()
    if len(support_counts) and support_counts.gt(1).any():
        raise ValueError(
            "direction challengers were not evaluated on common row support"
        )
    _write_parquet_atomic(
        leaderboard_frame,
        output_root / "validation_leaderboard.parquet",
    )
    write_json_atomic(
        output_root / "metrics.json", _json_safe(metrics_by_label)
    )
    trial_grain = ["label_name", "fold", "candidate"]
    if leaderboard_frame.empty or leaderboard_frame.duplicated(
        trial_grain
    ).any():
        raise ValueError(
            "directional validation trial inventory is empty or duplicated"
        )
    horizon_minutes = {
        spec.name: int(spec.horizon_minutes)
        for spec in DEFAULT_DIRECTION_LABELS
    }
    feature_sets = {
        "side_time_base_rate": [],
        "mover_history": list(BASELINE_FEATURES),
        "baseline_plus_kronos": [
            *BASELINE_FEATURES,
            *KRONOS_FEATURES,
        ],
    }
    upstream_variants = (
        leaderboard_frame[
            ["label_name", "candidate", "tier", "backend"]
        ]
        .drop_duplicates()
        .sort_values(
            ["label_name", "candidate", "tier", "backend"],
            kind="mergesort",
        )
    )
    variant_records: list[dict] = []
    for row in upstream_variants.itertuples(index=False):
        tier_features = feature_sets.get(str(row.tier))
        if tier_features is None:
            raise ValueError(
                f"unknown directional feature tier in inventory: {row.tier}"
            )
        variant_records.append(
            {
                "label_name": str(row.label_name),
                "horizon_minutes": int(
                    horizon_minutes[str(row.label_name)]
                ),
                "candidate": str(row.candidate),
                "tier": str(row.tier),
                "backend": str(row.backend),
                "feature_count": int(len(tier_features)),
                "feature_set_sha256": _canonical_sha256(
                    list(tier_features)
                ),
            }
        )
    expected_variants = {
        (
            record["label_name"],
            record["candidate"],
            record["tier"],
            record["backend"],
        )
        for record in variant_records
    }
    for (label_name, fold), group in leaderboard_frame.groupby(
        ["label_name", "fold"], sort=True
    ):
        observed = set(
            group[
                ["label_name", "candidate", "tier", "backend"]
            ].itertuples(index=False, name=None)
        )
        expected_for_label = {
            item for item in expected_variants if item[0] == label_name
        }
        if observed != expected_for_label:
            raise ValueError(
                "directional trial variants differ across folds: "
                f"label={label_name} fold={fold}"
            )
    fold_records = (
        leaderboard_frame[["label_name", "fold"]]
        .drop_duplicates()
        .sort_values(["label_name", "fold"], kind="mergesort")
        .to_dict(orient="records")
    )
    directional_trial_inventory = {
        "schema": 1,
        "status": "complete_research_only",
        "evaluation_fingerprint": evaluation_fingerprint,
        "evaluation_start_date": (
            evaluation_start_date.date().isoformat()
        ),
        "kronos_pretraining_end_date": (
            KRONOS_PRETRAINING_END_DATE.date().isoformat()
        ),
        "fair_kronos_evaluation_cutoff_verified": True,
        "seed": int(seed),
        "label_engine": EXACT_CLOCK_LABEL_ENGINE,
        "builder_realized_columns_used": False,
        "minute_store_identity_sha256": minute_provenance[
            "minute_store_identity_sha256"
        ],
        "entry_validation_fingerprint": entry_validation_provenance[
            "entry_validation_fingerprint"
        ],
        "context_audit_fingerprint": context_audit_provenance[
            "context_audit_fingerprint"
        ],
        "context_audit_status": "verified",
        "context_audit_eligible_rows": int(
            context_audit_eligible.sum()
        ),
        "context_audit_ineligible_rows": int(
            (~context_audit_eligible).sum()
        ),
        "common_support_challenger_selection_verified": True,
        "labels_and_horizons_searched": [
            {
                "label_name": spec.name,
                "horizon_minutes": int(spec.horizon_minutes),
            }
            for spec in DEFAULT_DIRECTION_LABELS
        ],
        "backends_requested": list(backends),
        "feature_tiers_searched": sorted(
            upstream_variants["tier"].astype(str).unique().tolist()
        ),
        "variants": variant_records,
        "unique_upstream_variant_count": int(len(variant_records)),
        "folds": fold_records,
        "unique_label_fold_count": int(len(fold_records)),
        "variant_fold_evaluations": int(len(leaderboard_frame)),
        "variant_fold_status_counts": {
            str(key): int(value)
            for key, value in leaderboard_frame["status"]
            .astype(str)
            .value_counts(dropna=False)
            .items()
        },
        "counting_rule": (
            "one upstream hypothesis per unique "
            "(label,horizon,candidate,tier,backend); folds are evaluations, "
            "not additional hypothesis variants"
        ),
        "validation_leaderboard_sha256": _sha256_file(
            output_root / "validation_leaderboard.parquet"
        ),
    }
    directional_trial_inventory["inventory_sha256"] = _canonical_sha256(
        directional_trial_inventory
    )
    write_json_atomic(
        output_root / "directional_trial_inventory.json",
        directional_trial_inventory,
    )
    summary = {
        "status": "complete_research_only",
        "evaluation_fingerprint": evaluation_fingerprint,
        "source_experiment_id": provenance["experiment_id"],
        "source_experiment_fingerprint": provenance[
            "experiment_fingerprint"
        ],
        "canonical_source_sha256": provenance[
            "canonical_source_sha256"
        ],
        "canonical_source_grain": provenance["source_grain"],
        "canonical_key": prediction_join_key,
        "episode_sha256": provenance.get("episode_sha256"),
        "checkpoint_sha256": provenance.get("checkpoint_sha256"),
        "episodes": int(features["episode_id"].astype(str).nunique()),
        "canonical_rows": int(len(features)),
        "source_episodes_before_fair_cutoff": int(
            provenance["source_episodes"]
        ),
        "source_canonical_rows_before_fair_cutoff": int(
            provenance["source_canonical_rows"]
        ),
        "evaluation_start_date": (
            evaluation_start_date.date().isoformat()
        ),
        "kronos_pretraining_end_date": (
            KRONOS_PRETRAINING_END_DATE.date().isoformat()
        ),
        "fair_kronos_evaluation_cutoff_verified": True,
        "seed": int(seed),
        "label_engine": EXACT_CLOCK_LABEL_ENGINE,
        "builder_realized_columns_used": False,
        "minute_store_identity_sha256": minute_provenance[
            "minute_store_identity_sha256"
        ],
        "entry_validation_fingerprint": entry_validation_provenance[
            "entry_validation_fingerprint"
        ],
        "entry_validation_status": "verified",
        "entry_validation_eligible_rows": int(
            entry_validation_eligible.sum()
        ),
        "entry_validation_ineligible_rows": int(
            (~entry_validation_eligible).sum()
        ),
        "context_audit_fingerprint": context_audit_provenance[
            "context_audit_fingerprint"
        ],
        "context_audit_status": "verified",
        "context_audit_eligible_rows": int(
            context_audit_eligible.sum()
        ),
        "context_audit_ineligible_rows": int(
            (~context_audit_eligible).sum()
        ),
        "common_support_challenger_selection_verified": True,
        "numeric_imputation_allowed": False,
        "directional_trial_inventory_sha256": (
            directional_trial_inventory["inventory_sha256"]
        ),
        "unique_directional_trial_variants": int(
            directional_trial_inventory["unique_upstream_variant_count"]
        ),
        "directional_variant_fold_evaluations": int(
            directional_trial_inventory["variant_fold_evaluations"]
        ),
        "oos_rows": int(len(combined_oos)),
        "prediction_join_columns": [prediction_join_key],
        "prediction_grain": prediction_grain,
        "replay_prediction_grain": [
            "evaluation_fold",
            "split_role",
            prediction_join_key,
        ],
        "split_role_counts": {
            str(key): int(value)
            for key, value in combined_oos["split_role"]
            .value_counts(dropna=False)
            .items()
        },
        "feature_status_counts": {
            str(key): int(value)
            for key, value in features["feature_status"]
            .astype(str)
            .value_counts(dropna=False)
            .items()
        },
        "labels": label_summaries,
        "artifacts": {
            "oos_predictions": str(
                output_root / "oos_predictions.parquet"
            ),
            "oos_predictions_by_label": prediction_artifacts_by_label,
            "fold_metrics": str(output_root / "fold_metrics.parquet"),
            "reliability": str(output_root / "reliability.parquet"),
            "validation_leaderboard": str(
                output_root / "validation_leaderboard.parquet"
            ),
            "directional_trial_inventory": str(
                output_root / "directional_trial_inventory.json"
            ),
            "metrics": str(output_root / "metrics.json"),
            "feature_audit": str(output_root / "feature_audit.json"),
            "minute_store_provenance": str(
                output_root / "minute_store_provenance.json"
            ),
            "entry_validation_provenance": str(
                output_root / "entry_validation_provenance.json"
            ),
            "context_audit_provenance": str(
                output_root / "context_audit_provenance.json"
            ),
            "exact_clock_label_audit": str(
                output_root / "exact_clock_label_audit.json"
            ),
        },
        "live_or_order_endpoints_used": False,
        "promotion_verdict": "REJECT_UNTIL_FULL_OOS_AND_OPTION_TESTS_PASS",
    }
    write_json_atomic(output_root / "summary.json", _json_safe(summary))
    print(json.dumps(_json_safe(summary), indent=2))
    return summary


def _parse_backends(value: str) -> tuple[str, ...]:
    backends = tuple(
        dict.fromkeys(item.strip() for item in value.split(",") if item.strip())
    )
    if not backends or set(backends).difference({"logistic", "histgb"}):
        raise argparse.ArgumentTypeError(
            "backends must be logistic,histgb or a non-empty subset"
        )
    return backends


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--feature-experiment", type=Path, required=True)
    parser.add_argument("--episodes", type=Path, default=EPISODES)
    parser.add_argument(
        "--candidate-checkpoints",
        type=Path,
        help=(
            "canonical accumulated checkpoint-candidate ledger; when set, "
            "the feature experiment must contain exactly one row per "
            "checkpoint_candidate_id"
        ),
    )
    parser.add_argument(
        "--entry-validation",
        type=Path,
        default=DEFAULT_ENTRY_VALIDATION_PATH,
    )
    parser.add_argument(
        "--context-audit",
        type=Path,
        help=(
            "exact context_audit.parquet produced for this frozen feature "
            "experiment; checkpoint-grain experiments may use their "
            "manifest-hashed embedded audit"
        ),
    )
    parser.add_argument(
        "--minute-root",
        type=Path,
        help=(
            "optional relocated one-minute store; its complete identity "
            "must match experiment.json"
        ),
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--start-date",
        required=True,
        help=(
            "inclusive fair-evaluation cutoff; Kronos comparisons require "
            "2024-07-01 or later"
        ),
    )
    parser.add_argument("--minimum-move-bps", type=float, default=0.0)
    parser.add_argument(
        "--backends", type=_parse_backends, default=("logistic", "histgb")
    )
    parser.add_argument("--splits", type=int, default=5)
    parser.add_argument("--embargo-days", type=float, default=2.0)
    parser.add_argument("--min-fit-sessions", type=int, default=30)
    parser.add_argument("--min-calibration-sessions", type=int, default=10)
    # The downstream option replay preregisters a chronological half/half
    # split of every outer validation block: target-hit calibration first,
    # policy selection second.  Twenty sessions is therefore the minimum
    # production-compatible default (10 + 10).
    parser.add_argument("--min-validation-sessions", type=int, default=20)
    parser.add_argument("--min-test-sessions", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_evaluation(
        experiment_root=args.feature_experiment,
        episodes_path=args.episodes,
        candidate_checkpoints_path=args.candidate_checkpoints,
        entry_validation_path=args.entry_validation,
        context_audit_path=args.context_audit,
        minute_root=args.minute_root,
        output_root=args.output,
        minimum_move_bps=args.minimum_move_bps,
        backends=args.backends,
        n_splits=args.splits,
        embargo_days=args.embargo_days,
        min_fit_sessions=args.min_fit_sessions,
        min_calibration_sessions=args.min_calibration_sessions,
        min_validation_sessions=args.min_validation_sessions,
        min_test_sessions=args.min_test_sessions,
        seed=args.seed,
        start_date=args.start_date,
    )


if __name__ == "__main__":
    main()
