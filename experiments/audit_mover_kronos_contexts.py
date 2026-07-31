"""Build a strict, resumable post-hoc audit of frozen Kronos contexts.

This script never runs Kronos and never changes feature shards.  It verifies
the exact frozen minute-store identity, reconstructs each episode's 1m/5m
contexts, checks the legacy recorded frame hashes, and applies the stricter
reviewed exchange-bar cadence gate from
``kronos_dhan.context_cadence_audit``.

Final artifacts are one-to-one joinable on ``episode_id``.  Only
``policy_context_eligible == True`` is suitable for downstream evaluation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
from typing import Iterable

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from kronos_dhan.config import CACHE_DIR
from kronos_dhan.context_cadence_audit import (
    CONTEXT_BARS,
    audit_episode_contexts,
    build_reviewed_bar_schedule,
    legacy_context_sha256,
)
from kronos_dhan.minute_csv import (
    read_security_csv,
    resample_one_to_five,
    write_json_atomic,
)
from kronos_dhan.mover_kronos import contexts_for_decision


EPISODES = CACHE_DIR / "option_mover" / "kronos_first" / "episodes.parquet"
MINUTE_ROOT = CACHE_DIR / "option_mover" / "one_minute_csv"
MEMBERSHIP = CACHE_DIR / "fno_history" / "daily_membership.parquet"
COVERAGE_AUDIT = (
    CACHE_DIR
    / "option_mover"
    / "true_watchlists"
    / "coverage_audit.parquet"
)
OUT = CACHE_DIR / "option_mover" / "kronos_first" / "context_audits"

FEATURE_COLUMNS = (
    "episode_id",
    "security_id",
    "decision_time",
    "feature_status",
    "context_1m_sha256",
    "context_1m_status",
    "context_5m_sha256",
    "context_5m_status",
    "experiment_fingerprint",
)
MINUTE_METADATA_FILES = (
    "download_manifest.csv",
    "download_requirements.csv",
    "summary.json",
    "symbol_mapping.csv",
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_json(path: Path) -> dict:
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"invalid JSON {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"JSON file must contain an object: {path}")
    return value


def _tree_digest(items: Iterable[tuple[str, str, int]]) -> str:
    digest = hashlib.sha256()
    for relative, sha256, size in items:
        encoded = str(relative).encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)
        digest.update(int(size).to_bytes(8, "big"))
        digest.update(bytes.fromhex(str(sha256)))
    return digest.hexdigest()


def minute_store_identity(root: Path) -> dict:
    """Recompute the exact identity frozen into the feature experiment."""

    root = Path(root)
    paths = sorted(
        root.glob("security_id=*/year=*.csv.gz"),
        key=lambda path: path.relative_to(root).as_posix(),
    )
    if not paths:
        raise FileNotFoundError(f"no minute partitions found under {root}")
    items = []
    total_bytes = 0
    for path in paths:
        size = int(path.stat().st_size)
        items.append(
            (
                path.relative_to(root).as_posix(),
                _sha256_file(path),
                size,
            )
        )
        total_bytes += size
    metadata = {}
    for name in MINUTE_METADATA_FILES:
        path = root / name
        if not path.exists():
            raise FileNotFoundError(f"minute metadata is missing: {path}")
        metadata[name] = _sha256_file(path)
    return {
        "partition_count": len(paths),
        "partition_bytes": total_bytes,
        "partition_tree_sha256": _tree_digest(items),
        "metadata_sha256": metadata,
    }


def _feature_manifest_tree_identity(experiment_root: Path) -> tuple[str, int]:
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
    return _tree_digest(items), len(paths)


def load_verified_feature_context_metadata(
    experiment_root: Path,
    *,
    episodes: pd.DataFrame,
) -> tuple[pd.DataFrame, dict]:
    """Verify every feature shard and load only context provenance columns."""

    experiment_root = Path(experiment_root)
    experiment_path = experiment_root / "experiment.json"
    summary_path = experiment_root / "summary.json"
    if not experiment_path.exists() or not summary_path.exists():
        raise FileNotFoundError(
            "feature experiment must be complete before context audit: "
            "experiment.json or summary.json is missing"
        )
    experiment = _read_json(experiment_path)
    summary = _read_json(summary_path)
    fingerprint = str(experiment.get("experiment_fingerprint", ""))
    if len(fingerprint) != 64:
        raise ValueError("feature experiment fingerprint is invalid")
    if summary.get("status") != "complete":
        raise ValueError("feature experiment summary is not complete")
    if summary.get("experiment_fingerprint") != fingerprint:
        raise ValueError("feature summary fingerprint mismatch")

    manifest_paths = sorted(experiment_root.rglob("batch=*.manifest.json"))
    data_paths = sorted(experiment_root.rglob("batch=*.parquet"))
    expected_paths = sorted(
        path.with_name(
            path.name[: -len(".manifest.json")] + ".parquet"
        )
        for path in manifest_paths
    )
    if data_paths != expected_paths:
        raise ValueError("orphan feature parquet or manifest detected")

    shards = []
    for manifest_path, data_path in zip(manifest_paths, data_paths):
        manifest = _read_json(manifest_path)
        if manifest.get("experiment_fingerprint") != fingerprint:
            raise ValueError(f"mixed feature fingerprint: {manifest_path}")
        if manifest.get("parquet_sha256") != _sha256_file(data_path):
            raise ValueError(f"feature shard hash mismatch: {data_path}")
        try:
            shard = pd.read_parquet(data_path, columns=list(FEATURE_COLUMNS))
        except Exception as exc:
            raise ValueError(
                f"feature shard lacks required context columns: {data_path}: {exc}"
            ) from exc
        ids = shard["episode_id"].astype(str).tolist()
        if manifest.get("episode_ids") != ids:
            raise ValueError(f"feature shard episode order mismatch: {data_path}")
        if int(manifest.get("rows", -1)) != len(shard):
            raise ValueError(f"feature shard row count mismatch: {data_path}")
        row_fingerprints = set(
            shard["experiment_fingerprint"].dropna().astype(str)
        )
        if row_fingerprints != {fingerprint}:
            raise ValueError(f"mixed row fingerprint: {data_path}")
        shards.append(shard)
    metadata = pd.concat(shards, ignore_index=True, sort=False)
    metadata["episode_id"] = metadata["episode_id"].astype(str)
    if metadata["episode_id"].duplicated().any():
        raise ValueError("feature shards duplicate episode ids")
    canonical_ids = episodes["episode_id"].astype(str).tolist()
    if set(metadata["episode_id"]) != set(canonical_ids):
        raise ValueError(
            "feature context metadata is not one row per canonical episode"
        )
    if (
        int(summary.get("episodes_requested", -1)) != len(episodes)
        or int(summary.get("output_rows", -1)) != len(episodes)
    ):
        raise ValueError("feature summary counts differ from canonical episodes")
    order = pd.Series(
        np.arange(len(canonical_ids), dtype=int),
        index=pd.Index(canonical_ids),
    )
    metadata["__order"] = metadata["episode_id"].map(order)
    metadata = (
        metadata.sort_values("__order", kind="stable")
        .drop(columns="__order")
        .reset_index(drop=True)
    )
    manifest_tree, manifest_count = _feature_manifest_tree_identity(
        experiment_root
    )
    return metadata, {
        "experiment": experiment,
        "summary": summary,
        "experiment_path": str(experiment_path),
        "experiment_json_sha256": _sha256_file(experiment_path),
        "experiment_fingerprint": fingerprint,
        "experiment_id": str(
            experiment.get("experiment_id") or experiment_root.name
        ),
        "feature_manifest_tree_sha256": manifest_tree,
        "feature_manifest_count": manifest_count,
    }


def _write_parquet_atomic(frame: pd.DataFrame, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    frame.to_parquet(temporary, index=False)
    os.replace(temporary, path)


def _shard_paths(root: Path, security_id: int) -> tuple[Path, Path]:
    folder = Path(root) / "shards"
    stem = f"security_id={int(security_id)}"
    return folder / f"{stem}.parquet", folder / f"{stem}.manifest.json"


def _completed_shard(
    data_path: Path,
    manifest_path: Path,
    *,
    audit_fingerprint: str,
    expected_ids: list[str],
) -> bool:
    if not data_path.exists() or not manifest_path.exists():
        return False
    try:
        manifest = _read_json(manifest_path)
        if (
            manifest.get("audit_fingerprint") != audit_fingerprint
            or manifest.get("episode_ids") != expected_ids
            or manifest.get("parquet_sha256") != _sha256_file(data_path)
        ):
            return False
        stored = pd.read_parquet(data_path, columns=["episode_id"])
        return stored["episode_id"].astype(str).tolist() == expected_ids
    except Exception:
        return False


def _write_audit_shard(
    frame: pd.DataFrame,
    data_path: Path,
    manifest_path: Path,
    *,
    audit_fingerprint: str,
    security_id: int,
    episode_ids: list[str],
) -> None:
    _write_parquet_atomic(frame, data_path)
    write_json_atomic(
        manifest_path,
        {
            "audit_fingerprint": audit_fingerprint,
            "security_id": int(security_id),
            "episode_ids": episode_ids,
            "rows": int(len(frame)),
            "parquet_sha256": _sha256_file(data_path),
        },
    )


def _verify_reconstruction_sources(
    feature_provenance: dict,
    *,
    minute_root: Path,
) -> dict:
    experiment = feature_provenance["experiment"]
    expected_minute_identity = experiment.get("minute_store_identity")
    if not isinstance(expected_minute_identity, dict):
        raise ValueError("feature experiment lacks minute-store identity")
    print("verifying frozen minute partition tree...", flush=True)
    actual_minute_identity = minute_store_identity(minute_root)
    if actual_minute_identity != expected_minute_identity:
        raise ValueError(
            "current minute store differs from the frozen feature experiment"
        )
    source_checks = {}
    for key, relative in (
        ("mover_kronos_sha256", Path("kronos_dhan") / "mover_kronos.py"),
        ("minute_csv_sha256", Path("kronos_dhan") / "minute_csv.py"),
    ):
        expected = str(experiment.get(key, ""))
        actual = _sha256_file(ROOT / relative)
        source_checks[key] = {
            "expected": expected,
            "actual": actual,
            "matches": expected == actual,
        }
        if expected != actual:
            raise ValueError(
                f"context reconstruction source changed since feature run: {relative}"
            )
    return {
        "minute_store_identity": actual_minute_identity,
        "source_checks": source_checks,
    }


def _verify_legacy_hash_runtime(
    merged: pd.DataFrame,
    *,
    minute_root: Path,
) -> dict:
    """Fail early when pandas cannot reproduce the builder's legacy hash."""

    ready = merged[
        merged["context_1m_status"].astype(str).eq("ready")
        & merged["context_5m_status"].astype(str).eq("ready")
    ]
    if ready.empty:
        raise ValueError("feature experiment contains no ready context reference")
    reference = ready.iloc[0]
    security_id = int(reference["security_id"])
    one = read_security_csv(minute_root, security_id)
    five = resample_one_to_five(one)
    contexts = contexts_for_decision(
        one,
        five,
        pd.Timestamp(reference["decision_time"]),
    )
    checks = {}
    for timeframe in ("1m", "5m"):
        actual = legacy_context_sha256(contexts[timeframe])
        recorded = str(reference[f"context_{timeframe}_sha256"])
        checks[timeframe] = {
            "actual": actual,
            "recorded": recorded,
            "matches": actual == recorded,
        }
    if not all(value["matches"] for value in checks.values()):
        raise RuntimeError(
            "this pandas runtime cannot reproduce the feature builder's "
            "legacy context hashes. Run the audit with the same environment "
            f"as the feature builder; current pandas={pd.__version__}"
        )
    return {
        "status": "pass",
        "pandas": pd.__version__,
        "reference_episode_id": str(reference["episode_id"]),
        "checks": checks,
    }


def _audit_specification(
    *,
    feature_provenance: dict,
    episodes_path: Path,
    membership_path: Path,
    coverage_path: Path,
    minute_verification: dict,
    schedule_fingerprint: str,
) -> tuple[dict, str]:
    module_path = ROOT / "kronos_dhan" / "context_cadence_audit.py"
    specification = {
        "schema": 1,
        "purpose": "post_hoc_strict_kronos_context_cadence",
        "source_feature_experiment_id": feature_provenance["experiment_id"],
        "source_feature_experiment_fingerprint": feature_provenance[
            "experiment_fingerprint"
        ],
        "source_feature_experiment_json_sha256": feature_provenance[
            "experiment_json_sha256"
        ],
        "source_feature_manifest_tree_sha256": feature_provenance[
            "feature_manifest_tree_sha256"
        ],
        "episodes_path": str(Path(episodes_path)),
        "episodes_sha256": _sha256_file(episodes_path),
        "membership_path": str(Path(membership_path)),
        "membership_sha256": _sha256_file(membership_path),
        "coverage_audit_path": str(Path(coverage_path)),
        "coverage_audit_sha256": _sha256_file(coverage_path),
        "minute_store_identity": minute_verification["minute_store_identity"],
        "context_bars": CONTEXT_BARS,
        "reviewed_schedule_sha256": schedule_fingerprint,
        "session_clock_policy": (
            "standard grid only for all-five-checkpoint sessions or weekdays "
            "with >=4 accepted checkpoints; all partial special sessions "
            "fail closed as unverifiable"
        ),
        "recorded_frame_hash_required": True,
        "join_key": ["episode_id"],
        "eligibility_column": "policy_context_eligible",
        "module_sha256": _sha256_file(module_path),
        "script_sha256": _sha256_file(Path(__file__).resolve()),
        "reconstruction_sources": minute_verification["source_checks"],
        "runtime": {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
    }
    encoded = json.dumps(
        specification,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return specification, hashlib.sha256(encoded).hexdigest()


def run(
    *,
    feature_experiment: Path,
    episodes_path: Path = EPISODES,
    minute_root: Path = MINUTE_ROOT,
    membership_path: Path = MEMBERSHIP,
    coverage_path: Path = COVERAGE_AUDIT,
    output_root: Path = OUT,
) -> dict:
    """Build the complete evaluator-joinable context audit."""

    for path in (
        episodes_path,
        membership_path,
        coverage_path,
    ):
        if not Path(path).exists():
            raise FileNotFoundError(path)
    episodes = pd.read_parquet(episodes_path)
    required_episode_columns = {
        "episode_id",
        "security_id",
        "decision_time",
    }
    missing = required_episode_columns.difference(episodes.columns)
    if missing:
        raise ValueError(
            f"episode ledger missing columns: {sorted(missing)}"
        )
    episodes = episodes.copy().reset_index(drop=True)
    episodes["episode_id"] = episodes["episode_id"].astype(str)
    if episodes["episode_id"].duplicated().any():
        raise ValueError("episode ledger duplicates episode_id")
    if pd.to_numeric(episodes["security_id"], errors="coerce").isna().any():
        raise ValueError("episode ledger contains invalid security_id")
    if pd.to_datetime(episodes["decision_time"], errors="coerce").isna().any():
        raise ValueError("episode ledger contains invalid decision_time")

    feature_metadata, feature_provenance = (
        load_verified_feature_context_metadata(
            feature_experiment,
            episodes=episodes,
        )
    )
    merged = episodes.loc[
        :, ["episode_id", "security_id", "decision_time"]
    ].merge(
        feature_metadata,
        on="episode_id",
        how="left",
        validate="one_to_one",
        suffixes=("_episode", "_feature"),
    )
    security_episode = pd.to_numeric(
        merged["security_id_episode"], errors="coerce"
    )
    security_feature = pd.to_numeric(
        merged["security_id_feature"], errors="coerce"
    )
    if not np.allclose(
        security_episode.to_numpy(dtype=float),
        security_feature.to_numpy(dtype=float),
        equal_nan=False,
    ):
        raise ValueError("feature security_id differs from episode ledger")
    decision_episode = pd.to_datetime(merged["decision_time_episode"])
    decision_feature = pd.to_datetime(merged["decision_time_feature"])
    if not decision_episode.equals(decision_feature):
        raise ValueError("feature decision_time differs from episode ledger")
    merged["security_id"] = security_episode.astype(int)
    merged["decision_time"] = decision_episode

    membership = pd.read_parquet(
        membership_path, columns=["date"]
    )
    coverage = pd.read_parquet(
        coverage_path, columns=["date", "checkpoint", "accepted"]
    )
    schedule = build_reviewed_bar_schedule(membership, coverage)
    minute_verification = _verify_reconstruction_sources(
        feature_provenance,
        minute_root=minute_root,
    )
    legacy_runtime = _verify_legacy_hash_runtime(
        merged,
        minute_root=minute_root,
    )
    specification, audit_fingerprint = _audit_specification(
        feature_provenance=feature_provenance,
        episodes_path=episodes_path,
        membership_path=membership_path,
        coverage_path=coverage_path,
        minute_verification=minute_verification,
        schedule_fingerprint=schedule.fingerprint,
    )
    audit_id = (
        f"{feature_provenance['experiment_id']}"
        f"-context-{audit_fingerprint[:12]}"
    )
    root = Path(output_root) / audit_id
    root.mkdir(parents=True, exist_ok=True)
    write_json_atomic(
        root / "audit.json",
        {
            **specification,
            "audit_id": audit_id,
            "audit_fingerprint": audit_fingerprint,
            "legacy_hash_runtime_verification": legacy_runtime,
        },
    )
    schedule_path = root / "session_schedule.parquet"
    _write_parquet_atomic(schedule.table, schedule_path)

    groups = list(merged.groupby("security_id", sort=True))
    for number, (security_id, records) in enumerate(groups, start=1):
        security_id = int(security_id)
        expected_ids = records["episode_id"].astype(str).tolist()
        data_path, manifest_path = _shard_paths(root, security_id)
        if _completed_shard(
            data_path,
            manifest_path,
            audit_fingerprint=audit_fingerprint,
            expected_ids=expected_ids,
        ):
            print(
                f"{number}/{len(groups)} security={security_id} "
                f"cache rows={len(records)}",
                flush=True,
            )
            continue
        one = read_security_csv(minute_root, security_id)
        five = resample_one_to_five(one)
        rows = []
        for record in records.itertuples(index=False):
            decision_time = pd.Timestamp(record.decision_time)
            contexts = contexts_for_decision(
                one,
                five,
                decision_time,
            )
            metadata = record._asdict()
            row = audit_episode_contexts(
                contexts,
                episode_id=str(record.episode_id),
                security_id=security_id,
                decision_time=decision_time,
                schedule=schedule,
                feature_metadata=metadata,
                required_bars=CONTEXT_BARS,
                require_recorded_hash_match=True,
            )
            row.update(
                {
                    "context_audit_fingerprint": audit_fingerprint,
                    "source_feature_experiment_fingerprint": (
                        feature_provenance["experiment_fingerprint"]
                    ),
                    "source_feature_manifest_tree_sha256": (
                        feature_provenance[
                            "feature_manifest_tree_sha256"
                        ]
                    ),
                }
            )
            rows.append(row)
        shard = pd.DataFrame(rows)
        _write_audit_shard(
            shard,
            data_path,
            manifest_path,
            audit_fingerprint=audit_fingerprint,
            security_id=security_id,
            episode_ids=expected_ids,
        )
        print(
            f"{number}/{len(groups)} security={security_id} "
            f"rows={len(shard)} pass="
            f"{int(shard['policy_context_eligible'].sum())}",
            flush=True,
        )

    shard_paths = sorted((root / "shards").glob("security_id=*.parquet"))
    if len(shard_paths) != len(groups):
        raise ValueError("context audit shard count is incomplete")
    audit = pd.concat(
        (pd.read_parquet(path) for path in shard_paths),
        ignore_index=True,
        sort=False,
    )
    if audit["episode_id"].astype(str).duplicated().any():
        raise ValueError("context audit duplicates episode_id")
    canonical_ids = episodes["episode_id"].astype(str).tolist()
    if set(audit["episode_id"].astype(str)) != set(canonical_ids):
        raise ValueError("context audit does not cover every episode")
    order = pd.Series(
        np.arange(len(canonical_ids), dtype=int),
        index=pd.Index(canonical_ids),
    )
    audit["__order"] = audit["episode_id"].astype(str).map(order)
    audit = (
        audit.sort_values("__order", kind="stable")
        .drop(columns="__order")
        .reset_index(drop=True)
    )
    audit_path = root / "context_audit.parquet"
    _write_parquet_atomic(audit, audit_path)
    status_counts = {
        str(key): int(value)
        for key, value in audit["context_audit_status"]
        .value_counts(dropna=False)
        .items()
    }
    summary = {
        "status": "complete",
        "audit_id": audit_id,
        "audit_fingerprint": audit_fingerprint,
        "source_feature_experiment_id": feature_provenance[
            "experiment_id"
        ],
        "source_feature_experiment_fingerprint": feature_provenance[
            "experiment_fingerprint"
        ],
        "source_feature_manifest_tree_sha256": feature_provenance[
            "feature_manifest_tree_sha256"
        ],
        "episodes": int(len(audit)),
        "security_ids": int(audit["security_id"].nunique()),
        "join_key": ["episode_id"],
        "eligibility_column": "policy_context_eligible",
        "eligible_episodes": int(audit["policy_context_eligible"].sum()),
        "status_counts": status_counts,
        "unsupported_session_dates": (
            schedule.unsupported_sessions.strftime("%Y-%m-%d").tolist()
        ),
        "reviewed_schedule_sha256": schedule.fingerprint,
        "legacy_hash_runtime_verification": legacy_runtime,
        "artifacts": {
            "context_audit": str(audit_path),
            "context_audit_sha256": _sha256_file(audit_path),
            "session_schedule": str(schedule_path),
            "session_schedule_sha256": _sha256_file(schedule_path),
            "audit_specification": str(root / "audit.json"),
            "audit_specification_sha256": _sha256_file(root / "audit.json"),
        },
        "live_or_order_endpoints_used": False,
        "forecasts_rerun": False,
        "promotion_verdict": "REJECT_UNTIL_JOINED_TO_FROZEN_OOS_EVALUATION",
    }
    write_json_atomic(root / "summary.json", summary)
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--feature-experiment", type=Path, required=True)
    parser.add_argument("--episodes", type=Path, default=EPISODES)
    parser.add_argument("--minute-root", type=Path, default=MINUTE_ROOT)
    parser.add_argument("--membership", type=Path, default=MEMBERSHIP)
    parser.add_argument("--coverage-audit", type=Path, default=COVERAGE_AUDIT)
    parser.add_argument("--output-root", type=Path, default=OUT)
    args = parser.parse_args()
    run(
        feature_experiment=args.feature_experiment,
        episodes_path=args.episodes,
        minute_root=args.minute_root,
        membership_path=args.membership,
        coverage_path=args.coverage_audit,
        output_root=args.output_root,
    )


if __name__ == "__main__":
    main()

