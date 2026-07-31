"""Resume full historical option acquisition from one frozen plan manifest.

This is intentionally separate from the planner.  It never reconstructs the
79,380 setup decisions and therefore cannot drift from, or repeatedly spend an
hour rebuilding, the reviewed zero-network plan.  A SQLite cursor records only
the contiguous finalized prefix.  Each historical label remains immutable and
is checksum-verified on restart; a terminal pass re-verifies every label and
its bound raw archive before producing the full dataset.

Only ``DhanClient.rolling_option_history`` is exposed through the source
adapter.  No order, position, live quote, or funds method is reachable here.
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import sys
import traceback
from typing import Any, Iterable, Mapping, TextIO
from uuid import uuid4

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from experiments.build_mover_option_labels import (
    DEFAULT_EVENTS,
    OUT,
    PROCESSING_ORDER,
    UNDERLYING_ROOT,
)
from experiments.freeze_mover_option_plan import verify_frozen_plan
from experiments.supervise_mover_option_history import (
    validate_reviewed_smokes,
)
from kronos_dhan.config import load_config
from kronos_dhan.dhan_client import DhanClient
from kronos_dhan.historical_option_dataset import (
    ARCHIVE_MATURITY_CALENDAR_DAYS,
    COST_MODEL_POLICY,
    LABEL_ENGINE_VERSION,
    HistoricalOptionEpisodePlan,
    ImmutableEpisodeLabelStore,
    ImmutableOptionArchive,
    PREREGISTERED_MONEYNESS_VARIANTS,
    acquire_and_label_historical_option,
    json_safe_row,
)
from kronos_dhan.minute_csv import read_security_csv, write_json_atomic
from kronos_dhan.option_counterfactual import OptionLabelCandidate


SUPERVISOR_VERSION = "frozen_plan_historical_option_supervisor_v1"
ACQUISITION_ORDER = (
    "stable_manifest_partition_recent_request_tail_v1"
)
FROZEN_REQUEST_BUDGET = 5_000
DEFAULT_DAILY_RESERVATION_CAP = 90_000
PROGRESS_COMMIT_INTERVAL = 25
PLAN_NESTED_COLUMNS = {
    "candidate",
    "contract_metadata",
    "label_config",
    "cost_model",
}


class Tee:
    def __init__(self, *streams: TextIO):
        self.streams = streams

    def write(self, value: str) -> int:
        for stream in self.streams:
            stream.write(value)
            stream.flush()
        return len(value)

    def flush(self) -> None:
        for stream in self.streams:
            stream.flush()


class HistoricalDhanSource:
    """Narrow adapter exposing only the expired rolling-option endpoint."""

    def __init__(self, client_id: str, access_token: str):
        self._client = DhanClient(client_id, access_token)

    def rolling_option_history(self, *args, **kwargs):
        return self._client.rolling_option_history(*args, **kwargs)


@contextmanager
def _exclusive_process_lock(path: Path):
    """Hold an OS-released single-supervisor lock for one frozen plan."""

    import msvcrt

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("a+b")
    try:
        handle.seek(0, os.SEEK_END)
        if handle.tell() == 0:
            handle.write(b"0")
            handle.flush()
            os.fsync(handle.fileno())
        handle.seek(0)
        try:
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            raise RuntimeError(
                f"another frozen-plan supervisor holds {path}"
            ) from exc
        try:
            yield
        finally:
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
    finally:
        handle.close()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_exclusive_json(path: Path, payload: Mapping[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(dict(payload), handle, indent=2, sort_keys=True, default=str)
        handle.write("\n")


def _missing_scalar(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, (str, bytes, Mapping, list, tuple)):
        return False
    result = pd.isna(value)
    return bool(result) if isinstance(result, (bool, np.bool_)) else False


def _nested_mapping(value: Any, field: str) -> dict[str, Any]:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"frozen plan field {field!r} is not valid JSON"
            ) from exc
    if not isinstance(value, Mapping):
        raise ValueError(f"frozen plan field {field!r} must be a mapping")
    return {
        str(key): item
        for key, item in value.items()
        if not _missing_scalar(item)
    }


def rehydrate_plan(row: Mapping[str, Any]) -> HistoricalOptionEpisodePlan:
    """Recreate a frozen plan object without invoking any planning logic."""

    if str(row.get("archive_status")) != "planned":
        raise ValueError("only planned rows can be rehydrated")
    candidate_payload = _nested_mapping(row.get("candidate"), "candidate")
    raw_signal_complete = candidate_payload.get("signal_complete_time")
    raw_stop = candidate_payload.get("structure_stop")
    raw_direction = candidate_payload.get("declared_direction")
    candidate = OptionLabelCandidate(
        candidate_id=str(candidate_payload["candidate_id"]),
        symbol=str(candidate_payload["symbol"]),
        signal_time=pd.Timestamp(candidate_payload["signal_time"]),
        signal_complete_time=(
            None
            if _missing_scalar(raw_signal_complete)
            else pd.Timestamp(raw_signal_complete)
        ),
        thesis_side=str(candidate_payload["thesis_side"]),
        setup=str(candidate_payload["setup"]),
        structure_stop=(
            None if _missing_scalar(raw_stop) else float(raw_stop)
        ),
        declared_direction=(
            None
            if _missing_scalar(raw_direction)
            else str(raw_direction)
        ),
        features=_nested_mapping(
            candidate_payload.get("features", {}),
            "candidate.features",
        ),
    )
    raw_source_direction = row.get("source_event_direction")
    raw_episode_id = row.get("episode_id", "")
    plan = HistoricalOptionEpisodePlan(
        candidate=candidate,
        security_id=int(row["security_id"]),
        underlying_entry_time=pd.Timestamp(row["underlying_entry_time"]),
        underlying_entry_open=float(row["underlying_entry_open"]),
        prior_underlying_time=pd.Timestamp(row["prior_underlying_time"]),
        prior_underlying_close=float(row["prior_underlying_close"]),
        request_start=pd.Timestamp(row["request_start"]).date(),
        request_end_exclusive=pd.Timestamp(
            row["request_end_exclusive"]
        ).date(),
        contract_metadata=_nested_mapping(
            row.get("contract_metadata"),
            "contract_metadata",
        ),
        source_event_direction=(
            None
            if _missing_scalar(raw_source_direction)
            else str(raw_source_direction)
        ),
        underlying_path_fingerprint=str(
            row["underlying_path_fingerprint"]
        ),
        input_fingerprint=str(row["input_fingerprint"]),
        moneyness_variant=str(row["moneyness_variant"]),
        episode_id=(
            "" if _missing_scalar(raw_episode_id) else str(raw_episode_id)
        ),
        label_engine_version=str(row["label_engine_version"]),
        label_config=_nested_mapping(
            row.get("label_config", {}),
            "label_config",
        ),
        cost_model=_nested_mapping(
            row.get("cost_model", {}),
            "cost_model",
        ),
    )
    setup_id = str(row["setup_candidate_id"])
    expected_candidate_id = (
        f"{setup_id}|moneyness={plan.moneyness_variant.lower()}"
    )
    checks = {
        "candidate_id": plan.candidate.candidate_id
        == str(row["candidate_id"])
        == expected_candidate_id,
        "option_type": plan.option_type
        == str(row["option_type"]).upper(),
        "entry_offset": plan.entry_offset == int(row["entry_offset"]),
        "request_crosses_front_expiry": (
            plan.request_crosses_front_expiry
            == bool(row["request_crosses_front_expiry"])
        ),
        "engine": plan.label_engine_version == LABEL_ENGINE_VERSION,
        "cost_policy": str(row["cost_model_policy"]) == COST_MODEL_POLICY,
        "fingerprint": plan.input_fingerprint
        == str(row["input_fingerprint"]),
    }
    if not all(checks.values()):
        raise ValueError(
            f"frozen plan row failed redundant checks: {checks}"
        )
    return plan


def _plan_manifest_path(freeze: Mapping[str, Any]) -> Path:
    return Path(freeze["artifacts"]["plan_manifest"]["path"]).resolve()


def _load_plan_frame(freeze: Mapping[str, Any]) -> pd.DataFrame:
    path = _plan_manifest_path(freeze)
    frame = pd.read_parquet(path)
    expected_rows = int(freeze["manifest_audit"]["rows"])
    if len(frame) != expected_rows:
        raise ValueError("frozen plan row count changed after verification")
    planned = frame["archive_status"].astype(str).eq("planned")
    request_end = pd.to_datetime(
        frame["request_end_exclusive"],
        errors="coerce",
    )
    if request_end[planned].isna().any():
        raise ValueError(
            "planned frozen rows contain invalid request_end_exclusive"
        )
    latest_request_end = request_end[planned].max()
    if pd.isna(latest_request_end):
        raise ValueError("frozen plan has no planned option requests")
    # The archive rejects a request while its last requested session is less
    # than ARCHIVE_MATURITY_CALENDAR_DAYS old.  Stable-partition only the
    # newest (maturity - 1) request-end dates to the tail.  This does not
    # loosen the archive-age check or alter any plan row; it prevents a single
    # immature row inside an early security block from starving all older,
    # already-mature work behind it.
    recent_tail_cutoff = latest_request_end - pd.Timedelta(
        days=ARCHIVE_MATURITY_CALENDAR_DAYS - 1
    )
    deferred = planned & request_end.gt(recent_tail_cutoff)
    original_ids = frame["candidate_id"].astype(str).tolist()
    frame = pd.concat(
        [frame.loc[~deferred], frame.loc[deferred]],
        axis=0,
    ).reset_index(drop=True)
    if (
        len(frame) != expected_rows
        or frame["candidate_id"].astype(str).nunique() != expected_rows
        or set(frame["candidate_id"].astype(str)) != set(original_ids)
    ):
        raise AssertionError("acquisition order changed frozen plan identity")
    frame.attrs["acquisition_order_audit"] = {
        "version": ACQUISITION_ORDER,
        "archive_maturity_calendar_days": (
            ARCHIVE_MATURITY_CALENDAR_DAYS
        ),
        "latest_request_end_exclusive": (
            pd.Timestamp(latest_request_end).date().isoformat()
        ),
        "recent_tail_cutoff_exclusive": (
            pd.Timestamp(recent_tail_cutoff).date().isoformat()
        ),
        "deferred_recent_rows": int(deferred.sum()),
        "nondeferred_rows": int((~deferred).sum()),
        "identity_set_preserved": True,
        "archive_maturity_gate_unchanged": True,
    }
    return frame


def _smoke_manifest_rows(summary_path: Path) -> pd.DataFrame:
    manifest = Path(summary_path).parent / "manifest.parquet"
    if not manifest.is_file():
        raise FileNotFoundError(
            f"reviewed smoke manifest is missing: {manifest}"
        )
    return pd.read_parquet(manifest)


def validate_smokes_against_frozen_plan(
    *,
    freeze: Mapping[str, Any],
    selected_smoke_cases_path: Path,
    smoke_summary_paths: Iterable[Path],
    plan_frame: pd.DataFrame,
) -> dict[str, Any]:
    summary_paths = [Path(path).resolve() for path in smoke_summary_paths]
    summaries = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in summary_paths
    ]
    identity = validate_reviewed_smokes(summaries)
    selection_path = Path(selected_smoke_cases_path).resolve()
    selected = json.loads(selection_path.read_text(encoding="utf-8"))
    frozen_manifest_hash = freeze["artifacts"]["plan_manifest"]["sha256"]
    checks = {
        "selection_binds_frozen_manifest": (
            selected.get("plan_manifest_sha256")
            == frozen_manifest_hash
        ),
        "selection_is_exact_call_put_roll_policy": (
            selected.get("status") == "selected"
            and int(selected.get("maximum_network_requests_per_case", -1))
            == 28
        ),
    }
    cases = selected.get("cases", [])
    selected_ids = {
        str(case.get("setup_candidate_id"))
        for case in cases
        if case.get("setup_candidate_id")
    }
    summary_ids = {
        str(summary.get("selection_setup_candidate_id"))
        for summary in summaries
        if summary.get("selection_setup_candidate_id")
    }
    checks["reviewed_summaries_are_exact_selected_cases"] = (
        selected_ids == summary_ids and len(selected_ids) in {2, 3}
    )

    frozen_subset = plan_frame[
        plan_frame["setup_candidate_id"].astype(str).isin(selected_ids)
    ].copy()
    frozen_identity = set(
        zip(
            frozen_subset["candidate_id"].astype(str),
            frozen_subset["input_fingerprint"].astype(str),
        )
    )
    acquired_identity: set[tuple[str, str]] = set()
    for path in summary_paths:
        smoke = _smoke_manifest_rows(path)
        if {
            "candidate_id",
            "input_fingerprint",
        }.difference(smoke.columns):
            raise ValueError(
                f"reviewed smoke lacks frozen identity columns: {path}"
            )
        acquired_identity.update(
            zip(
                smoke["candidate_id"].astype(str),
                smoke["input_fingerprint"].astype(str),
            )
        )
    checks["smoke_fingerprints_match_frozen_plan_exactly"] = (
        acquired_identity == frozen_identity
    )
    if not all(checks.values()):
        raise ValueError(
            f"reviewed smoke/frozen-plan binding failed: {checks}"
        )
    return {
        "checks": checks,
        "smoke_identity": identity,
        "selected_smoke_cases_path": str(selection_path),
        "selected_smoke_cases_sha256": _sha256(selection_path),
        "reviewed_smoke_summary_paths": list(map(str, summary_paths)),
        "selected_setup_candidate_ids": sorted(selected_ids),
    }


def _open_progress(
    path: Path,
    *,
    freeze_id: str,
    plan_manifest_sha256: str,
    total_rows: int,
) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA synchronous=FULL")
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS metadata (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS finalized (
            work_index INTEGER PRIMARY KEY,
            candidate_id TEXT NOT NULL,
            input_fingerprint TEXT NOT NULL,
            completion_kind TEXT NOT NULL,
            archive_status TEXT NOT NULL,
            label_path TEXT,
            label_sha256 TEXT,
            finalized_at TEXT NOT NULL
        )
        """
    )
    expected = {
        "supervisor_version": SUPERVISOR_VERSION,
        "freeze_id": freeze_id,
        "plan_manifest_sha256": plan_manifest_sha256,
        "total_rows": str(int(total_rows)),
    }
    existing = dict(
        connection.execute("SELECT key, value FROM metadata").fetchall()
    )
    if existing and existing != expected:
        connection.close()
        raise ValueError(
            f"resume progress identity drift: {existing} != {expected}"
        )
    if not existing:
        connection.executemany(
            "INSERT INTO metadata(key, value) VALUES (?, ?)",
            list(expected.items()),
        )
        connection.commit()
    return connection


def _verify_progress_prefix(
    connection: sqlite3.Connection,
    plan_frame: pd.DataFrame,
) -> int:
    records = connection.execute(
        """
        SELECT work_index, candidate_id, input_fingerprint,
               completion_kind, label_path, label_sha256
        FROM finalized ORDER BY work_index
        """
    ).fetchall()
    if [row[0] for row in records] != list(range(len(records))):
        raise ValueError("resume progress is not one contiguous prefix")
    candidate_ids = plan_frame["candidate_id"].astype(str).to_numpy()
    fingerprints = plan_frame["input_fingerprint"].astype(str).to_numpy()
    for (
        work_index,
        candidate_id,
        fingerprint,
        completion_kind,
        label_path,
        label_sha256,
    ) in records:
        if (
            candidate_id != candidate_ids[work_index]
            or fingerprint != fingerprints[work_index]
        ):
            raise ValueError(
                f"resume row {work_index} differs from frozen plan"
            )
        if completion_kind == "immutable_label":
            path = Path(label_path)
            if (
                not path.is_file()
                or not label_sha256
                or _sha256(path) != label_sha256
            ):
                raise ValueError(
                    f"immutable label changed after progress row {work_index}"
                )
        elif completion_kind != "manifest_diagnostic":
            raise ValueError(
                f"unknown progress completion kind {completion_kind!r}"
            )
    return len(records)


def _record_finalized(
    connection: sqlite3.Connection,
    *,
    work_index: int,
    candidate_id: str,
    input_fingerprint: str,
    archive_status: str,
    label_path: Path | None,
) -> None:
    completion_kind = (
        "immutable_label" if label_path is not None else "manifest_diagnostic"
    )
    label_sha256 = _sha256(label_path) if label_path is not None else None
    connection.execute(
        """
        INSERT INTO finalized(
            work_index, candidate_id, input_fingerprint, completion_kind,
            archive_status, label_path, label_sha256, finalized_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            int(work_index),
            str(candidate_id),
            str(input_fingerprint),
            completion_kind,
            str(archive_status),
            str(label_path) if label_path is not None else None,
            label_sha256,
            datetime.now().astimezone().isoformat(),
        ),
    )


def _underlying_slice(
    plan: HistoricalOptionEpisodePlan,
    cache: OrderedDict[int, pd.DataFrame],
) -> pd.DataFrame:
    security_id = int(plan.security_id)
    if security_id not in cache:
        cache[security_id] = read_security_csv(
            UNDERLYING_ROOT,
            security_id,
        )
        while len(cache) > 2:
            cache.popitem(last=False)
    else:
        cache.move_to_end(security_id)
    full = cache[security_id]
    start = pd.Timestamp(plan.request_start)
    end = pd.Timestamp(plan.request_end_exclusive)
    return full.loc[(full.index >= start) & (full.index < end)]


def _process_one_batch(
    *,
    plan_frame: pd.DataFrame,
    start_index: int,
    progress: sqlite3.Connection,
    source: HistoricalDhanSource,
    labels: ImmutableEpisodeLabelStore,
    underlying_cache: OrderedDict[int, pd.DataFrame],
) -> dict[str, Any]:
    archive = ImmutableOptionArchive(
        OUT,
        max_network_requests=FROZEN_REQUEST_BUDGET,
    )
    index = int(start_index)
    acquired = 0
    resumed = 0
    diagnostics = 0
    pause_status: str | None = None
    pause_reason: str | None = None
    pending_since_commit = 0

    while index < len(plan_frame):
        row = plan_frame.iloc[index].to_dict()
        candidate_id = str(row["candidate_id"])
        fingerprint = str(row["input_fingerprint"])
        plan_status = str(row["archive_status"])
        if plan_status != "planned":
            _record_finalized(
                progress,
                work_index=index,
                candidate_id=candidate_id,
                input_fingerprint=fingerprint,
                archive_status=plan_status,
                label_path=None,
            )
            diagnostics += 1
            index += 1
            pending_since_commit += 1
        else:
            plan = rehydrate_plan(row)
            prior = labels.load(plan)
            if prior is not None:
                label_path = labels.path_for(plan)
                _record_finalized(
                    progress,
                    work_index=index,
                    candidate_id=candidate_id,
                    input_fingerprint=fingerprint,
                    archive_status=str(prior["archive_status"]),
                    label_path=label_path,
                )
                resumed += 1
                index += 1
                pending_since_commit += 1
            else:
                underlying = _underlying_slice(plan, underlying_cache)
                result = acquire_and_label_historical_option(
                    plan,
                    underlying_1m=underlying,
                    source=source,
                    archive=archive,
                )
                archive_status = str(result["archive_status"])
                if (
                    archive_status != "retryable_unavailable"
                    and not archive_status.startswith("paused_")
                ):
                    label_path = labels.path_for(plan)
                    result["immutable_label_path"] = str(label_path)
                    labels.save(plan, result)
                    _record_finalized(
                        progress,
                        work_index=index,
                        candidate_id=candidate_id,
                        input_fingerprint=fingerprint,
                        archive_status=archive_status,
                        label_path=label_path,
                    )
                    acquired += 1
                    index += 1
                    pending_since_commit += 1
                else:
                    pause_status = archive_status
                    pause_reason = str(result.get("unavailable_reason", ""))
                    progress.commit()
                    break
        if pending_since_commit >= PROGRESS_COMMIT_INTERVAL:
            progress.commit()
            pending_since_commit = 0
        if index % 250 == 0 or index == len(plan_frame):
            print(
                f"frozen-progress {index}/{len(plan_frame)} "
                f"network={archive.network_requests}",
                flush=True,
            )
    progress.commit()
    status = (
        "complete"
        if index == len(plan_frame)
        else pause_status or "stopped_incomplete"
    )
    return {
        "status": status,
        "start_index": int(start_index),
        "next_index": int(index),
        "rows_finalized_this_batch": int(index - start_index),
        "labels_acquired_this_batch": int(acquired),
        "labels_resumed_this_batch": int(resumed),
        "diagnostic_rows_finalized_this_batch": int(diagnostics),
        "network_requests_made": int(archive.network_requests),
        "pause_reason": pause_reason,
    }


def _reserved_today(log_root: Path, local_day: str) -> int:
    reserved = 0
    for path in log_root.glob("reservation_*.json"):
        try:
            row = json.loads(path.read_text(encoding="utf-8"))
            if row.get("local_date") == local_day:
                reserved += int(
                    row.get(
                        "network_request_budget",
                        FROZEN_REQUEST_BUDGET,
                    )
                )
        except Exception:
            reserved += FROZEN_REQUEST_BUDGET
    return reserved


def _final_rows_and_audit(
    *,
    plan_frame: pd.DataFrame,
    labels: ImmutableEpisodeLabelStore,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    deep_verified_labels = 0
    for index in range(len(plan_frame)):
        source_row = plan_frame.iloc[index].to_dict()
        if str(source_row["archive_status"]) != "planned":
            diagnostic = {
                key: value
                for key, value in source_row.items()
                if key not in PLAN_NESTED_COLUMNS
                and not _missing_scalar(value)
            }
            rows.append(json_safe_row(diagnostic))
        else:
            plan = rehydrate_plan(source_row)
            label = labels.load(plan)
            if label is None:
                raise ValueError(
                    "terminal progress lacks immutable label for "
                    f"work index {index}"
                )
            rows.append(json_safe_row(label))
            deep_verified_labels += 1
        if (index + 1) % 2_000 == 0 or index + 1 == len(plan_frame):
            print(
                f"terminal-integrity {index + 1}/{len(plan_frame)}",
                flush=True,
            )
    audit = {
        "rows": int(len(rows)),
        "deep_verified_immutable_labels": int(deep_verified_labels),
        "diagnostic_rows": int(len(rows) - deep_verified_labels),
        "all_plan_rows_accounted_for": len(rows) == len(plan_frame),
        "raw_archive_hashes_reverified_via_label_store": True,
    }
    return rows, audit


def _write_final_dataset(
    *,
    freeze: Mapping[str, Any],
    plan_frame: pd.DataFrame,
    labels: ImmutableEpisodeLabelStore,
    final_root: Path,
) -> dict[str, Any]:
    summary_path = final_root / "summary.json"
    if summary_path.is_file():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        parquet = Path(summary["manifest_parquet"])
        csv = Path(summary["manifest_csv"])
        if (
            summary.get("status") == "complete"
            and parquet.is_file()
            and csv.is_file()
            and _sha256(parquet) == summary.get("manifest_parquet_sha256")
            and _sha256(csv) == summary.get("manifest_csv_sha256")
        ):
            return summary
        raise ValueError("existing final dataset failed immutable verification")

    final_root.mkdir(parents=True, exist_ok=True)
    rows, terminal_audit = _final_rows_and_audit(
        plan_frame=plan_frame,
        labels=labels,
    )
    manifest = pd.DataFrame(rows)
    parquet_path = final_root / "manifest.parquet"
    csv_path = final_root / "manifest.csv"
    token = uuid4().hex
    parquet_temp = final_root / f".manifest.{token}.parquet.tmp"
    csv_temp = final_root / f".manifest.{token}.csv.tmp"
    manifest.to_parquet(parquet_temp, index=False)
    manifest.to_csv(csv_temp, index=False)
    os.rename(parquet_temp, parquet_path)
    os.rename(csv_temp, csv_path)
    archive_counts = {
        str(key): int(value)
        for key, value in manifest["archive_status"]
        .value_counts(dropna=False)
        .items()
    }
    path_labeled = int(
        manifest.get(
            "path_labeled",
            pd.Series(False, index=manifest.index),
        )
        .fillna(False)
        .astype(bool)
        .sum()
    )
    eligible = int(
        manifest.get(
            "eligible_for_model_selection",
            pd.Series(False, index=manifest.index),
        )
        .fillna(False)
        .astype(bool)
        .sum()
    )
    summary = {
        "status": "complete",
        "supervisor_version": SUPERVISOR_VERSION,
        "freeze_id": freeze["freeze_id"],
        "frozen_plan_audit": freeze["audit_path"],
        "frozen_plan_manifest_sha256": (
            freeze["artifacts"]["plan_manifest"]["sha256"]
        ),
        "label_engine_version": LABEL_ENGINE_VERSION,
        "cost_model_policy": COST_MODEL_POLICY,
        "processing_order": PROCESSING_ORDER,
        "moneyness_variants": list(PREREGISTERED_MONEYNESS_VARIANTS),
        "rows": int(len(manifest)),
        "source_setup_events_total": int(
            freeze["manifest_audit"]["setup_events"]
        ),
        "label_variants_requested": int(len(plan_frame)),
        "label_variants_processed": int(len(manifest)),
        "archive_status_counts": archive_counts,
        "path_labeled_rows": path_labeled,
        "eligible_for_model_selection_rows": eligible,
        "terminal_integrity_audit": terminal_audit,
        "manifest_parquet": str(parquet_path),
        "manifest_parquet_sha256": _sha256(parquet_path),
        "manifest_csv": str(csv_path),
        "manifest_csv_sha256": _sha256(csv_path),
        "historical_endpoint_only": True,
        "orders_or_live_quotes_used": False,
        "completion_scope": (
            "historical acquisition and integrity verification only; "
            "complete does not mean profitable, model-ready, or live-ready"
        ),
        "promotion_verdict": "REJECT_PENDING_FROZEN_BACKTEST",
    }
    _write_exclusive_json(summary_path, summary)
    return summary


def supervise(
    *,
    frozen_plan_audit: Path,
    selected_smoke_cases: Path,
    reviewed_smoke_summaries: list[Path],
    smokes_reviewed: bool,
    max_batches: int,
    external_requests_today: int,
    daily_request_cap: int = DEFAULT_DAILY_RESERVATION_CAP,
    log_root: Path | None = None,
) -> dict[str, Any]:
    if not smokes_reviewed:
        raise ValueError("explicit smokes_reviewed=True is required")
    if max_batches < 1:
        raise ValueError("max_batches must be positive")
    if external_requests_today < 0:
        raise ValueError("external_requests_today cannot be negative")
    if daily_request_cap < FROZEN_REQUEST_BUDGET:
        raise ValueError("daily_request_cap is below one frozen batch")

    freeze = verify_frozen_plan(frozen_plan_audit)
    plan_frame = _load_plan_frame(freeze)
    acquisition_order_audit = dict(
        plan_frame.attrs["acquisition_order_audit"]
    )
    smoke_audit = validate_smokes_against_frozen_plan(
        freeze=freeze,
        selected_smoke_cases_path=selected_smoke_cases,
        smoke_summary_paths=reviewed_smoke_summaries,
        plan_frame=plan_frame,
    )
    freeze_id = str(freeze["freeze_id"])
    logs = Path(
        log_root
        or (OUT / "frozen_supervisor_logs" / f"freeze_{freeze_id}")
    )
    logs.mkdir(parents=True, exist_ok=True)
    progress_path = (
        OUT
        / "frozen_progress"
        / f"progress_{freeze_id}.sqlite3"
    )
    lock_path = (
        OUT
        / "frozen_progress"
        / f"supervisor_{freeze_id}.lock"
    )
    with _exclusive_process_lock(lock_path):
        progress = _open_progress(
            progress_path,
            freeze_id=freeze_id,
            plan_manifest_sha256=(
                freeze["artifacts"]["plan_manifest"]["sha256"]
            ),
            total_rows=len(plan_frame),
        )
        try:
            cursor = _verify_progress_prefix(progress, plan_frame)
            initial_local_day = (
                datetime.now().astimezone().date().isoformat()
            )
            labels = ImmutableEpisodeLabelStore(OUT)
            underlying_cache: OrderedDict[int, pd.DataFrame] = OrderedDict()
            cfg = load_config()
            source = HistoricalDhanSource(
                cfg["dhan_client_id"],
                cfg["dhan_access_token"],
            )
            batches: list[dict[str, Any]] = []
            terminal_status = (
                "complete"
                if cursor == len(plan_frame)
                else "paused_max_batches"
            )

            for batch_number in range(1, max_batches + 1):
                if cursor == len(plan_frame):
                    terminal_status = "complete"
                    break
                local_day = datetime.now().astimezone().date().isoformat()
                if local_day != initial_local_day:
                    terminal_status = (
                        "paused_local_date_changed_redeclare_external_requests"
                    )
                    break
                reserved_before = _reserved_today(logs, local_day)
                if (
                    external_requests_today
                    + reserved_before
                    + FROZEN_REQUEST_BUDGET
                    > daily_request_cap
                ):
                    terminal_status = "paused_daily_request_reservation_cap"
                    break
                suffix = (
                    f"{datetime.now().astimezone():%Y%m%dT%H%M%S%z}_"
                    f"{uuid4().hex}"
                )
                reservation_path = logs / f"reservation_{suffix}.json"
                log_path = logs / f"batch_{suffix}.log"
                batch_summary_path = (
                    logs / f"batch_{suffix}.summary.json"
                )
                reservation = {
                    "supervisor_version": SUPERVISOR_VERSION,
                    "freeze_id": freeze_id,
                    "local_date": local_day,
                    "batch_number_this_invocation": batch_number,
                    "network_request_budget": FROZEN_REQUEST_BUDGET,
                    "cursor_before": cursor,
                    "log_path": str(log_path),
                    "batch_summary_path": str(batch_summary_path),
                }
                _write_exclusive_json(reservation_path, reservation)
                with log_path.open(
                    "x",
                    encoding="utf-8",
                    buffering=1,
                ) as log:
                    tee_out = Tee(sys.stdout, log)
                    tee_err = Tee(sys.stderr, log)
                    try:
                        with redirect_stdout(
                            tee_out
                        ), redirect_stderr(tee_err):
                            result = _process_one_batch(
                                plan_frame=plan_frame,
                                start_index=cursor,
                                progress=progress,
                                source=source,
                                labels=labels,
                                underlying_cache=underlying_cache,
                            )
                    except BaseException as exc:
                        progress.rollback()
                        traceback.print_exc(file=tee_err)
                        terminal_status = (
                            "stopped_keyboard_interrupt"
                            if isinstance(exc, KeyboardInterrupt)
                            else "stopped_error"
                        )
                        batches.append(
                            {
                                **reservation,
                                "status": terminal_status,
                                "error": (
                                    f"{type(exc).__name__}: {exc}"
                                ),
                            }
                        )
                        break
                cursor = int(result["next_index"])
                batch_summary = {
                    **reservation,
                    **result,
                    "cursor_after": cursor,
                    "total_plan_rows": int(len(plan_frame)),
                    "full_history_scope_verified": True,
                    "historical_endpoint_only": True,
                    "orders_or_live_quotes_used": False,
                }
                _write_exclusive_json(
                    batch_summary_path,
                    batch_summary,
                )
                batches.append(batch_summary)
                if result["status"] == "complete":
                    terminal_status = "complete"
                    break
                if result["status"] == "paused_request_budget":
                    terminal_status = "paused_max_batches"
                    continue
                terminal_status = f"stopped_{result['status']}"
                break

            final_dataset = None
            if terminal_status == "complete" and cursor == len(plan_frame):
                final_dataset = _write_final_dataset(
                    freeze=freeze,
                    plan_frame=plan_frame,
                    labels=labels,
                    final_root=(
                        OUT
                        / "frozen_full_runs"
                        / f"freeze_{freeze_id}"
                    ),
                )
            final = {
                "supervisor_version": SUPERVISOR_VERSION,
                "status": terminal_status,
                "freeze_id": freeze_id,
                "frozen_plan_audit": str(
                    Path(frozen_plan_audit).resolve()
                ),
                "frozen_plan_manifest_sha256": (
                    freeze["artifacts"]["plan_manifest"]["sha256"]
                ),
                "smoke_audit": smoke_audit,
                "acquisition_order_audit": acquisition_order_audit,
                "progress_database": str(progress_path),
                "supervisor_lock": str(lock_path),
                "resume_cursor": int(cursor),
                "total_plan_rows": int(len(plan_frame)),
                "batches_attempted": int(len(batches)),
                "batch_records": batches,
                "daily_request_reservation_cap": int(
                    daily_request_cap
                ),
                "external_requests_today_declared": int(
                    external_requests_today
                ),
                "historical_endpoint_only": True,
                "orders_or_live_quotes_used": False,
                "final_dataset": final_dataset,
                "promotion_verdict": (
                    "REJECT_PENDING_FROZEN_BACKTEST"
                    if final_dataset is not None
                    else "REJECT_DATASET_INCOMPLETE"
                ),
            }
            final_path = (
                logs
                / (
                    "supervisor_final_"
                    f"{datetime.now().astimezone():%Y%m%dT%H%M%S%z}_"
                    f"{uuid4().hex}.json"
                )
            )
            final["final_summary_path"] = str(final_path)
            _write_exclusive_json(final_path, final)
            return final
        finally:
            progress.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--frozen-plan-audit", type=Path, required=True)
    parser.add_argument(
        "--selected-smoke-cases",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--reviewed-smoke-summary",
        action="append",
        type=Path,
        required=True,
    )
    parser.add_argument("--smokes-reviewed", action="store_true")
    parser.add_argument("--max-batches", type=int, required=True)
    parser.add_argument(
        "--external-requests-today",
        type=int,
        required=True,
    )
    parser.add_argument(
        "--daily-request-cap",
        type=int,
        default=DEFAULT_DAILY_RESERVATION_CAP,
    )
    parser.add_argument("--log-root", type=Path)
    args = parser.parse_args()
    result = supervise(
        frozen_plan_audit=args.frozen_plan_audit,
        selected_smoke_cases=args.selected_smoke_cases,
        reviewed_smoke_summaries=args.reviewed_smoke_summary,
        smokes_reviewed=args.smokes_reviewed,
        max_batches=args.max_batches,
        external_requests_today=args.external_requests_today,
        daily_request_cap=args.daily_request_cap,
        log_root=args.log_root,
    )
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
