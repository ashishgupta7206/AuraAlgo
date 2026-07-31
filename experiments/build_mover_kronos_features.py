"""Deterministic, resumable Kronos features for every mover episode.

The script is historical research only.  It loads canonical one-minute CSV,
derives complete five-minute bars, requires exact 512-bar contexts, forecasts
both timeframes in fixed seeded batches, and keeps an explicit row for every
episode including failures/censoring.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Iterable

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from kronos_dhan.config import CACHE_DIR, load_config
from kronos_dhan.kronos_model import KronosForecaster
from kronos_dhan.minute_csv import (
    read_security_csv,
    resample_one_to_five,
    write_json_atomic,
)
from kronos_dhan.mover_kronos import (
    MODEL_CONTEXT_BARS,
    context_diagnostics,
    contexts_for_decision,
    directionalize_kronos_features,
    distribution_horizon_features,
    long_history_features,
)

EPISODES = (
    CACHE_DIR / "option_mover" / "kronos_first" / "episodes.parquet"
)
MINUTE_ROOT = CACHE_DIR / "option_mover" / "one_minute_csv"
OUT = CACHE_DIR / "option_mover" / "kronos_first" / "features"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _minute_store_identity(root: Path) -> dict:
    """Hash the exact immutable compressed minute partitions used as input."""
    paths = sorted(
        Path(root).glob("security_id=*/year=*.csv.gz"),
        key=lambda path: path.relative_to(root).as_posix(),
    )
    if not paths:
        raise FileNotFoundError(f"no one-minute partitions found under {root}")
    digest = hashlib.sha256()
    total_bytes = 0
    for path in paths:
        relative = path.relative_to(root).as_posix().encode("utf-8")
        size = path.stat().st_size
        file_digest = bytes.fromhex(_sha256_file(path))
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        digest.update(int(size).to_bytes(8, "big"))
        digest.update(file_digest)
        total_bytes += int(size)
    metadata = {}
    for name in (
        "download_manifest.csv",
        "download_requirements.csv",
        "summary.json",
        "symbol_mapping.csv",
    ):
        path = Path(root) / name
        if not path.exists():
            raise FileNotFoundError(f"minute-store metadata is missing: {path}")
        metadata[name] = _sha256_file(path)
    return {
        "partition_count": len(paths),
        "partition_bytes": total_bytes,
        "partition_tree_sha256": digest.hexdigest(),
        "metadata_sha256": metadata,
    }


def stable_batch_seed(
    global_seed: int,
    experiment_fingerprint: str,
    timeframe: str,
    security_id: int,
    batch_number: int,
) -> int:
    payload = (
        f"{int(global_seed)}|{experiment_fingerprint}|{timeframe}|"
        f"{int(security_id)}|{int(batch_number)}"
    ).encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "big")


def actual_future_timestamps(
    frame: pd.DataFrame,
    *,
    cutoff: pd.Timestamp,
    length: int,
) -> pd.DatetimeIndex | None:
    """Return the next actual exchange bars, never synthetic holidays."""
    if length < 1:
        raise ValueError("future length must be positive")
    future = pd.DatetimeIndex(frame.index[frame.index > pd.Timestamp(cutoff)])
    future = future[: int(length)]
    return future if len(future) == int(length) else None


def _context_sha256(frame: pd.DataFrame) -> str:
    digest = hashlib.sha256()
    digest.update(
        pd.util.hash_pandas_object(frame, index=True).values.tobytes()
    )
    return digest.hexdigest()


def _parse_horizons(value: str) -> tuple[int, ...]:
    result = tuple(sorted({int(item.strip()) for item in value.split(",")}))
    if not result or result[0] < 1:
        raise argparse.ArgumentTypeError("horizons must be positive integers")
    return result


def _static_provenance(forecaster: KronosForecaster) -> dict:
    provenance = forecaster.reproducibility_provenance()
    provenance["inference"] = dict(provenance["inference"])
    # Per-batch seeds are recorded in each shard; excluding the mutable last
    # seed keeps the experiment identity stable while batches are processed.
    provenance["inference"].pop("last_seed", None)
    return provenance


def experiment_specification(
    *,
    name: str,
    forecaster: KronosForecaster,
    horizons_1m: tuple[int, ...],
    horizons_5m: tuple[int, ...],
    path_count: int,
    batch_size: int,
    seed: int,
) -> tuple[dict, str]:
    specification = {
        "schema": 1,
        "name": str(name),
        "episode_source": str(EPISODES),
        "episode_sha256": _sha256_file(EPISODES),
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
        "mover_kronos_sha256": _sha256_file(
            ROOT / "kronos_dhan" / "mover_kronos.py"
        ),
        "minute_csv_sha256": _sha256_file(
            ROOT / "kronos_dhan" / "minute_csv.py"
        ),
    }
    encoded = json.dumps(
        specification,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode()
    fingerprint = hashlib.sha256(encoded).hexdigest()
    return specification, fingerprint


def _future_labels(
    frame: pd.DataFrame,
    context: pd.DataFrame,
    horizons: Iterable[int],
    *,
    desired_sign: int,
    prefix: str,
) -> dict[str, float]:
    if context.empty:
        return {}
    last_time = pd.Timestamp(context.index[-1])
    future = frame.loc[frame.index > last_time]
    last_close = float(context["close"].iloc[-1])
    output: dict[str, float] = {}
    for horizon in horizons:
        key = f"realized_{prefix}_{int(horizon)}"
        if len(future) < int(horizon):
            output[f"{key}_raw_pct"] = np.nan
            output[f"{key}_direction_pct"] = np.nan
            output[f"{key}_available"] = 0.0
            continue
        raw = (
            float(future["close"].iloc[int(horizon) - 1]) / last_close - 1.0
        ) * 100.0
        output[f"{key}_raw_pct"] = raw
        output[f"{key}_direction_pct"] = raw * int(desired_sign)
        output[f"{key}_available"] = 1.0
    return output


def _base_batch_rows(
    records: pd.DataFrame,
    one: pd.DataFrame,
    five: pd.DataFrame,
    *,
    horizons_1m: tuple[int, ...],
    horizons_5m: tuple[int, ...],
) -> tuple[list[dict], dict[str, list]]:
    rows: list[dict] = []
    jobs = {
        "1m": {"contexts": [], "grids": [], "row_indexes": []},
        "5m": {"contexts": [], "grids": [], "row_indexes": []},
    }
    for record in records.itertuples(index=False):
        decision = pd.Timestamp(record.decision_time)
        contexts = contexts_for_decision(one, five, decision)
        diagnostics = context_diagnostics(
            contexts,
            decision_time=decision,
            required_bars=MODEL_CONTEXT_BARS,
        )
        row = record._asdict()
        row.update(diagnostics)
        row["feature_status_1m"] = "pending"
        row["feature_status_5m"] = "pending"
        row["feature_status"] = "pending"
        try:
            row.update(long_history_features(one, five, decision))
        except Exception as exc:
            row["history_feature_error"] = str(exc)[:500]
        desired_sign = int(record.desired_sign)
        row.update(
            _future_labels(
                one,
                contexts["1m"],
                horizons_1m,
                desired_sign=desired_sign,
                prefix="1m",
            )
        )
        row.update(
            _future_labels(
                five,
                contexts["5m"],
                horizons_5m,
                desired_sign=desired_sign,
                prefix="5m",
            )
        )
        row_index = len(rows)
        rows.append(row)
        for timeframe, frame, horizons in (
            ("1m", one, horizons_1m),
            ("5m", five, horizons_5m),
        ):
            context = contexts[timeframe]
            row[f"context_{timeframe}_sha256"] = (
                _context_sha256(context) if not context.empty else ""
            )
            if not bool(diagnostics[f"context_{timeframe}_ready"]):
                if not bool(diagnostics[f"context_{timeframe}_exact_rows"]):
                    context_status = "incomplete_512_context"
                elif not bool(
                    diagnostics[f"context_{timeframe}_exact_cutoff"]
                ):
                    context_status = "stale_or_missing_cutoff"
                else:
                    context_status = "invalid_context_index"
                row[f"context_{timeframe}_status"] = context_status
                row[f"feature_status_{timeframe}"] = context_status
                continue
            row[f"context_{timeframe}_status"] = "ready"
            grid = actual_future_timestamps(
                frame,
                cutoff=context.index[-1],
                length=max(horizons),
            )
            if grid is None:
                row[f"feature_status_{timeframe}"] = "future_grid_incomplete"
                continue
            jobs[timeframe]["contexts"].append(context)
            jobs[timeframe]["grids"].append(grid)
            jobs[timeframe]["row_indexes"].append(row_index)
    return rows, jobs


def build_feature_batch(
    records: pd.DataFrame,
    one: pd.DataFrame,
    five: pd.DataFrame,
    *,
    forecaster: KronosForecaster,
    experiment_fingerprint: str,
    security_id: int,
    batch_number: int,
    global_seed: int,
    path_count: int,
    horizons_1m: tuple[int, ...],
    horizons_5m: tuple[int, ...],
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Build one fixed batch; all episode rows survive failures."""
    rows, jobs = _base_batch_rows(
        records,
        one,
        five,
        horizons_1m=horizons_1m,
        horizons_5m=horizons_5m,
    )
    seeds: dict[str, int] = {}
    for timeframe, horizons in (
        ("1m", horizons_1m),
        ("5m", horizons_5m),
    ):
        job = jobs[timeframe]
        if not job["contexts"]:
            continue
        seed = stable_batch_seed(
            global_seed,
            experiment_fingerprint,
            timeframe,
            security_id,
            batch_number,
        )
        seeds[timeframe] = seed
        forecaster.reseed(seed)
        started = time.perf_counter()
        try:
            distributions = forecaster.forecast_distributions_batch(
                job["contexts"],
                timeframe,
                max(horizons),
                path_count=path_count,
                y_timestamps=job["grids"],
            )
            elapsed = time.perf_counter() - started
            per_job = elapsed / len(job["contexts"])
            for row_index, context, distribution in zip(
                job["row_indexes"],
                job["contexts"],
                distributions,
            ):
                if distribution is None:
                    rows[row_index][f"feature_status_{timeframe}"] = (
                        "inference_returned_none"
                    )
                    continue
                features = distribution_horizon_features(
                    distribution,
                    last_close=float(context["close"].iloc[-1]),
                    horizons=horizons,
                    prefix=timeframe,
                )
                rows[row_index].update(
                    directionalize_kronos_features(
                        features,
                        int(rows[row_index]["desired_sign"]),
                    )
                )
                rows[row_index][f"feature_status_{timeframe}"] = "complete"
                rows[row_index][f"inference_seconds_{timeframe}"] = per_job
                rows[row_index][f"batch_seed_{timeframe}"] = seed
        except Exception as exc:
            elapsed = time.perf_counter() - started
            for row_index in job["row_indexes"]:
                rows[row_index][f"feature_status_{timeframe}"] = (
                    f"inference_error:{type(exc).__name__}"
                )
                rows[row_index][f"inference_error_{timeframe}"] = str(exc)[:1000]
                rows[row_index][f"inference_seconds_{timeframe}"] = (
                    elapsed / len(job["contexts"])
                )
    for row in rows:
        statuses = (row["feature_status_1m"], row["feature_status_5m"])
        row["feature_status"] = (
            "complete"
            if statuses == ("complete", "complete")
            else "|".join(statuses)
        )
        row["experiment_fingerprint"] = experiment_fingerprint
        row["path_count"] = int(path_count)
        row["fixed_batch_number"] = int(batch_number)
    return pd.DataFrame(rows), seeds


def _batch_paths(
    root: Path,
    security_id: int,
    batch_number: int,
) -> tuple[Path, Path]:
    folder = root / f"security_id={int(security_id)}"
    return (
        folder / f"batch={int(batch_number):04d}.parquet",
        folder / f"batch={int(batch_number):04d}.manifest.json",
    )


def _completed_batch(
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
            manifest.get("experiment_fingerprint") != experiment_fingerprint
            or manifest.get("episode_ids") != expected_ids
            or manifest.get("parquet_sha256") != _sha256_file(data_path)
        ):
            return False
        stored = pd.read_parquet(data_path, columns=["episode_id"])
        return stored["episode_id"].astype(str).tolist() == expected_ids
    except Exception:
        return False


def _write_batch_atomic(
    frame: pd.DataFrame,
    data_path: Path,
    manifest_path: Path,
    manifest: dict,
) -> None:
    data_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = data_path.with_name(
        f".{data_path.name}.{os.getpid()}.tmp"
    )
    frame.to_parquet(temporary, index=False)
    os.replace(temporary, data_path)
    manifest = {
        **manifest,
        "parquet_sha256": _sha256_file(data_path),
    }
    write_json_atomic(manifest_path, manifest)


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
    limit: int | None,
    security_id: int | None,
    shard_index: int | None = None,
    shard_count: int = 1,
    deterministic_warn_only: bool = False,
) -> dict:
    if paths < 2 or batch_size < 1:
        raise ValueError("paths must be >=2 and batch size must be positive")
    if int(shard_count) < 1:
        raise ValueError("shard_count must be positive")
    if shard_index is not None and not 0 <= int(shard_index) < int(shard_count):
        raise ValueError("shard_index must be in [0, shard_count)")
    if security_id is not None and shard_index is not None:
        raise ValueError("security_id and shard_index cannot be combined")
    if not EPISODES.exists():
        raise FileNotFoundError("run build_mover_candidate_ledger.py first")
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
    # Resolve and load the exact component revisions before the immutable
    # experiment fingerprint is calculated.  Otherwise the very first run of
    # a newly downloaded model would have a weaker pre-download identity.
    forecaster._load()
    specification, fingerprint = experiment_specification(
        name=name,
        forecaster=forecaster,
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
    episodes = pd.read_parquet(EPISODES)
    episodes = episodes.sort_values(
        ["security_id", "decision_time", "episode_id"], kind="stable"
    )
    selected_security_ids: list[int] | None = None
    if shard_index is not None:
        all_security_ids = sorted(
            episodes["security_id"].dropna().astype(int).unique().tolist()
        )
        selected_security_ids = all_security_ids[
            int(shard_index) :: int(shard_count)
        ]
        episodes = episodes[
            episodes["security_id"].isin(selected_security_ids)
        ]
    if security_id is not None:
        episodes = episodes[episodes["security_id"].eq(int(security_id))]
    if limit is not None:
        episodes = episodes.head(int(limit))
    total_batches = int(
        sum(
            np.ceil(len(group) / batch_size)
            for _, group in episodes.groupby("security_id")
        )
    )
    completed_batches = skipped_batches = failed_data_ids = 0
    output_rows = 0
    batch_counter = 0
    for current_security_id, security_rows in episodes.groupby(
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
            records = security_rows.iloc[offset : offset + batch_size].copy()
            expected_ids = records["episode_id"].astype(str).tolist()
            data_path, manifest_path = _batch_paths(
                root, current_security_id, batch_number
            )
            if _completed_batch(
                data_path,
                manifest_path,
                expected_ids,
                fingerprint,
            ):
                skipped_batches += 1
                output_rows += len(records)
                print(
                    f"{batch_counter}/{total_batches} security={current_security_id} "
                    f"batch={batch_number} cache rows={len(records)}",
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
            elapsed = time.perf_counter() - started
            _write_batch_atomic(
                features,
                data_path,
                manifest_path,
                {
                    "experiment_fingerprint": fingerprint,
                    "security_id": current_security_id,
                    "fixed_batch_number": batch_number,
                    "episode_ids": expected_ids,
                    "rows": len(features),
                    "complete_feature_rows": int(
                        features["feature_status"].eq("complete").sum()
                    ),
                    "batch_seeds": seeds,
                    "elapsed_seconds": elapsed,
                },
            )
            completed_batches += 1
            output_rows += len(features)
            print(
                f"{batch_counter}/{total_batches} security={current_security_id} "
                f"batch={batch_number} rows={len(features)} "
                f"complete={features['feature_status'].eq('complete').sum()} "
                f"seconds={elapsed:.1f}",
                flush=True,
            )
    summary = {
        "status": "complete",
        "experiment_id": experiment_id,
        "experiment_fingerprint": fingerprint,
        "episodes_requested": int(len(episodes)),
        "output_rows": int(output_rows),
        "batches": total_batches,
        "batches_computed": completed_batches,
        "batches_reused": skipped_batches,
        "security_ids_with_no_csv": failed_data_ids,
        "model": kronos_cfg["model"],
        "paths": paths,
        "horizons_1m": horizons_1m,
        "horizons_5m": horizons_5m,
        "shard_index": int(shard_index) if shard_index is not None else None,
        "shard_count": int(shard_count),
        "security_ids_requested": int(
            episodes["security_id"].nunique()
        ),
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
    parser.add_argument("--name", required=True)
    parser.add_argument("--model")
    parser.add_argument("--model-revision")
    parser.add_argument("--tokenizer-revision")
    parser.add_argument("--paths", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--horizons-1m", type=_parse_horizons, default=(5, 15))
    parser.add_argument("--horizons-5m", type=_parse_horizons, default=(3, 12))
    parser.add_argument("--seed", type=int, default=20260728)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--security-id", type=int)
    parser.add_argument("--shard-index", type=int)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--deterministic-warn-only", action="store_true")
    args = parser.parse_args()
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
        limit=args.limit,
        security_id=args.security_id,
        shard_index=args.shard_index,
        shard_count=args.shard_count,
        deterministic_warn_only=args.deterministic_warn_only,
    )


if __name__ == "__main__":
    main()
