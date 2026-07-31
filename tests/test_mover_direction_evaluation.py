import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from kronos_dhan.minute_csv import write_security_csv
from kronos_dhan.historical_mover_replay import (
    MoverReplayPolicy,
    PolicySearchConfig,
    run_historical_mover_replay,
)
from kronos_dhan.portfolio_replay import PortfolioReplayConfig

MODULE_PATH = (
    Path(__file__).resolve().parents[1]
    / "experiments"
    / "evaluate_mover_direction.py"
)
SPEC = importlib.util.spec_from_file_location(
    "evaluate_mover_direction", MODULE_PATH
)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _synthetic_rows(days: int = 150, candidates: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(81)
    rows = []
    for day_number, day in enumerate(
        pd.bdate_range("2024-07-01", periods=days)
    ):
        session_shock = rng.normal(0, 0.25)
        for candidate in range(candidates):
            checkpoint = ("09:45", "10:45", "11:45")[candidate % 3]
            hour, minute = map(int, checkpoint.split(":"))
            decision = day + pd.Timedelta(hours=hour, minutes=minute)
            sign = 1 if candidate % 2 == 0 else -1
            history_signal = rng.normal()
            kronos_signal = (
                0.4 * history_signal + rng.normal(0, 0.65)
            )
            latent = (
                0.25 * history_signal
                + 0.9 * kronos_signal
                + session_shock
                + rng.normal(0, 0.8)
            )
            direction_return_15 = 0.08 if latent > 0 else -0.08
            direction_return_60 = (
                0.15 if latent + rng.normal(0, 0.3) > 0 else -0.15
            )
            row = {
                "date": day,
                "checkpoint": checkpoint,
                "decision_time": decision,
                "episode_id": (
                    f"{day.date()}|S{candidate}|{checkpoint}"
                ),
                "checkpoint_candidate_id": (
                    f"{day.date()}|{checkpoint}|S{candidate}"
                ),
                "candidate_key": (
                    f"{day.date()}|{checkpoint}|S{candidate}"
                ),
                "symbol": f"S{candidate}",
                "desired_direction": "call" if sign > 0 else "put",
                "desired_sign": sign,
                "security_id": 100 + candidate,
                "first_rank": candidate + 1,
                "first_return_pct": sign * (abs(history_signal) + 0.2),
                "accumulated_count": 10 + candidate,
                "feature_status": "complete",
                "realized_1m_15_direction_pct": direction_return_15,
                "realized_1m_15_available": 1.0,
                "realized_5m_12_direction_pct": direction_return_60,
                "realized_5m_12_available": 1.0,
            }
            for source in MODULE.BASELINE_DIRECTIONAL_SOURCES:
                if source == "first_return_pct":
                    continue
                row[source] = sign * (
                    history_signal + rng.normal(0, 0.15)
                )
            for feature in MODULE.BASELINE_PASSTHROUGH_FEATURES:
                if feature in row:
                    continue
                if feature.endswith("_history_rows"):
                    row[feature] = 6_000.0
                elif "efficiency" in feature:
                    row[feature] = min(abs(history_signal), 1.0)
                elif "volume_ratio" in feature:
                    row[feature] = abs(history_signal) + 1.0
                elif "volume_z" in feature:
                    row[feature] = history_signal
                elif "minutes_from_open" in feature:
                    row[feature] = (
                        hour * 60 + minute - (9 * 60 + 15)
                    )
                else:
                    row[feature] = abs(history_signal) + 0.01
            for feature in MODULE.KRONOS_FEATURES:
                if feature.endswith("_p_desired_raw"):
                    row[feature] = 1 / (
                        1 + np.exp(-kronos_signal)
                    )
                elif "direction_q" in feature:
                    shift = (
                        -0.05
                        if "q10" in feature
                        else 0.05 if "q90" in feature else 0.0
                    )
                    row[feature] = kronos_signal + shift
                else:
                    row[feature] = abs(kronos_signal) + 0.01
            rows.append(row)
    frame = pd.DataFrame(rows)
    # These rows must remain in final output with explicit reasons.
    frame.loc[0, "feature_status"] = "incomplete_512_context"
    frame.loc[1, "realized_1m_15_available"] = 0.0
    frame.loc[1, "realized_1m_15_direction_pct"] = np.nan
    return frame


def _write_experiment(
    root: Path,
    episodes_path: Path,
    rows: pd.DataFrame,
) -> Path:
    experiment_root = root / "feature-experiment"
    experiment_root.mkdir(parents=True)
    episodes = rows[
        [
            "episode_id",
            "date",
            "decision_time",
            "symbol",
            "desired_direction",
            "desired_sign",
            "checkpoint",
            "security_id",
        ]
    ].copy()
    episodes.to_parquet(episodes_path, index=False)

    minute_root = root / "minute-store"
    unavailable = set(
        rows.loc[
            pd.to_numeric(
                rows["realized_1m_15_available"], errors="coerce"
            ).ne(1),
            "episode_id",
        ].astype(str)
    )
    for security_id, security_rows in rows.groupby(
        "security_id", sort=True
    ):
        minute_sessions = []
        for record in security_rows.itertuples(index=False):
            day = pd.Timestamp(record.date).normalize()
            index = pd.date_range(
                day + pd.Timedelta(hours=9, minutes=15),
                periods=375,
                freq="1min",
            )
            decision = pd.Timestamp(record.decision_time)
            reference = decision - pd.Timedelta(minutes=1)
            target_15 = decision + pd.Timedelta(minutes=14)
            target_60 = decision + pd.Timedelta(minutes=59)
            sign = int(record.desired_sign)
            direction_15 = float(
                record.realized_1m_15_direction_pct
                if np.isfinite(record.realized_1m_15_direction_pct)
                else 0.08
            )
            direction_60 = float(
                record.realized_5m_12_direction_pct
            )
            reference_close = 100.0
            close_15 = reference_close * (
                1.0 + direction_15 * sign / 100.0
            )
            close_60 = reference_close * (
                1.0 + direction_60 * sign / 100.0
            )
            close = pd.Series(reference_close, index=index, dtype=float)
            first_grid = pd.date_range(
                decision, target_15, freq="1min"
            )
            close.loc[first_grid] = np.linspace(
                reference_close,
                close_15,
                len(first_grid),
            )
            second_grid = pd.date_range(
                target_15 + pd.Timedelta(minutes=1),
                target_60,
                freq="1min",
            )
            close.loc[second_grid] = np.linspace(
                close_15,
                close_60,
                len(second_grid),
            )
            session = pd.DataFrame(
                {
                    "open": close,
                    "high": close + 0.01,
                    "low": close - 0.01,
                    "close": close,
                    "volume": 1_000.0,
                },
                index=index,
            )
            if str(record.episode_id) in unavailable:
                session = session.drop(
                    decision + pd.Timedelta(minutes=5)
                )
            minute_sessions.append(session)
        write_security_csv(
            pd.concat(minute_sessions),
            minute_root,
            int(security_id),
            source="synthetic_historical_test",
        )
    for name, contents in (
        ("download_manifest.csv", "status\ncomplete\n"),
        ("download_requirements.csv", "status\ncomplete\n"),
        ("summary.json", json.dumps({"status": "complete"})),
        ("symbol_mapping.csv", "symbol,security_id\nS,1\n"),
    ):
        (minute_root / name).write_text(contents, encoding="utf-8")

    specification = {
        "schema": 1,
        "name": "synthetic-features",
        "episode_source": str(episodes_path),
        "episode_sha256": _sha(episodes_path),
        "minute_source": str(minute_root),
        "minute_store_identity": MODULE._minute_store_identity(
            minute_root
        ),
        "context_bars": 512,
        "horizons_1m": [5, 15],
        "horizons_5m": [3, 12],
        "path_count": 4,
        "batch_size": 8,
        "global_seed": 17,
    }
    fingerprint = MODULE._canonical_sha256(specification)
    experiment = {
        **specification,
        "experiment_fingerprint": fingerprint,
        "experiment_id": f"synthetic-features-{fingerprint[:12]}",
    }
    (experiment_root / "experiment.json").write_text(
        json.dumps(experiment), encoding="utf-8"
    )
    (experiment_root / "summary.json").write_text(
        json.dumps(
            {
                "status": "complete",
                "experiment_fingerprint": fingerprint,
                "episodes_requested": len(rows),
                "output_rows": len(rows),
            }
        ),
        encoding="utf-8",
    )
    for shard_number, (security_id, shard) in enumerate(
        rows.groupby("security_id", sort=True)
    ):
        shard = shard.copy()
        shard["experiment_fingerprint"] = fingerprint
        folder = experiment_root / f"security_id={int(security_id)}"
        folder.mkdir()
        data_path = folder / "batch=0000.parquet"
        manifest_path = folder / "batch=0000.manifest.json"
        shard.to_parquet(data_path, index=False)
        manifest_path.write_text(
            json.dumps(
                {
                    "experiment_fingerprint": fingerprint,
                    "security_id": int(security_id),
                    "fixed_batch_number": 0,
                    "episode_ids": shard["episode_id"].astype(str).tolist(),
                    "rows": len(shard),
                    "parquet_sha256": _sha(data_path),
                }
            ),
            encoding="utf-8",
        )

    context_root = root / "context-audit"
    context_root.mkdir()
    manifest_tree, _ = MODULE._feature_manifest_tree_identity(
        experiment_root
    )
    context_fingerprint = MODULE._canonical_sha256(
        {
            "source_feature_experiment_fingerprint": fingerprint,
            "source_feature_manifest_tree_sha256": manifest_tree,
            "episodes": len(episodes),
        }
    )
    context_audit = pd.DataFrame(
        {
            "episode_id": episodes["episode_id"].astype(str),
            "context_audit_status": "pass",
            "policy_context_eligible": True,
            "context_audit_fingerprint": context_fingerprint,
            "source_feature_experiment_fingerprint": fingerprint,
            "source_feature_manifest_tree_sha256": manifest_tree,
        }
    )
    context_path = context_root / "context_audit.parquet"
    context_audit.to_parquet(context_path, index=False)
    (context_root / "summary.json").write_text(
        json.dumps(
            {
                "status": "complete",
                "audit_fingerprint": context_fingerprint,
                "source_feature_experiment_fingerprint": fingerprint,
                "source_feature_manifest_tree_sha256": manifest_tree,
                "episodes": len(context_audit),
                "join_key": ["episode_id"],
                "eligibility_column": "policy_context_eligible",
                "live_or_order_endpoints_used": False,
                "artifacts": {
                    "context_audit": str(context_path),
                    "context_audit_sha256": _sha(context_path),
                },
            }
        ),
        encoding="utf-8",
    )

    validation_root = root / "entry-validation"
    validation_root.mkdir()
    validation = episodes[
        ["date", "symbol", "security_id"]
    ].copy()
    validation["intraday_structure_status"] = "pass"
    validation["intraday_structure_reason_codes"] = "PASS"
    validation.to_csv(
        validation_root / "session_validation.csv", index=False
    )
    (validation_root / "summary.json").write_text(
        json.dumps(
            {
                "status": "complete",
                "candidate_sessions": len(validation),
                "intraday_structure_passed": len(validation),
                "live_or_order_endpoints_used": False,
            }
        ),
        encoding="utf-8",
    )
    return experiment_root


def _convert_to_checkpoint_experiment(
    experiment_root: Path,
    rows: pd.DataFrame,
    checkpoint_path: Path,
) -> None:
    canonical_columns = [
        "checkpoint_candidate_id",
        "episode_id",
        "date",
        "decision_time",
        "symbol",
        "desired_direction",
        "desired_sign",
        "checkpoint",
        "security_id",
        "first_rank",
        "first_return_pct",
        "accumulated_count",
    ]
    rows[canonical_columns].to_parquet(checkpoint_path, index=False)
    experiment_path = experiment_root / "experiment.json"
    experiment = json.loads(experiment_path.read_text(encoding="utf-8"))
    experiment.pop("experiment_fingerprint", None)
    experiment.pop("experiment_id", None)
    experiment["source_grain"] = "checkpoint_candidate"
    experiment["canonical_key"] = "checkpoint_candidate_id"
    experiment["checkpoint_source"] = str(checkpoint_path)
    experiment["checkpoint_sha256"] = _sha(checkpoint_path)
    experiment["start_date"] = "2024-07-01"
    experiment["expected_canonical_rows"] = len(rows)
    experiment["context_audit_key"] = "checkpoint_candidate_id"
    experiment["context_eligibility_column"] = "policy_context_eligible"
    experiment["context_reason_column"] = "context_audit_reason_codes"
    experiment["context_audit_module_sha256"] = "e" * 64
    experiment["reviewed_schedule_sha256"] = "f" * 64
    experiment["future_setup_or_option_data_used"] = False
    experiment["live_or_order_endpoints_used"] = False
    fingerprint = MODULE._canonical_sha256(experiment)
    experiment["experiment_fingerprint"] = fingerprint
    experiment["experiment_id"] = (
        f"synthetic-checkpoint-features-{fingerprint[:12]}"
    )
    experiment_path.write_text(json.dumps(experiment), encoding="utf-8")

    for data_path in experiment_root.rglob("batch=*.parquet"):
        shard = pd.read_parquet(data_path)
        shard["experiment_fingerprint"] = fingerprint
        shard["canonical_id"] = shard["checkpoint_candidate_id"]
        shard["source_row_fingerprint"] = [
            hashlib.sha256(value.encode()).hexdigest()
            for value in shard["checkpoint_candidate_id"].astype(str)
        ]
        shard["policy_context_eligible"] = True
        shard["context_audit_status"] = "pass"
        shard["context_audit_reason_codes"] = "PASS"
        shard["reviewed_schedule_sha256"] = "f" * 64
        for timeframe in ("1m", "5m"):
            shard[f"context_{timeframe}_expected_first"] = (
                pd.to_datetime(shard["decision_time"])
                - pd.Timedelta(days=2)
            )
            shard[f"context_{timeframe}_expected_last"] = (
                pd.to_datetime(shard["decision_time"])
                - pd.Timedelta(
                    minutes=1 if timeframe == "1m" else 5
                )
            )
            shard[f"context_{timeframe}_actual_first"] = shard[
                f"context_{timeframe}_expected_first"
            ]
            shard[f"context_{timeframe}_actual_last"] = shard[
                f"context_{timeframe}_expected_last"
            ]
        shard.to_parquet(data_path, index=False)
        manifest_path = data_path.with_suffix(".manifest.json")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        ids = shard["checkpoint_candidate_id"].astype(str).tolist()
        manifest["experiment_fingerprint"] = fingerprint
        manifest["checkpoint_candidate_ids"] = ids
        manifest["canonical_ids"] = ids
        manifest["episode_ids"] = shard["episode_id"].astype(str).tolist()
        manifest["source_row_fingerprints"] = shard[
            "source_row_fingerprint"
        ].astype(str).tolist()
        manifest["source_grain"] = "checkpoint_candidate"
        manifest["canonical_key"] = "checkpoint_candidate_id"
        manifest["reviewed_schedule_sha256"] = "f" * 64
        manifest["complete_feature_rows"] = int(
            shard["feature_status"].eq("complete").sum()
        )
        manifest["policy_context_eligible_rows"] = len(shard)
        manifest["rows"] = len(shard)
        manifest["parquet_sha256"] = _sha(data_path)
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    (experiment_root / "summary.json").write_text(
        json.dumps(
            {
                "status": "complete",
                "experiment_fingerprint": fingerprint,
                "source_grain": "checkpoint_candidate",
                "canonical_key": "checkpoint_candidate_id",
                "checkpoint_sha256": _sha(checkpoint_path),
                "canonical_candidates_available": len(rows),
                "candidates_requested": len(rows),
                "output_rows": len(rows),
                "unique_checkpoint_candidate_ids": len(rows),
                "selection_filters_active": False,
                "future_setup_or_option_data_used": False,
                "live_or_order_endpoints_used": False,
                "security_ids_with_no_csv": [],
                "policy_context_eligible_rows": len(rows),
            }
        ),
        encoding="utf-8",
    )


def test_consolidation_verifies_and_restores_canonical_episode_order(tmp_path):
    rows = _synthetic_rows(days=20)
    shuffled = rows.sample(frac=1, random_state=4).reset_index(drop=True)
    episodes_path = tmp_path / "episodes.parquet"
    experiment_root = _write_experiment(
        tmp_path, episodes_path, shuffled
    )
    consolidated, provenance = MODULE.load_verified_feature_experiment(
        experiment_root, episodes_path=episodes_path
    )
    assert consolidated["episode_id"].tolist() == shuffled[
        "episode_id"
    ].tolist()
    assert provenance["episodes"] == len(shuffled)
    assert provenance["shards"] == 3


def test_checkpoint_experiment_uses_canonical_grain_and_embedded_audit(
    tmp_path,
):
    rows = _synthetic_rows(days=20)
    episodes_path = tmp_path / "episodes.parquet"
    checkpoint_path = tmp_path / "candidate_checkpoints.parquet"
    experiment_root = _write_experiment(
        tmp_path, episodes_path, rows
    )
    _convert_to_checkpoint_experiment(
        experiment_root,
        rows,
        checkpoint_path,
    )

    consolidated, provenance = MODULE.load_verified_feature_experiment(
        experiment_root,
        episodes_path=episodes_path,
        candidate_checkpoints_path=checkpoint_path,
    )
    attached, context_provenance = (
        MODULE.verify_embedded_checkpoint_context_audit(
            consolidated,
            provenance=provenance,
        )
    )

    assert provenance["source_grain"] == "checkpoint_candidate"
    assert provenance["canonical_key"] == "checkpoint_candidate_id"
    assert consolidated["checkpoint_candidate_id"].is_unique
    assert len(consolidated) == len(rows)
    assert context_provenance["status"] == "verified"
    assert context_provenance["storage"] == "feature_shard_embedded"
    assert attached["policy_context_eligible"].all()


def test_datetime_metadata_equality_normalizes_resolution_but_not_values():
    canonical = pd.Series(
        pd.to_datetime(
            ["2024-07-08 10:45:00", "2024-07-08 11:45:00"]
        ).to_numpy(dtype="datetime64[us]"),
        name="decision_time_canonical",
    )
    shard = pd.Series(
        pd.to_datetime(
            ["2024-07-08 10:45:00", "2024-07-08 11:45:00"]
        ).to_numpy(dtype="datetime64[ns]"),
        name="decision_time_shard",
    )

    assert MODULE._datetime_metadata_equal(canonical, shard)

    changed = shard.copy()
    changed.iloc[1] += pd.Timedelta(minutes=1)
    assert not MODULE._datetime_metadata_equal(canonical, changed)

    invalid = shard.copy()
    invalid.iloc[0] = pd.NaT
    assert not MODULE._datetime_metadata_equal(invalid, invalid)


def test_entry_validation_allows_only_explicit_pre_cutoff_superset(
    tmp_path,
):
    episodes = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-07-01", "2024-07-02"]),
            "symbol": ["AAA", "BBB"],
            "security_id": [1, 2],
        }
    )
    validation_path = tmp_path / "session_validation.csv"
    validation = pd.DataFrame(
        {
            "date": ["2024-06-28", "2024-07-01", "2024-07-02"],
            "symbol": ["OLD", "AAA", "BBB"],
            "security_id": [9, 1, 2],
            "intraday_structure_status": ["pass", "pass", "pass"],
            "intraday_structure_reason_codes": ["PASS", "PASS", "PASS"],
        }
    )
    validation.to_csv(validation_path, index=False)
    (tmp_path / "summary.json").write_text(
        json.dumps(
            {
                "status": "complete",
                "live_or_order_endpoints_used": False,
                "candidate_sessions": 3,
                "intraday_structure_passed": 3,
            }
        ),
        encoding="utf-8",
    )

    attached, provenance = MODULE.load_verified_entry_validation(
        validation_path,
        episodes,
        evaluation_start_date=pd.Timestamp("2024-07-01"),
    )

    assert attached["nse_entry_validation_eligible"].all()
    assert provenance["complete_evaluated_key_coverage"] is True
    assert provenance["evaluated_key_rows"] == 2
    assert provenance["excluded_pre_cutoff_key_rows"] == 1

    validation.loc[0, "date"] = "2024-07-03"
    validation.to_csv(validation_path, index=False)
    with pytest.raises(
        ValueError,
        match="non-evaluated keys on or after the fair cutoff",
    ):
        MODULE.load_verified_entry_validation(
            validation_path,
            episodes,
            evaluation_start_date=pd.Timestamp("2024-07-01"),
        )


def test_active_schema_excludes_only_undefined_max_window_returns():
    rows = _synthetic_rows(days=4)
    prepared, audit = MODULE.prepare_auditable_features(rows)

    excluded = set(MODULE.STRUCTURALLY_UNAVAILABLE_BASELINE_FEATURES)
    assert excluded == {
        "baseline_direction__history_1m_return_6000_pct",
        "baseline_direction__history_5m_return_1200_pct",
    }
    assert excluded.isdisjoint(MODULE.BASELINE_FEATURES)
    assert "history_1m_rv_6000_pct" in MODULE.BASELINE_FEATURES
    assert "history_1m_range_6000_pct" in MODULE.BASELINE_FEATURES
    assert "history_1m_efficiency_6000" in MODULE.BASELINE_FEATURES
    assert "history_5m_rv_1200_pct" in MODULE.BASELINE_FEATURES
    assert "history_5m_range_1200_pct" in MODULE.BASELINE_FEATURES
    assert "history_5m_efficiency_1200" in MODULE.BASELINE_FEATURES
    assert set(
        audit["structurally_unavailable_baseline_features"]
    ) == excluded
    assert set(
        audit["structurally_unavailable_feature_finite_rows"]
    ) == excluded
    assert "__common_feature_support" in prepared


def test_consolidation_rejects_mixed_shard_fingerprint(tmp_path):
    rows = _synthetic_rows(days=20)
    episodes_path = tmp_path / "episodes.parquet"
    experiment_root = _write_experiment(
        tmp_path, episodes_path, rows
    )
    manifest_path = next(
        experiment_root.rglob("batch=*.manifest.json")
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["experiment_fingerprint"] = "b" * 64
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="mixed experiment fingerprint"):
        MODULE.load_verified_feature_experiment(
            experiment_root, episodes_path=episodes_path
        )


def test_consolidation_rejects_stale_episode_ledger(tmp_path):
    rows = _synthetic_rows(days=20)
    episodes_path = tmp_path / "episodes.parquet"
    experiment_root = _write_experiment(
        tmp_path, episodes_path, rows
    )
    episodes = pd.read_parquet(episodes_path)
    episodes.loc[0, "symbol"] = "CORRECTED_AFTER_FEATURE_RUN"
    episodes.to_parquet(episodes_path, index=False)
    with pytest.raises(ValueError, match="episode SHA"):
        MODULE.load_verified_feature_experiment(
            experiment_root, episodes_path=episodes_path
        )


def test_consolidation_recomputes_experiment_fingerprint(tmp_path):
    rows = _synthetic_rows(days=20)
    episodes_path = tmp_path / "episodes.parquet"
    experiment_root = _write_experiment(
        tmp_path, episodes_path, rows
    )
    experiment_path = experiment_root / "experiment.json"
    experiment = json.loads(
        experiment_path.read_text(encoding="utf-8")
    )
    experiment["path_count"] += 1
    experiment_path.write_text(
        json.dumps(experiment), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="does not match experiment.json"):
        MODULE.load_verified_feature_experiment(
            experiment_root, episodes_path=episodes_path
        )


def test_exact_clock_labels_censor_gap_and_ignore_builder_realized_columns(
    tmp_path,
):
    rows = _synthetic_rows(days=4)
    episodes_path = tmp_path / "episodes.parquet"
    experiment_root = _write_experiment(
        tmp_path, episodes_path, rows
    )
    experiment = json.loads(
        (experiment_root / "experiment.json").read_text(encoding="utf-8")
    )
    minute_root, provenance = MODULE.verify_minute_store(experiment)
    assert provenance["identity_verified"] is True
    tampered = rows.copy()
    tampered["realized_1m_15_direction_pct"] = -999.0
    tampered["realized_1m_15_available"] = 1.0
    tampered["realized_5m_12_direction_pct"] = -999.0
    labels, audit = MODULE.build_exact_clock_direction_labels(
        tampered,
        minute_root=minute_root,
    )
    gap_position = rows.index[
        pd.to_numeric(
            rows["realized_1m_15_available"], errors="coerce"
        ).ne(1)
    ][0]
    assert labels.loc[
        gap_position, "label_short_15m_status"
    ] == "future_grid_gap"
    assert labels.loc[
        gap_position, "label_medium_60m_status"
    ] == "future_grid_gap"
    available_position = rows.index.difference([gap_position])[0]
    decision = pd.Timestamp(rows.loc[available_position, "decision_time"])
    assert labels.loc[
        available_position, "label_medium_60m_end_time"
    ] == decision + pd.Timedelta(minutes=60)
    assert labels.loc[
        available_position, "label_medium_60m_target_bar_time"
    ] == decision + pd.Timedelta(minutes=59)
    assert labels.loc[
        available_position, "label_medium_60m_status"
    ] == "available"
    assert audit["builder_realized_columns_used"] is False
    assert audit["label_engine"] == MODULE.EXACT_CLOCK_LABEL_ENGINE


def test_evaluation_fingerprint_changes_with_seed():
    provenance = {
        "experiment_id": "features-" + "a" * 12,
        "experiment_fingerprint": "a" * 64,
        "episode_sha256": "b" * 64,
    }
    minute = {"minute_store_identity_sha256": "c" * 64}
    entry = {"entry_validation_fingerprint": "d" * 64}
    context = {"context_audit_fingerprint": "e" * 64}
    kwargs = {
        "provenance": provenance,
        "minute_provenance": minute,
        "entry_validation_provenance": entry,
        "context_audit_provenance": context,
        "minimum_move_bps": 0.0,
        "backends": ("logistic",),
        "n_splits": 2,
        "embargo_days": 1.0,
        "min_fit_sessions": 20,
        "min_calibration_sessions": 8,
        "min_validation_sessions": 8,
        "min_test_sessions": 8,
        "evaluation_start_date": pd.Timestamp("2024-07-01"),
    }
    spec_one, fingerprint_one = MODULE.evaluation_specification(
        **kwargs, seed=1
    )
    spec_two, fingerprint_two = MODULE.evaluation_specification(
        **kwargs, seed=2
    )
    assert spec_one["seed"] == 1
    assert spec_two["seed"] == 2
    assert fingerprint_one != fingerprint_two


def test_partial_kronos_feature_row_is_explicitly_outside_common_support():
    rows = _synthetic_rows(days=2)
    rows.loc[2, MODULE.KRONOS_FEATURES[0]] = np.nan
    prepared, audit = MODULE.prepare_auditable_features(rows)
    assert prepared.loc[2, "__common_feature_support"] == False
    assert prepared.loc[
        2, "__common_feature_support_reason"
    ] == "kronos_feature_missing_or_nonfinite"
    assert audit["numeric_imputation_allowed"] is False
    assert audit["common_support_required_for_challenger_selection"] is True


def test_consolidation_rejects_duplicate_episode_across_valid_shards(
    tmp_path,
):
    rows = _synthetic_rows(days=20)
    episodes_path = tmp_path / "episodes.parquet"
    experiment_root = _write_experiment(
        tmp_path, episodes_path, rows
    )
    manifests = sorted(
        experiment_root.rglob("batch=*.manifest.json")
    )
    first_manifest = json.loads(
        manifests[0].read_text(encoding="utf-8")
    )
    second_manifest = json.loads(
        manifests[1].read_text(encoding="utf-8")
    )
    second_data = manifests[1].with_name("batch=0000.parquet")
    second = pd.read_parquet(second_data)
    second.loc[second.index[0], "episode_id"] = first_manifest[
        "episode_ids"
    ][0]
    second.to_parquet(second_data, index=False)
    second_manifest["episode_ids"] = second["episode_id"].astype(str).tolist()
    second_manifest["parquet_sha256"] = _sha(second_data)
    manifests[1].write_text(
        json.dumps(second_manifest), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="duplicated across shards"):
        MODULE.load_verified_feature_experiment(
            experiment_root, episodes_path=episodes_path
        )


def test_end_to_end_evaluation_preserves_unavailable_rows_and_artifacts(
    tmp_path,
):
    rows = _synthetic_rows()
    episodes_path = tmp_path / "episodes.parquet"
    experiment_root = _write_experiment(
        tmp_path, episodes_path, rows
    )
    validation_path = (
        tmp_path / "entry-validation" / "session_validation.csv"
    )
    validation = pd.read_csv(validation_path)
    validation.loc[2, "intraday_structure_status"] = "quarantine"
    validation.loc[2, "intraday_structure_reason_codes"] = (
        "MINUTE_COVERAGE_LOW"
    )
    validation.to_csv(validation_path, index=False)
    validation_summary_path = (
        tmp_path / "entry-validation" / "summary.json"
    )
    validation_summary = json.loads(
        validation_summary_path.read_text(encoding="utf-8")
    )
    validation_summary["intraday_structure_passed"] -= 1
    validation_summary_path.write_text(
        json.dumps(validation_summary), encoding="utf-8"
    )
    context_path = tmp_path / "context-audit" / "context_audit.parquet"
    context = pd.read_parquet(context_path)
    context.loc[3, "context_audit_status"] = "quarantine"
    context.loc[3, "policy_context_eligible"] = False
    context.to_parquet(context_path, index=False)
    context_summary_path = tmp_path / "context-audit" / "summary.json"
    context_summary = json.loads(
        context_summary_path.read_text(encoding="utf-8")
    )
    context_summary["artifacts"]["context_audit_sha256"] = _sha(
        context_path
    )
    context_summary_path.write_text(
        json.dumps(context_summary), encoding="utf-8"
    )
    output = tmp_path / "evaluation"
    summary = MODULE.run_evaluation(
        experiment_root=experiment_root,
        episodes_path=episodes_path,
        entry_validation_path=(
            tmp_path / "entry-validation" / "session_validation.csv"
        ),
        context_audit_path=(
            tmp_path / "context-audit" / "context_audit.parquet"
        ),
        output_root=output,
        backends=("logistic",),
        n_splits=2,
        embargo_days=1,
        min_fit_sessions=20,
        min_calibration_sessions=8,
        min_validation_sessions=8,
        min_test_sessions=8,
        seed=3,
        start_date="2024-07-01",
    )
    assert summary["status"] == "complete_research_only"
    assert summary["episodes"] == len(rows)
    assert summary["oos_rows"] > len(rows) * 2
    assert summary["prediction_join_columns"] == ["episode_id"]
    assert summary["prediction_grain"] == [
        "label_name",
        "evaluation_fold",
        "split_role",
        "episode_id",
    ]
    assert summary["replay_prediction_grain"] == [
        "evaluation_fold",
        "split_role",
        "episode_id",
    ]
    assert summary["live_or_order_endpoints_used"] is False
    expected = {
        "evaluation.json",
        "source_provenance.json",
        "minute_store_provenance.json",
        "entry_validation_provenance.json",
        "context_audit_provenance.json",
        "exact_clock_label_audit.json",
        "feature_audit.json",
        "oos_predictions.parquet",
        "oos_predictions_short_15m.parquet",
        "oos_predictions_medium_60m.parquet",
        "fold_metrics.parquet",
        "reliability.parquet",
        "validation_leaderboard.parquet",
        "metrics.json",
        "summary.json",
    }
    assert expected.issubset(path.name for path in output.iterdir())
    oos = pd.read_parquet(output / "oos_predictions.parquet")
    assert len(oos) == summary["oos_rows"]
    assert not oos.duplicated(
        [
            "label_name",
            "evaluation_fold",
            "split_role",
            "episode_id",
        ]
    ).any()
    folded_roles = oos[oos["evaluation_fold"].notna()].groupby(
        ["label_name", "evaluation_fold"]
    )["split_role"].agg(set)
    assert all(
        {"validation", "test"}.issubset(roles)
        for roles in folded_roles
    )
    scored = oos[oos["score_status"].eq("scored")]
    assert set(scored["split_role"]) == {"validation", "test"}
    assert scored["probability_lower_fit_role"].eq("calibration").all()
    reliability = pd.read_parquet(output / "reliability.parquet")
    assert reliability["probability_lower_fit_role"].eq(
        "calibration"
    ).all()
    first_episode = rows.loc[0, "episode_id"]
    first = oos[oos["episode_id"].eq(first_episode)]
    assert len(first) == 2
    assert first["score_status"].eq("feature_unavailable").all()
    assert first["split_role"].eq("unscored").all()
    unavailable_episode = rows.loc[1, "episode_id"]
    short = oos[
        oos["episode_id"].eq(unavailable_episode)
        & oos["label_name"].eq("short_15m")
    ]
    assert len(short) == 1
    assert short["outcome_status"].eq("future_grid_gap").all()
    assert short["score_status"].eq("label_unavailable").all()
    assert oos["score_status"].eq("scored").any()
    invalid_nse = oos[oos["episode_id"].eq(rows.loc[2, "episode_id"])]
    assert invalid_nse["score_status"].eq(
        "nse_entry_validation_failed"
    ).all()
    invalid_context = oos[
        oos["episode_id"].eq(rows.loc[3, "episode_id"])
    ]
    assert invalid_context["score_status"].eq(
        "context_audit_ineligible"
    ).all()


def test_evaluation_predictions_run_through_historical_replay(tmp_path):
    rows = _synthetic_rows()
    episodes_path = tmp_path / "episodes.parquet"
    experiment_root = _write_experiment(
        tmp_path, episodes_path, rows
    )
    output = tmp_path / "evaluation"
    MODULE.run_evaluation(
        experiment_root=experiment_root,
        episodes_path=episodes_path,
        entry_validation_path=(
            tmp_path / "entry-validation" / "session_validation.csv"
        ),
        context_audit_path=(
            tmp_path / "context-audit" / "context_audit.parquet"
        ),
        output_root=output,
        backends=("logistic",),
        n_splits=2,
        embargo_days=1,
        min_fit_sessions=20,
        min_calibration_sessions=8,
        min_validation_sessions=8,
        min_test_sessions=8,
        seed=5,
        start_date="2024-07-01",
    )
    predictions = pd.read_parquet(
        output / "oos_predictions_short_15m.parquet"
    )
    assert predictions["label_name"].eq("short_15m").all()
    option_labels = (
        predictions[
            [
                "episode_id",
                "symbol",
                "decision_time",
            ]
        ]
        .drop_duplicates("episode_id")
        .reset_index(drop=True)
    )
    option_labels["candidate_id"] = (
        "option|" + option_labels["episode_id"].astype(str)
    )
    option_labels["setup"] = "higher_low"
    option_labels["entry_time"] = pd.to_datetime(
        option_labels["decision_time"]
    ) + pd.Timedelta(minutes=1)
    option_labels["risk_per_lot_rupees"] = 100.0
    option_labels["eligible_for_model_selection"] = True
    option_labels["failure_reason"] = "NONE"
    option_labels["direction_aligned"] = True
    synthetic_hit = pd.Series(
        np.arange(len(option_labels)) % 2 == 0,
        index=option_labels.index,
    )
    for target_r in (1, 2, 3, 4):
        option_labels[f"target_{target_r}r_resolved"] = True
        option_labels[f"target_{target_r}r_hit"] = synthetic_hit
        option_labels[f"target_{target_r}r_exit_time"] = (
            option_labels["entry_time"]
            + pd.Timedelta(minutes=5 * target_r)
        )
        option_labels[f"target_{target_r}r_base_net_r"] = np.where(
            synthetic_hit, 0.5, -1.0
        )
        option_labels[f"target_{target_r}r_net_1p5x_r"] = np.where(
            synthetic_hit, 0.4, -1.1
        )
        option_labels[f"target_{target_r}r_net_2x_r"] = np.where(
            synthetic_hit, 0.3, -1.2
        )
        option_labels[
            f"target_{target_r}r_tick_stress_net_r"
        ] = np.where(synthetic_hit, 0.35, -1.15)
    option_labels = option_labels.drop(columns="decision_time")

    policy = MoverReplayPolicy(
        probability_threshold=0.0,
        top_k=10,
        minimum_ev_r=-1.0,
        expected_cost_r=0.0,
        rr_schedule="adaptive_55_65_75",
        setup_gate="all_aligned",
    )
    result = run_historical_mover_replay(
        predictions,
        option_labels,
        policies=(policy,),
        portfolio_config=PortfolioReplayConfig(
            max_simultaneous_positions=20,
            max_daily_trades=None,
        ),
        search_config=PolicySearchConfig(
            minimum_validation_trades=1,
            minimum_validation_sessions=1,
            minimum_counterfactual_coverage=0.5,
            minimum_mean_session_net_r=-999.0,
            allow_abstain=False,
            minimum_target_calibration_rows=2,
            minimum_target_calibration_sessions=1,
            minimum_target_class_count=1,
            minimum_policy_selection_sessions=1,
            target_calibration_shrinkage=0.0,
        ),
        join_columns=("episode_id",),
        bootstrap_samples=100,
        bootstrap_seed=11,
    )
    assert result.summary["status"] == "historical_research_only"
    assert result.summary["folds"] == 2
    assert result.fold_policies["status"].eq(
        "frozen_on_test"
    ).all()
    assert result.summary["outer_test_candidates"] > 0
    assert result.summary["live_or_broker_api_used"] is False
