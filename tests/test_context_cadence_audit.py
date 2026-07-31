from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import experiments.audit_mover_kronos_contexts as audit_script
from kronos_dhan.context_cadence_audit import (
    ReviewedBarSchedule,
    audit_episode_contexts,
    audit_timeframe_context,
    build_reviewed_bar_schedule,
    legacy_context_sha256,
)
from kronos_dhan.minute_csv import read_security_csv, resample_one_to_five
from kronos_dhan.mover_kronos import contexts_for_decision


CHECKPOINTS = ("09:45", "10:45", "11:45", "12:45", "13:45")


def _coverage(day: str, accepted: int) -> list[dict]:
    return [
        {
            "date": day,
            "checkpoint": checkpoint,
            "accepted": number < accepted,
        }
        for number, checkpoint in enumerate(CHECKPOINTS)
    ]


def _direct_schedule(
    supported: list[pd.Timestamp],
    unsupported: list[pd.Timestamp] | None = None,
) -> ReviewedBarSchedule:
    rows = [
        {
            "date": day,
            "schedule_status": "supported_standard",
            "schedule_reason": "test_supported",
            "accepted_checkpoints": 5,
            "checkpoint_rows": 5,
        }
        for day in supported
    ]
    rows.extend(
        {
            "date": day,
            "schedule_status": "unsupported_special",
            "schedule_reason": "test_unsupported",
            "accepted_checkpoints": 0,
            "checkpoint_rows": 5,
        }
        for day in (unsupported or [])
    )
    return ReviewedBarSchedule(pd.DataFrame(rows))


def _frame(index: pd.DatetimeIndex) -> pd.DataFrame:
    values = np.arange(len(index), dtype=float) + 100.0
    frame = pd.DataFrame(
        {
            "open": values,
            "high": values + 1.0,
            "low": values - 1.0,
            "close": values + 0.25,
            "volume": np.arange(len(index), dtype=float) + 1_000.0,
        },
        index=pd.DatetimeIndex(index, name="time"),
    )
    frame["amount"] = frame["close"] * frame["volume"]
    return frame


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_schedule_marks_only_defensible_standard_clocks_supported():
    days = [
        "2024-03-02",  # Saturday partial disaster-recovery session
        "2024-06-04",  # Weekday with one isolated coverage failure
        "2025-02-01",  # Full Union Budget Saturday session
        "2025-10-21",  # Weekday Muhurat session outside regular checkpoints
    ]
    membership = pd.DataFrame(
        {
            "date": np.repeat(pd.to_datetime(days), 2),
            "symbol": ["A", "B"] * len(days),
        }
    )
    coverage = pd.DataFrame(
        [
            *_coverage("2024-03-02", 2),
            *_coverage("2024-06-04", 4),
            *_coverage("2025-02-01", 5),
            *_coverage("2025-10-21", 0),
        ]
    )
    schedule = build_reviewed_bar_schedule(membership, coverage)
    status = schedule.table.set_index(
        schedule.table["date"].dt.strftime("%Y-%m-%d")
    )["schedule_status"]
    assert status["2024-03-02"] == "unsupported_special"
    assert status["2024-06-04"] == "supported_standard"
    assert status["2025-02-01"] == "supported_standard"
    assert status["2025-10-21"] == "unsupported_special"


@pytest.mark.parametrize("timeframe,minutes", [("1m", 1), ("5m", 5)])
def test_interior_gap_cannot_hide_behind_exact_row_count_and_cutoff(
    timeframe,
    minutes,
):
    days = list(pd.bdate_range("2025-01-01", periods=12))
    schedule = _direct_schedule(days)
    decision = days[-1] + pd.Timedelta(hours=13, minutes=45)
    cutoff = decision - pd.Timedelta(minutes=minutes)
    expected_513 = schedule.expected_context(
        cutoff, timeframe, bars=513
    ).index
    expected = expected_513[-512:]
    assert len(expected) == 512

    # The missing interior bar is replaced by one older row.  The legacy gate
    # sees 512 rows, a unique monotonic index, and the exact final cutoff.
    hidden_index = expected_513.delete(-100)
    assert len(hidden_index) == 512
    assert hidden_index[-1] == cutoff
    actual = _frame(hidden_index)
    result = audit_timeframe_context(
        actual,
        decision_time=decision,
        timeframe=timeframe,
        schedule=schedule,
        recorded_context_hash=legacy_context_sha256(actual),
        recorded_context_status="ready",
    )
    assert result["actual_rows"] == 512
    assert result["actual_last"] == cutoff
    assert result["recorded_hash_matches"]
    assert result["cadence_status"] == "quarantine"
    assert result["missing_expected_bars"] == 1
    assert result["unexpected_bars"] == 1
    assert "EXPECTED_BAR_INDEX_MISMATCH" in result["reason_codes"]


def test_exact_expected_index_and_recorded_hash_pass():
    days = list(pd.bdate_range("2025-01-01", periods=12))
    schedule = _direct_schedule(days)
    decision = days[-1] + pd.Timedelta(hours=13, minutes=45)
    expected = schedule.expected_context(
        decision - pd.Timedelta(minutes=1), "1m"
    ).index
    actual = _frame(expected)
    result = audit_timeframe_context(
        actual,
        decision_time=decision,
        timeframe="1m",
        schedule=schedule,
        recorded_context_hash=legacy_context_sha256(actual),
        recorded_context_status="ready",
    )
    assert result["cadence_status"] == "pass"
    assert result["cadence_matches"]
    assert result["missing_expected_bars"] == 0
    assert result["unexpected_bars"] == 0
    assert result["actual_index_sha256"] == result["expected_index_sha256"]


def test_unsupported_special_session_in_lookback_is_unverifiable():
    base = list(pd.bdate_range("2025-01-01", periods=12))
    unsupported = base[8]
    supported = [day for day in base if day != unsupported]
    schedule = _direct_schedule(supported, [unsupported])
    decision = base[-1] + pd.Timedelta(hours=13, minutes=45)
    expectation = schedule.expected_context(
        decision - pd.Timedelta(minutes=5), "5m"
    )
    assert expectation.status == "unsupported_special_session_in_lookback"
    actual = _frame(expectation.index)
    result = audit_timeframe_context(
        actual,
        decision_time=decision,
        timeframe="5m",
        schedule=schedule,
        recorded_context_hash=legacy_context_sha256(actual),
        recorded_context_status="ready",
    )
    assert result["cadence_status"] == "unverifiable"
    assert unsupported.date().isoformat() in result["unsupported_sessions"]


def test_hash_mismatch_quarantines_even_when_index_is_exact():
    days = list(pd.bdate_range("2025-01-01", periods=12))
    schedule = _direct_schedule(days)
    decision = days[-1] + pd.Timedelta(hours=13, minutes=45)
    expected = schedule.expected_context(
        decision - pd.Timedelta(minutes=1), "1m"
    ).index
    actual = _frame(expected)
    result = audit_timeframe_context(
        actual,
        decision_time=decision,
        timeframe="1m",
        schedule=schedule,
        recorded_context_hash="0" * 64,
        recorded_context_status="ready",
    )
    assert result["cadence_matches"]
    assert result["cadence_status"] == "quarantine"
    assert "RECORDED_CONTEXT_HASH_MISMATCH" in result["reason_codes"]


def test_episode_policy_is_true_only_when_both_timeframes_pass():
    days = list(pd.bdate_range("2025-01-01", periods=12))
    schedule = _direct_schedule(days)
    decision = days[-1] + pd.Timedelta(hours=13, minutes=45)
    contexts = {
        timeframe: _frame(
            schedule.expected_context(
                decision - pd.Timedelta(minutes=minutes),
                timeframe,
            ).index
        )
        for timeframe, minutes in (("1m", 1), ("5m", 5))
    }
    metadata = {
        "feature_status": "complete",
        "context_1m_status": "ready",
        "context_5m_status": "ready",
        "context_1m_sha256": legacy_context_sha256(contexts["1m"]),
        "context_5m_sha256": legacy_context_sha256(contexts["5m"]),
    }
    passed = audit_episode_contexts(
        contexts,
        episode_id="episode",
        security_id=1,
        decision_time=decision,
        schedule=schedule,
        feature_metadata=metadata,
    )
    assert passed["context_audit_status"] == "pass"
    assert passed["policy_context_eligible"]

    metadata["context_5m_sha256"] = "f" * 64
    failed = audit_episode_contexts(
        contexts,
        episode_id="episode",
        security_id=1,
        decision_time=decision,
        schedule=schedule,
        feature_metadata=metadata,
    )
    assert failed["context_audit_status"] == "quarantine"
    assert not failed["policy_context_eligible"]


def test_resumable_cli_pipeline_emits_hashed_one_to_one_artifact(tmp_path):
    minute_root = tmp_path / "minute"
    partition = minute_root / "security_id=1" / "year=2025.csv.gz"
    partition.parent.mkdir(parents=True)
    days = list(pd.bdate_range("2025-01-01", periods=12))
    indexes = [
        pd.date_range(
            day + pd.Timedelta(hours=9, minutes=15),
            day + pd.Timedelta(hours=15, minutes=29),
            freq="1min",
        )
        for day in days
    ]
    index = indexes[0].append(indexes[1:])
    values = np.arange(len(index), dtype=float) / 100.0 + 100.0
    minute_csv = pd.DataFrame(
        {
            "timestamp": index,
            "security_id": 1,
            "exchange_segment": "NSE_EQ",
            "open": values,
            "high": values + 1.0,
            "low": values - 1.0,
            "close": values + 0.25,
            "volume": 1_000.0,
            "source": "test_frozen",
        }
    )
    minute_csv.to_csv(partition, index=False, compression="gzip")
    for name in audit_script.MINUTE_METADATA_FILES:
        (minute_root / name).write_text(
            "{}" if name.endswith(".json") else "test\n",
            encoding="utf-8",
        )

    decision = days[-1] + pd.Timedelta(hours=13, minutes=45)
    episodes_path = tmp_path / "episodes.parquet"
    episodes = pd.DataFrame(
        {
            "episode_id": ["episode-1"],
            "security_id": [1],
            "decision_time": [decision],
        }
    )
    episodes.to_parquet(episodes_path, index=False)

    membership_path = tmp_path / "membership.parquet"
    pd.DataFrame({"date": days, "symbol": "TEST"}).to_parquet(
        membership_path, index=False
    )
    coverage_path = tmp_path / "coverage.parquet"
    pd.DataFrame(
        [
            {
                "date": day,
                "checkpoint": checkpoint,
                "accepted": True,
            }
            for day in days
            for checkpoint in CHECKPOINTS
        ]
    ).to_parquet(coverage_path, index=False)

    one = read_security_csv(minute_root, 1)
    five = resample_one_to_five(one)
    contexts = contexts_for_decision(one, five, decision)
    feature_root = tmp_path / "feature"
    shard_folder = feature_root / "security_id=1"
    shard_folder.mkdir(parents=True)
    fingerprint = "a" * 64
    shard = pd.DataFrame(
        {
            "episode_id": ["episode-1"],
            "security_id": [1],
            "decision_time": [decision],
            "feature_status": ["complete"],
            "context_1m_sha256": [
                legacy_context_sha256(contexts["1m"])
            ],
            "context_1m_status": ["ready"],
            "context_5m_sha256": [
                legacy_context_sha256(contexts["5m"])
            ],
            "context_5m_status": ["ready"],
            "experiment_fingerprint": [fingerprint],
        }
    )
    shard_path = shard_folder / "batch=0000.parquet"
    shard.to_parquet(shard_path, index=False)
    (shard_folder / "batch=0000.manifest.json").write_text(
        json.dumps(
            {
                "experiment_fingerprint": fingerprint,
                "episode_ids": ["episode-1"],
                "rows": 1,
                "parquet_sha256": _sha(shard_path),
            }
        ),
        encoding="utf-8",
    )
    experiment = {
        "experiment_id": "test-feature",
        "experiment_fingerprint": fingerprint,
        "minute_store_identity": audit_script.minute_store_identity(
            minute_root
        ),
        "mover_kronos_sha256": _sha(
            Path(audit_script.ROOT) / "kronos_dhan" / "mover_kronos.py"
        ),
        "minute_csv_sha256": _sha(
            Path(audit_script.ROOT) / "kronos_dhan" / "minute_csv.py"
        ),
    }
    (feature_root / "experiment.json").write_text(
        json.dumps(experiment), encoding="utf-8"
    )
    (feature_root / "summary.json").write_text(
        json.dumps(
            {
                "status": "complete",
                "experiment_fingerprint": fingerprint,
                "episodes_requested": 1,
                "output_rows": 1,
            }
        ),
        encoding="utf-8",
    )

    kwargs = {
        "feature_experiment": feature_root,
        "episodes_path": episodes_path,
        "minute_root": minute_root,
        "membership_path": membership_path,
        "coverage_path": coverage_path,
        "output_root": tmp_path / "audits",
    }
    first = audit_script.run(**kwargs)
    second = audit_script.run(**kwargs)
    assert first["audit_fingerprint"] == second["audit_fingerprint"]
    assert first["episodes"] == 1
    assert first["eligible_episodes"] == 1
    audit_path = Path(first["artifacts"]["context_audit"])
    assert _sha(audit_path) == first["artifacts"]["context_audit_sha256"]
    result = pd.read_parquet(audit_path)
    assert result["episode_id"].tolist() == ["episode-1"]
    assert result["policy_context_eligible"].tolist() == [True]
