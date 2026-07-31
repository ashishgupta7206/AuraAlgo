from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from experiments.build_mover_checkpoint_kronos_features import (
    _completed_checkpoint_batch,
    prepare_checkpoint_candidates,
)
from experiments.build_mover_kronos_features import _sha256_file


def _checkpoint_rows() -> pd.DataFrame:
    rows = []
    day = pd.Timestamp("2024-07-01")
    for rank in range(1, 11):
        side = "loser" if rank <= 5 else "gainer"
        symbol = f"STOCK{rank:02d}"
        checkpoint = "09:45"
        candidate_id = f"2024-07-01|{checkpoint}|{symbol}"
        rows.append(
            {
                "date": day,
                "checkpoint": checkpoint,
                "decision_time": day + pd.Timedelta(hours=9, minutes=45),
                "episode_id": f"2024-07-01|{symbol}|09:45",
                "checkpoint_candidate_id": candidate_id,
                "candidate_key": candidate_id,
                "symbol": symbol,
                "first_checkpoint": checkpoint,
                "first_side": side,
                "first_rank": rank if rank <= 5 else rank - 5,
                "first_return_pct": float(rank),
                "desired_direction": "put" if side == "loser" else "call",
                "desired_sign": -1 if side == "loser" else 1,
                "in_accumulated_pool": True,
                "in_exact_current_ten": True,
                "candidate_cohort": "exact_current_ten",
                "new_this_checkpoint": True,
                "current_rank": rank if rank <= 5 else rank - 5,
                "current_return_pct": float(rank),
                "exact_current_count": 10,
                "accumulated_count": 10,
                "security_id": rank,
            }
        )
    return pd.DataFrame(rows)


def test_prepare_checkpoint_candidates_freezes_key_and_cutoff() -> None:
    prepared = prepare_checkpoint_candidates(
        _checkpoint_rows(),
        source_sha256="a" * 64,
        expected_count=10,
    )
    assert len(prepared) == 10
    assert prepared["checkpoint_candidate_id"].is_unique
    assert prepared["canonical_id"].equals(
        prepared["checkpoint_candidate_id"]
    )
    assert prepared["source_row_fingerprint"].str.len().eq(64).all()
    assert prepared["decision_time"].min() == pd.Timestamp(
        "2024-07-01 09:45"
    )


def test_prepare_checkpoint_candidates_rejects_duplicate_key() -> None:
    frame = _checkpoint_rows()
    frame.loc[1, "checkpoint_candidate_id"] = frame.loc[
        0, "checkpoint_candidate_id"
    ]
    with pytest.raises(ValueError, match="globally unique"):
        prepare_checkpoint_candidates(
            frame,
            source_sha256="b" * 64,
            expected_count=10,
        )


def test_prepare_checkpoint_candidates_rejects_non_frozen_cutoff() -> None:
    with pytest.raises(ValueError, match="frozen at 2024-07-01"):
        prepare_checkpoint_candidates(
            _checkpoint_rows(),
            start_date="2024-07-02",
            source_sha256="c" * 64,
            expected_count=10,
        )


def test_completed_checkpoint_batch_checks_canonical_order(
    tmp_path: Path,
) -> None:
    fingerprint = "d" * 64
    ids = ["2024-07-01|09:45|A", "2024-07-01|09:45|B"]
    data_path = tmp_path / "batch=0000.parquet"
    manifest_path = tmp_path / "batch=0000.manifest.json"
    pd.DataFrame(
        {
            "checkpoint_candidate_id": ids,
            "experiment_fingerprint": [fingerprint, fingerprint],
            "source_row_fingerprint": ["1" * 64, "2" * 64],
            "policy_context_eligible": [True, False],
        }
    ).to_parquet(data_path, index=False)
    manifest_path.write_text(
        json.dumps(
            {
                "experiment_fingerprint": fingerprint,
                "checkpoint_candidate_ids": ids,
                "canonical_ids": ids,
                "parquet_sha256": _sha256_file(data_path),
            }
        ),
        encoding="utf-8",
    )
    assert _completed_checkpoint_batch(
        data_path,
        manifest_path,
        ids,
        fingerprint,
    )
    assert not _completed_checkpoint_batch(
        data_path,
        manifest_path,
        list(reversed(ids)),
        fingerprint,
    )
