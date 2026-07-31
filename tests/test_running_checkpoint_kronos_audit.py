from __future__ import annotations

import json

from experiments.audit_running_checkpoint_kronos import (
    summary_state_matches_prefix,
)


def test_summary_state_allows_partial_without_summary(tmp_path) -> None:
    assert summary_state_matches_prefix(
        tmp_path / "summary.json",
        completed_batches=100,
        expected_batch_count=5_190,
        completed_rows=800,
        expected_row_count=40_631,
        experiment_fingerprint="frozen",
    )


def test_summary_state_requires_exact_terminal_scope(tmp_path) -> None:
    path = tmp_path / "summary.json"
    path.write_text(
        json.dumps(
            {
                "status": "complete",
                "output_rows": 40_631,
                "unique_checkpoint_candidate_ids": 40_631,
                "experiment_fingerprint": "frozen",
                "live_or_order_endpoints_used": False,
            }
        ),
        encoding="utf-8",
    )
    assert summary_state_matches_prefix(
        path,
        completed_batches=5_190,
        expected_batch_count=5_190,
        completed_rows=40_631,
        expected_row_count=40_631,
        experiment_fingerprint="frozen",
    )
    assert not summary_state_matches_prefix(
        path,
        completed_batches=5_189,
        expected_batch_count=5_190,
        completed_rows=40_623,
        expected_row_count=40_631,
        experiment_fingerprint="frozen",
    )
