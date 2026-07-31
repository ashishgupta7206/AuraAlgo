from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

from experiments.freeze_mover_option_plan import (
    FREEZE_AUDIT_VERSION,
    _all_setups_have_expected_variants,
    _canonical_bytes,
    verify_frozen_plan,
)
from experiments.supervise_frozen_mover_option_history import (
    ACQUISITION_ORDER,
    SUPERVISOR_VERSION,
    _load_plan_frame,
    _exclusive_process_lock,
    _open_progress,
    _record_finalized,
    _verify_progress_prefix,
    rehydrate_plan,
    validate_smokes_against_frozen_plan,
)
from kronos_dhan.historical_option_dataset import (
    COST_MODEL_POLICY,
    LABEL_ENGINE_VERSION,
    HistoricalOptionEpisodePlan,
)
from kronos_dhan.option_costs import OptionCostModel
from kronos_dhan.option_counterfactual import (
    LongOptionLabelConfig,
    OptionLabelCandidate,
)


def _plan() -> HistoricalOptionEpisodePlan:
    candidate = OptionLabelCandidate(
        candidate_id="SETUP|moneyness=atm",
        symbol="ABC",
        signal_time=pd.Timestamp("2023-01-05 10:00"),
        signal_complete_time=pd.Timestamp("2023-01-05 10:05"),
        thesis_side="gainer",
        setup="higher_low",
        structure_stop=95.0,
        declared_direction="call",
        features={"volume_ratio": 2.0},
    )
    return HistoricalOptionEpisodePlan(
        candidate=candidate,
        security_id=123,
        underlying_entry_time=pd.Timestamp("2023-01-05 10:06"),
        underlying_entry_open=101.0,
        prior_underlying_time=pd.Timestamp("2023-01-05 10:05"),
        prior_underlying_close=100.0,
        request_start=pd.Timestamp("2023-01-05").date(),
        request_end_exclusive=pd.Timestamp("2023-01-07").date(),
        contract_metadata={
            "expiry": "2023-01-25T00:00:00",
            "front_expiry": "2023-01-25T00:00:00",
            "expiry_code": 1,
            "strike_interval": 5.0,
            "lot_size": 100,
        },
        source_event_direction="call",
        underlying_path_fingerprint="u" * 64,
        input_fingerprint="f" * 64,
        moneyness_variant="ATM",
        episode_id="E",
        label_engine_version=LABEL_ENGINE_VERSION,
        label_config=asdict(
            LongOptionLabelConfig(
                call_entry_offset=0,
                put_entry_offset=0,
            )
        ),
        cost_model=asdict(OptionCostModel()),
    )


def test_variant_tuple_audit_compares_each_setup_as_one_scalar():
    variants = pd.Series(
        {
            "SETUP-A": ("ATM", "ITM1"),
            "SETUP-B": ("ATM", "ITM1"),
            "SETUP-C": ("ATM", "ITM1"),
        }
    )

    assert _all_setups_have_expected_variants(
        variants,
        ("ATM", "ITM1"),
    )
    variants.loc["SETUP-C"] = ("ATM",)
    assert not _all_setups_have_expected_variants(
        variants,
        ("ATM", "ITM1"),
    )
    assert isinstance(
        _all_setups_have_expected_variants(
            variants.iloc[:2],
            ("ATM", "ITM1"),
        ),
        bool,
    )


def test_frozen_acquisition_order_defers_only_recent_planned_tail(
    tmp_path: Path,
):
    manifest = tmp_path / "manifest.parquet"
    pd.DataFrame(
        [
            {
                "candidate_id": "OLD-A",
                "archive_status": "planned",
                "request_end_exclusive": "2026-07-20",
            },
            {
                "candidate_id": "RECENT-A",
                "archive_status": "planned",
                "request_end_exclusive": "2026-07-29",
            },
            {
                "candidate_id": "DIAGNOSTIC",
                "archive_status": "diagnostic_no_fetch",
                "request_end_exclusive": None,
            },
            {
                "candidate_id": "OLD-B",
                "archive_status": "planned",
                "request_end_exclusive": "2026-07-27",
            },
            {
                "candidate_id": "RECENT-B",
                "archive_status": "planned",
                "request_end_exclusive": "2026-07-28",
            },
        ]
    ).to_parquet(manifest, index=False)
    freeze = {
        "manifest_audit": {"rows": 5},
        "artifacts": {"plan_manifest": {"path": str(manifest)}},
    }

    ordered = _load_plan_frame(freeze)

    assert ordered["candidate_id"].tolist() == [
        "OLD-A",
        "DIAGNOSTIC",
        "OLD-B",
        "RECENT-A",
        "RECENT-B",
    ]
    assert ordered.attrs["acquisition_order_audit"] == {
        "version": ACQUISITION_ORDER,
        "archive_maturity_calendar_days": 3,
        "latest_request_end_exclusive": "2026-07-29",
        "recent_tail_cutoff_exclusive": "2026-07-27",
        "deferred_recent_rows": 2,
        "nondeferred_rows": 3,
        "identity_set_preserved": True,
        "archive_maturity_gate_unchanged": True,
    }


def test_frozen_plan_parquet_round_trip_rehydrates_without_planning(
    tmp_path: Path,
):
    plan = _plan()
    row = {
        **plan.to_dict(),
        "candidate_id": plan.candidate.candidate_id,
        "setup_candidate_id": "SETUP",
        "archive_status": "planned",
        "cost_model_policy": COST_MODEL_POLICY,
    }
    path = tmp_path / "plan.parquet"
    pd.DataFrame([row]).to_parquet(path, index=False)

    restored = rehydrate_plan(pd.read_parquet(path).iloc[0].to_dict())

    assert restored == plan
    assert restored.option_type == "CALL"
    assert restored.entry_offset == 0


def test_progress_cursor_is_contiguous_and_binds_immutable_label(
    tmp_path: Path,
):
    plan_frame = pd.DataFrame(
        [
            {
                "candidate_id": "A",
                "input_fingerprint": "fa",
            },
            {
                "candidate_id": "B",
                "input_fingerprint": "fb",
            },
        ]
    )
    database = tmp_path / "progress.sqlite3"
    label = tmp_path / "label.json"
    label.write_text('{"ok": true}\n', encoding="utf-8")
    connection = _open_progress(
        database,
        freeze_id="freeze",
        plan_manifest_sha256="manifest",
        total_rows=2,
    )
    try:
        _record_finalized(
            connection,
            work_index=0,
            candidate_id="A",
            input_fingerprint="fa",
            archive_status="diagnostic_no_fetch",
            label_path=None,
        )
        _record_finalized(
            connection,
            work_index=1,
            candidate_id="B",
            input_fingerprint="fb",
            archive_status="complete",
            label_path=label,
        )
        connection.commit()
        assert _verify_progress_prefix(connection, plan_frame) == 2

        label.write_text('{"ok": false}\n', encoding="utf-8")
        with pytest.raises(ValueError, match="immutable label changed"):
            _verify_progress_prefix(connection, plan_frame)
    finally:
        connection.close()


def test_supervisor_lock_rejects_a_second_runner_and_releases(
    tmp_path: Path,
):
    lock_path = tmp_path / "supervisor.lock"
    with _exclusive_process_lock(lock_path):
        with pytest.raises(RuntimeError, match="another frozen-plan"):
            with _exclusive_process_lock(lock_path):
                pass
    with _exclusive_process_lock(lock_path):
        pass


def _smoke_summary(
    setup_id: str,
    *,
    option_type: str,
    expiry_roll_rows: int,
) -> dict:
    return {
        "status": "complete",
        "plan_only": False,
        "max_events": 1,
        "full_history_confirmed": False,
        "selection_filters_active": True,
        "selection_setup_candidate_id": setup_id,
        "setup_ledger_final": True,
        "historical_endpoint_only": True,
        "orders_or_live_quotes_used": False,
        "label_variants_processed": 2,
        "label_variants_requested": 2,
        "archive_status_counts": {"complete": 2},
        "path_labeled_rows": 2,
        "moneyness_variants": ["ATM", "ITM1"],
        "option_type_counts": {option_type: 2},
        "expiry_roll_label_rows": expiry_roll_rows,
        "events_source_sha256": "events",
        "membership_source_sha256": "membership",
        "setup_summary_sha256": "setups",
        "minute_manifest_sha256": "minutes",
        "label_engine_version": "engine",
        "cost_model_policy": "costs",
        "source_setup_events_total": 100,
        "processing_order": "security_local",
    }


def test_reviewed_smokes_must_match_frozen_plan_fingerprints(
    tmp_path: Path,
):
    plan_rows = []
    for setup_id, fingerprint in (("CALL-ID", "call"), ("PUT-ID", "put")):
        for variant in ("ATM", "ITM1"):
            plan_rows.append(
                {
                    "setup_candidate_id": setup_id,
                    "candidate_id": (
                        f"{setup_id}|moneyness={variant.lower()}"
                    ),
                    "moneyness_variant": variant,
                    "input_fingerprint": f"{fingerprint}-{variant}",
                }
            )
    plan_frame = pd.DataFrame(plan_rows)
    selection = {
        "status": "selected",
        "plan_manifest_sha256": "manifest-hash",
        "maximum_network_requests_per_case": 28,
        "cases": [
            {"setup_candidate_id": "CALL-ID"},
            {"setup_candidate_id": "PUT-ID"},
        ],
    }
    selection_path = tmp_path / "selected.json"
    selection_path.write_text(json.dumps(selection), encoding="utf-8")
    summaries = []
    for setup_id, option_type, roll in (
        ("CALL-ID", "CALL", 0),
        ("PUT-ID", "PUT", 2),
    ):
        root = tmp_path / setup_id
        root.mkdir()
        summary_path = root / "summary.json"
        summary_path.write_text(
            json.dumps(
                _smoke_summary(
                    setup_id,
                    option_type=option_type,
                    expiry_roll_rows=roll,
                )
            ),
            encoding="utf-8",
        )
        plan_frame[
            plan_frame["setup_candidate_id"].eq(setup_id)
        ][["candidate_id", "input_fingerprint"]].to_parquet(
            root / "manifest.parquet",
            index=False,
        )
        summaries.append(summary_path)
    freeze = {
        "artifacts": {
            "plan_manifest": {"sha256": "manifest-hash"},
        }
    }

    audit = validate_smokes_against_frozen_plan(
        freeze=freeze,
        selected_smoke_cases_path=selection_path,
        smoke_summary_paths=summaries,
        plan_frame=plan_frame,
    )

    assert audit["checks"]["smoke_fingerprints_match_frozen_plan_exactly"]
    smoke = pd.read_parquet(
        summaries[0].parent / "manifest.parquet"
    )
    smoke.loc[0, "input_fingerprint"] = "drift"
    smoke.to_parquet(
        summaries[0].parent / "manifest.parquet",
        index=False,
    )
    with pytest.raises(ValueError, match="binding failed"):
        validate_smokes_against_frozen_plan(
            freeze=freeze,
            selected_smoke_cases_path=selection_path,
            smoke_summary_paths=summaries,
            plan_frame=plan_frame,
        )


def test_frozen_audit_verifier_fails_on_any_bound_file_drift(
    tmp_path: Path,
):
    artifact = tmp_path / "manifest.parquet"
    data = tmp_path / "events.parquet"
    code = tmp_path / "builder.py"
    for path, content in (
        (artifact, b"artifact"),
        (data, b"data"),
        (code, b"code"),
    ):
        path.write_bytes(content)

    def record(path: Path) -> dict:
        return {
            "path": str(path),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "bytes": len(path.read_bytes()),
        }

    payload = {
        "freeze_audit_version": FREEZE_AUDIT_VERSION,
        "created_at": "2026-07-29T00:00:00+05:30",
        "status": "frozen",
        "manifest_audit": {"final": True},
        "artifacts": {"plan_manifest": record(artifact)},
        "data_sources": {"events": record(data)},
        "code_sources": {"builder": record(code)},
        "historical_endpoint_only": True,
        "orders_or_live_quotes_used": False,
    }
    digest = hashlib.sha256(_canonical_bytes(payload)).hexdigest()
    payload["payload_sha256"] = digest
    payload["freeze_id"] = digest[:24]
    audit_path = tmp_path / "freeze.json"
    audit_path.write_text(json.dumps(payload), encoding="utf-8")

    assert verify_frozen_plan(audit_path)["freeze_id"] == digest[:24]
    code.write_bytes(b"changed")
    with pytest.raises(ValueError, match="provenance drift"):
        verify_frozen_plan(audit_path)


def test_frozen_supervisor_source_has_no_order_or_live_route():
    source = (
        Path(__file__).resolve().parents[1]
        / "experiments"
        / "supervise_frozen_mover_option_history.py"
    ).read_text(encoding="utf-8")
    forbidden = (
        ".place_order(",
        ".modify_order(",
        ".cancel_order(",
        ".positions(",
        ".funds(",
        ".market_quote(",
    )
    assert all(token not in source for token in forbidden)
    assert SUPERVISOR_VERSION.startswith("frozen_plan_")
