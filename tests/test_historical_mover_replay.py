import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from experiments.historical_mover_portfolio_replay import (
    _recover_frozen_terminal_lineage,
    audit_historical_replay_inputs,
    load_policy_grid,
    write_historical_replay_artifacts,
)
from kronos_dhan.historical_mover_replay import (
    DEFAULT_PROMOTION_GATE_CONFIG,
    MoverReplayPolicy,
    PolicySearchConfig,
    all_candidate_selection_attribution,
    combine_global_trial_inventory,
    deflated_probabilistic_sharpe,
    merge_checkpoint_predictions_and_option_labels,
    merge_direction_predictions_and_option_labels,
    prepare_policy_rows,
    probability_rr_schedule,
    run_historical_mover_replay,
    validate_global_trial_inventory,
)
from kronos_dhan.historical_option_dataset import LABEL_ENGINE_VERSION
from kronos_dhan.portfolio_replay import PortfolioReplayConfig


def test_reduced_terminal_summary_recovers_only_hash_bound_lineage(
    tmp_path,
    monkeypatch,
):
    labels = tmp_path / "manifest.parquet"
    labels.write_bytes(b"terminal-labels")
    plan_summary = tmp_path / "plan-summary.json"
    lineage = {
        "status": "plan_only",
        "plan_only": True,
        "setup_ledger_final": True,
        "full_history_confirmed": True,
        "full_history_scope_verified": True,
        "selection_filters_active": False,
        "max_events": None,
        "event_cap": None,
        "events_requested": 2,
        "source_setup_events_total": 2,
        "source_setup_event_ids_unique": 2,
        "rows_emitted": 4,
        "moneyness_variant_count": 2,
    }
    plan_summary.write_text(json.dumps(lineage), encoding="utf-8")
    freeze = {
        "freeze_id": "freeze",
        "payload_sha256": "f" * 64,
        "artifacts": {
            "plan_manifest": {"sha256": "m" * 64},
            "plan_summary": {
                "path": str(plan_summary),
                "sha256": hashlib.sha256(
                    plan_summary.read_bytes()
                ).hexdigest(),
            },
        },
        "manifest_audit": {
            "final": True,
            "rows": 4,
            "setup_events": 2,
            "checks": {"all_bound": True},
        },
    }
    monkeypatch.setattr(
        "experiments.historical_mover_portfolio_replay."
        "verify_frozen_plan",
        lambda _: freeze,
    )
    terminal = {
        "status": "complete",
        "freeze_id": "freeze",
        "frozen_plan_audit": str(tmp_path / "freeze.json"),
        "frozen_plan_manifest_sha256": "m" * 64,
        "manifest_parquet": str(labels),
        "manifest_parquet_sha256": hashlib.sha256(
            labels.read_bytes()
        ).hexdigest(),
        "rows": 4,
        "label_variants_requested": 4,
        "label_variants_processed": 4,
    }

    enriched, provenance = _recover_frozen_terminal_lineage(
        terminal,
        labels_path=labels.resolve(),
    )

    assert enriched["setup_ledger_final"] is True
    assert enriched["events_requested"] == 2
    assert enriched["rows_emitted"] == 4
    assert provenance["source"] == "hash_bound_frozen_plan_summary"

    terminal["rows"] = 3
    with pytest.raises(ValueError, match="does not prove"):
        _recover_frozen_terminal_lineage(
            terminal,
            labels_path=labels.resolve(),
        )


def _artifacts(
    *,
    validation_outcomes=(-0.5, 1.0, 0.5, -0.25, 1.2, 0.8),
    test_outcomes=(1.0, -0.5, 1.5),
    candidates=("A", "B"),
):
    prediction_rows = []
    label_rows = []
    sessions = {
        "validation": pd.bdate_range(
            "2026-01-05", periods=len(validation_outcomes)
        ),
        "test": pd.bdate_range(
            "2026-01-19", periods=len(test_outcomes)
        ),
    }
    for role, days in sessions.items():
        outcomes = (
            validation_outcomes if role == "validation" else test_outcomes
        )
        for day_number, day in enumerate(days):
            for symbol_number, symbol in enumerate(candidates):
                candidate_id = (
                    f"{role}|{day.date()}|{symbol}"
                )
                decision = day + pd.Timedelta(hours=9, minutes=45)
                probability = 0.85 - symbol_number * 0.25
                prediction_rows.append(
                    {
                        "candidate_id": candidate_id,
                        "evaluation_fold": 1,
                        "split_role": role,
                        "score_status": "scored",
                        "probability": probability,
                        "probability_lower": probability - 0.05,
                        "horizon_minutes": 15,
                        "decision_time": decision,
                        "date": day,
                        "checkpoint": "09:45",
                        "symbol": symbol,
                    }
                )
                high_outcome = float(outcomes[day_number])
                net_r = (
                    high_outcome if symbol_number == 0 else -1.5
                )
                label_row = {
                        "candidate_id": candidate_id,
                        "symbol": symbol,
                        "setup": (
                            "higher_low"
                            if symbol_number == 0
                            else "opening_drive"
                        ),
                        "entry_time": decision
                        + pd.Timedelta(minutes=15),
                        "risk_per_lot_rupees": 100.0,
                        "eligible_for_model_selection": True,
                        "failure_reason": "NONE",
                        "direction_aligned": True,
                    }
                for target in (1, 2, 3, 4):
                    label_row[f"target_{target}r_resolved"] = True
                    label_row[f"target_{target}r_hit"] = net_r > 0
                    label_row[f"target_{target}r_exit_time"] = (
                        decision
                        + pd.Timedelta(hours=1, minutes=target)
                    )
                    label_row[f"target_{target}r_base_net_r"] = net_r
                    label_row[f"target_{target}r_net_1p5x_r"] = net_r - 0.10
                    label_row[f"target_{target}r_net_2x_r"] = net_r - 0.20
                    label_row[f"target_{target}r_tick_stress_net_r"] = (
                        net_r - 0.15
                    )
                label_rows.append(label_row)
    return pd.DataFrame(prediction_rows), pd.DataFrame(label_rows)


def _policies():
    return (
        MoverReplayPolicy(
            probability_threshold=0.50,
            top_k=1,
            minimum_ev_r=0.0,
            expected_cost_r=0.05,
            rr_schedule="adaptive_55_65_75",
            cost_scenario="base",
        ),
        MoverReplayPolicy(
            probability_threshold=0.0,
            top_k=2,
            minimum_ev_r=-2.0,
            expected_cost_r=0.05,
            rr_schedule="adaptive_55_65_75",
            cost_scenario="base",
        ),
    )


def _search(**overrides):
    values = {
        "minimum_target_calibration_rows": 2,
        "minimum_target_calibration_sessions": 1,
        "minimum_target_class_count": 1,
        "minimum_policy_selection_sessions": 1,
        "target_calibration_shrinkage": 0.0,
    }
    values.update(overrides)
    return PolicySearchConfig(**values)


def _with_frozen_option_probabilities(
    rows: pd.DataFrame,
    values: pd.Series | list[float] | None = None,
) -> pd.DataFrame:
    out = rows.copy()
    probability = (
        pd.Series(values, index=out.index, dtype=float)
        if values is not None
        else pd.to_numeric(out["probability_lower"], errors="coerce")
    )
    for target in (1, 2, 3, 4):
        out[f"option_p_hit_{target}r"] = probability
        out[f"option_p_hit_{target}r_source"] = "test_frozen"
    return out


def test_validation_policy_is_frozen_when_test_outcomes_change(tmp_path):
    predictions, labels = _artifacts()
    config = PortfolioReplayConfig(
        max_simultaneous_positions=5,
        max_daily_trades=None,
    )
    original = run_historical_mover_replay(
        predictions,
        labels,
        policies=_policies(),
        portfolio_config=config,
        search_config=_search(),
        bootstrap_samples=100,
    )
    changed = labels.copy()
    test_ids = changed["candidate_id"].str.startswith("test|")
    for target in (1, 2, 3, 4):
        changed.loc[test_ids, f"target_{target}r_base_net_r"] *= -7
        changed.loc[test_ids, f"target_{target}r_hit"] = ~changed.loc[
            test_ids, f"target_{target}r_hit"
        ]
    rerun = run_historical_mover_replay(
        predictions,
        changed,
        policies=_policies(),
        portfolio_config=config,
        search_config=_search(),
        bootstrap_samples=100,
    )

    assert (
        original.fold_policies.loc[0, "policy_id"]
        == rerun.fold_policies.loc[0, "policy_id"]
    )
    assert original.fold_policies.loc[0, "top_k"] == 1
    assert original.test_selected["symbol"].unique().tolist() == ["A"]
    assert original.summary["validation_policy_variants_tried"] == 2
    assert original.summary["validation_policy_evaluations_tried"] == 2
    partition = original.validation_partition_audit
    calibration_dates = partition.loc[
        partition["validation_subrole"].eq("target_calibration"), "date"
    ]
    selection_dates = partition.loc[
        partition["validation_subrole"].eq("policy_selection"), "date"
    ]
    assert calibration_dates.max() < selection_dates.min()
    assert original.summary[
        "directional_probability_used_as_option_hit_probability"
    ] is False
    assert original.summary["required_minimum_daily_trades"] == 3
    assert original.summary["outer_test_sessions_with_1_trade"] == 3
    assert (
        original.summary[
            "outer_test_sessions_below_required_trade_cadence"
        ]
        == 3
    )
    assert original.summary["promotion_verdict"] == "REJECT"
    assert original.summary["live_promotion_authorized"] is False
    required_promotion_gates = {
        "base_cost_total_net_r_positive",
        "base_cost_total_net_pnl_positive",
        "tick_stress_total_net_r_positive",
        "session_bootstrap_mean_net_r_ci_low_positive",
        "signal_option_label_coverage",
            "input_full_history_scope_verified",
            "forecast_stale_setup_rejection",
        "outer_test_fold_overlap_check",
        "validation_chronological_partition",
        "validation_selected_fold_fraction",
        "downstream_deflated_sharpe_probability",
            "global_trial_inventory_search_adjustment",
            "global_search_adjusted_probability",
        "maximum_drawdown_pct",
        "minimum_outer_test_trades",
        "minimum_outer_test_traded_sessions",
        "minimum_outer_test_sessions",
        "minimum_daily_trade_cadence",
    }
    assert set(original.promotion_gates["gate"]) == required_promotion_gates
    assert DEFAULT_PROMOTION_GATE_CONFIG.maximum_drawdown_pct == 10.0
    assert (
        DEFAULT_PROMOTION_GATE_CONFIG.minimum_deflated_sharpe_probability
        == 0.95
    )
    assert DEFAULT_PROMOTION_GATE_CONFIG.minimum_outer_test_trades == 100
    assert original.option_hit_calibration_audit["status"].eq(
        "fitted_all_aligned"
    ).all()
    assert set(
        original.option_hit_calibration_evaluation["evaluation_role"]
    ) == {"policy_selection", "outer_test"}
    assert original.option_hit_calibration_evaluation["status"].eq(
        "ok"
    ).all()
    columns = [f"option_p_hit_{target}r" for target in (1, 2, 3, 4)]
    pd.testing.assert_frame_equal(
        original.test_diagnostics[columns],
        rerun.test_diagnostics[columns],
    )
    assert set(original.breakdowns) == {
        "checkpoint",
        "session",
        "symbol",
        "setup",
        "moneyness",
    }
    assert set(original.cost_stress_diagnostics["scenario"]) == {
        "base",
        "1p5x",
        "2x",
        "tick_stress",
    }
    assert len(original.setup_counterfactuals) == (
        4 * len(original.test_diagnostics)
    )
    assert len(original.all_candidate_selection_attribution) == len(
        original.test_diagnostics
    )
    assert original.all_candidate_selection_attribution[
        "post_selection_outcomes_used_for_ranking"
    ].eq(False).all()
    assert (
        original.setup_counterfactuals[
            "was_frozen_policy_target"
        ].sum()
        == len(original.test_selected)
    )
    write_historical_replay_artifacts(
        original,
        tmp_path,
        policies=_policies(),
    )
    inventory = json.loads(
        (tmp_path / "policy_trial_inventory.json").read_text()
    )
    adjustment = json.loads(
        (tmp_path / "search_adjusted_sharpe.json").read_text()
    )
    assert inventory["unique_policy_variants"] == 2
    assert inventory["fold_policy_evaluations"] == 2
    assert adjustment["policy_variants_tried"] == 2
    assert (tmp_path / "test_individual_setup_counterfactuals.parquet").exists()
    assert (
        tmp_path / "test_all_candidate_selection_attribution.parquet"
    ).exists()
    assert (tmp_path / "validation_chronological_partition.parquet").exists()
    assert (tmp_path / "option_hit_calibration_audit.parquet").exists()
    assert (tmp_path / "option_hit_calibration_evaluation.parquet").exists()
    assert (tmp_path / "test_trade_cadence_by_session.parquet").exists()
    assert (tmp_path / "promotion_gates.parquet").exists()


def test_top_k_and_capacity_rejections_remain_distinct():
    predictions, labels = _artifacts(candidates=("A", "B", "C"))
    policy = MoverReplayPolicy(
        probability_threshold=0.0,
        top_k=2,
        minimum_ev_r=-2.0,
        expected_cost_r=0.0,
        rr_schedule="adaptive_55_65_75",
    )
    result = run_historical_mover_replay(
        predictions,
        labels,
        policies=(policy,),
        portfolio_config=PortfolioReplayConfig(
            max_simultaneous_positions=1,
            max_daily_trades=None,
        ),
        search_config=_search(allow_abstain=False),
        bootstrap_samples=100,
    )
    test = result.test_diagnostics

    assert test["policy_signal"].sum() == 6
    assert test["portfolio_accepted"].sum() == 3
    assert (test["final_reason"] == "outside_top_k").sum() == 3
    assert (
        test["final_reason"] == "simultaneous_position_cap"
    ).sum() == 3
    checkpoint = result.breakdowns["checkpoint"].iloc[0]
    assert checkpoint["portfolio_accepted"] == 3
    assert checkpoint["capacity_rejected"] == 3


def test_losing_validation_grid_abstains_and_forces_no_test_trade():
    predictions, labels = _artifacts(
        validation_outcomes=(-1.0, -0.5, -1.5, -0.25),
    )
    policy = MoverReplayPolicy(
        probability_threshold=0.70,
        top_k=1,
        minimum_ev_r=0.0,
        expected_cost_r=0.0,
        rr_schedule="adaptive_55_65_75",
    )
    result = run_historical_mover_replay(
        predictions,
        labels,
        policies=(policy,),
        portfolio_config=PortfolioReplayConfig(max_daily_trades=None),
        search_config=_search(allow_abstain=True),
        bootstrap_samples=100,
    )

    assert result.fold_policies.loc[0, "status"] == "validation_abstain"
    assert result.test_selected.empty
    assert result.test_accepted.empty
    assert result.portfolio.accepted.empty
    assert set(result.test_rejected["final_reason"]) == {
        "validation_abstain"
    }
    assert result.bootstrap_ci["status"].eq("no_trades").all()
    assert result.search_adjusted_sharpe["status"] == "unavailable"


def test_episode_join_can_expand_one_prediction_to_multiple_setup_labels():
    predictions = pd.DataFrame(
        [
            {
                "episode_id": "E1",
                "candidate_id": "prediction-E1",
                "evaluation_fold": 1,
                "split_role": "test",
                "score_status": "scored",
                    "probability": 0.7,
                    "probability_lower": 0.6,
                    "horizon_minutes": 15,
                "decision_time": pd.Timestamp("2026-01-05 09:45"),
                "date": pd.Timestamp("2026-01-05"),
                "checkpoint": "09:45",
                "symbol": "ABC",
            }
        ]
    )
    labels = pd.DataFrame(
        [
            {
                "episode_id": "E1",
                "candidate_id": f"option-{setup}",
                "symbol": "ABC",
                "setup": setup,
                "entry_time": pd.Timestamp("2026-01-05 10:00"),
                "risk_per_lot_rupees": 100,
                "eligible_for_model_selection": True,
                "failure_reason": "NONE",
            }
            for setup in ("higher_low", "vwap_reclaim")
        ]
    )
    merged = merge_direction_predictions_and_option_labels(
        predictions,
        labels,
        join_columns=("episode_id",),
    )

    assert len(merged) == 2
    assert set(merged["option_candidate_id"]) == {
        "option-higher_low",
        "option-vwap_reclaim",
    }
    assert merged["probability_lower"].eq(0.6).all()


def test_forecast_validity_boundary_passes_and_later_setup_abstains():
    predictions, labels = _artifacts(
        validation_outcomes=(1.0,),
        test_outcomes=(1.0,),
        candidates=("A", "B"),
    )
    decisions = pd.to_datetime(predictions["decision_time"])
    labels.loc[0, "entry_time"] = decisions.iloc[0] + pd.Timedelta(
        minutes=15
    )
    labels.loc[1, "entry_time"] = decisions.iloc[1] + pd.Timedelta(
        minutes=15, seconds=1
    )
    merged = merge_direction_predictions_and_option_labels(
        predictions,
        labels,
    )
    boundary = merged[
        merged["option_candidate_id"].eq(labels.loc[0, "candidate_id"])
    ].iloc[0]
    stale = merged[
        merged["option_candidate_id"].eq(labels.loc[1, "candidate_id"])
    ].iloc[0]
    assert bool(boundary["forecast_stale_at_setup_entry"]) is False
    assert boundary["score_status"] == "scored"
    assert boundary["forecast_valid_until"] == boundary["entry_time"]
    assert bool(stale["forecast_stale_at_setup_entry"]) is True
    assert stale["score_status"] == "forecast_stale_at_setup_entry"
    assert stale["source_prediction_score_status"] == "scored"


def test_checkpoint_scores_join_asof_and_expire_at_frozen_60m_boundary():
    predictions = pd.DataFrame(
        [
            {
                "checkpoint_candidate_id": checkpoint_id,
                "episode_id": "E1",
                "candidate_id": f"direction-{checkpoint_id}",
                "evaluation_fold": 1,
                "split_role": "test",
                "score_status": "scored",
                "probability": probability,
                "probability_lower": probability - 0.05,
                "horizon_minutes": 60,
                "decision_time": decision,
                "date": pd.Timestamp("2026-01-05"),
                "checkpoint": decision.strftime("%H:%M"),
                "symbol": "ABC",
            }
            for checkpoint_id, decision, probability in (
                ("CP1", pd.Timestamp("2026-01-05 09:45"), 0.60),
                ("CP2", pd.Timestamp("2026-01-05 10:45"), 0.80),
            )
        ]
    )
    completion_times = {
        "before-refresh": pd.Timestamp("2026-01-05 10:44:59"),
        "at-refresh": pd.Timestamp("2026-01-05 10:45:00"),
        "ttl-boundary": pd.Timestamp("2026-01-05 11:45:00"),
        "ttl-expired": pd.Timestamp("2026-01-05 11:45:01"),
    }
    labels = pd.DataFrame(
        [
            {
                "episode_id": "E1",
                "candidate_id": candidate_id,
                "symbol": "ABC",
                "setup": "higher_low",
                "signal_complete_time": completed,
                "entry_time": completed,
                "risk_per_lot_rupees": 100,
                "eligible_for_model_selection": True,
                "failure_reason": "NONE",
            }
            for candidate_id, completed in completion_times.items()
        ]
    )

    merged = merge_checkpoint_predictions_and_option_labels(
        predictions,
        labels,
    ).set_index("option_candidate_id")

    assert merged.loc[
        "before-refresh", "matched_checkpoint_candidate_id"
    ] == "CP1"
    assert merged.loc[
        "at-refresh", "matched_checkpoint_candidate_id"
    ] == "CP2"
    assert merged.loc[
        "ttl-boundary", "matched_checkpoint_candidate_id"
    ] == "CP2"
    assert merged.loc["before-refresh", "probability_lower"] == pytest.approx(
        0.55
    )
    assert merged.loc["at-refresh", "probability_lower"] == pytest.approx(
        0.75
    )
    assert not bool(
        merged.loc[
            "ttl-boundary", "checkpoint_score_expired_at_setup"
        ]
    )
    assert merged.loc["ttl-boundary", "score_status"] == "scored"
    assert bool(
        merged.loc["ttl-expired", "checkpoint_score_expired_at_setup"]
    )
    assert (
        merged.loc["ttl-expired", "score_status"]
        == "checkpoint_score_expired_at_setup"
    )
    assert merged.loc["ttl-expired", "score_ttl_minutes"] == 60


def test_checkpoint_join_fails_closed_before_first_checkpoint():
    predictions = pd.DataFrame(
        [
            {
                "checkpoint_candidate_id": "CP1",
                "episode_id": "E1",
                "evaluation_fold": 1,
                "split_role": "test",
                "score_status": "scored",
                "probability": 0.7,
                "probability_lower": 0.6,
                "horizon_minutes": 60,
                "decision_time": pd.Timestamp("2026-01-05 09:45"),
                "date": pd.Timestamp("2026-01-05"),
                "checkpoint": "09:45",
                "symbol": "ABC",
            }
        ]
    )
    labels = pd.DataFrame(
        [
            {
                "episode_id": "E1",
                "candidate_id": "too-early",
                "symbol": "ABC",
                "setup": "higher_low",
                "signal_complete_time": pd.Timestamp(
                    "2026-01-05 09:44:59"
                ),
                "entry_time": pd.Timestamp("2026-01-05 09:45"),
                "risk_per_lot_rupees": 100,
                "eligible_for_model_selection": True,
                "failure_reason": "NONE",
            }
        ]
    )

    merged = merge_checkpoint_predictions_and_option_labels(
        predictions,
        labels,
    )
    label_row = merged[
        merged["option_candidate_id"].eq("too-early")
    ].iloc[0]

    assert label_row["merge_status"] == "right_only"
    assert (
        label_row["checkpoint_join_status"]
        == "no_causal_checkpoint_at_or_before_signal_completion"
    )
    assert pd.isna(label_row["probability_lower"])


def test_unmatched_warmup_checkpoints_get_unique_nonnull_audit_ids():
    predictions = pd.DataFrame(
        [
            {
                "checkpoint_candidate_id": checkpoint_id,
                "episode_id": "E1",
                "evaluation_fold": np.nan,
                "split_role": "unscored",
                "score_status": "warmup_unscored",
                "probability": np.nan,
                "probability_lower": np.nan,
                "horizon_minutes": 60,
                "decision_time": decision,
                "date": pd.Timestamp("2026-01-05"),
                "checkpoint": decision.strftime("%H:%M"),
                "symbol": "ABC",
            }
            for checkpoint_id, decision in (
                ("CP1", pd.Timestamp("2026-01-05 09:45")),
                ("CP2", pd.Timestamp("2026-01-05 10:45")),
            )
        ]
    )
    labels = pd.DataFrame(
        columns=[
            "episode_id",
            "candidate_id",
            "symbol",
            "setup",
            "signal_complete_time",
            "entry_time",
            "risk_per_lot_rupees",
            "eligible_for_model_selection",
            "failure_reason",
        ]
    )

    merged = merge_checkpoint_predictions_and_option_labels(
        predictions,
        labels,
    )
    audit_ids = merged["prediction_candidate_id"]

    assert audit_ids.notna().all()
    assert audit_ids.is_unique
    assert audit_ids.str.contains(
        "__checkpoint_without_setup__|unscored|unscored|",
        regex=False,
    ).all()
    assert merged["checkpoint_join_status"].eq(
        "prediction_without_setup_match"
    ).all()
    assert merged["score_status"].eq("warmup_unscored").all()


def test_probability_rr_schedule_boundaries_are_monotone():
    schedule = probability_rr_schedule("adaptive_55_65_75")
    probabilities = pd.Series(
        [0.00, 0.549999, 0.55, 0.649999, 0.65, 0.749999, 0.75, 1.00]
    )
    targets = schedule.targets_for(probabilities).astype(int).tolist()

    assert targets == [4, 4, 3, 3, 2, 2, 1, 1]
    assert all(
        left >= right for left, right in zip(targets, targets[1:])
    )


def test_dynamic_target_selects_matching_fixed_strike_label_without_peeking():
    predictions, labels = _artifacts()
    merged = merge_direction_predictions_and_option_labels(
        predictions,
        labels,
    )
    rows = merged[merged["split_role"].eq("validation")].head(4).copy()
    rows["probability_lower"] = [0.54, 0.55, 0.65, 0.75]
    rows = _with_frozen_option_probabilities(
        rows, [0.54, 0.55, 0.65, 0.75]
    )
    for target in (1, 2, 3, 4):
        rows[f"label__target_{target}r_base_net_r"] = target * 10.0
    policy = MoverReplayPolicy(
        probability_threshold=0.50,
        top_k=10,
        minimum_ev_r=-1.0,
        expected_cost_r=0.0,
        rr_schedule="adaptive_55_65_75",
        setup_gate="all_aligned",
    )
    prepared = prepare_policy_rows(rows, policy)

    assert prepared["target_r"].astype(int).tolist() == [4, 3, 2, 1]
    assert prepared["counterfactual_net_r"].tolist() == [
        40.0,
        30.0,
        20.0,
        10.0,
    ]
    # Changing realised labels cannot change the probability-derived target.
    changed = rows.copy()
    for target in (1, 2, 3, 4):
        changed[f"label__target_{target}r_base_net_r"] *= -100
    rerun = prepare_policy_rows(changed, policy)
    assert rerun["target_r"].tolist() == prepared["target_r"].tolist()


def test_setup_gate_is_frozen_and_exhaustion_is_diagnostic_only():
    predictions, labels = _artifacts(candidates=("A", "B"))
    merged = merge_direction_predictions_and_option_labels(
        predictions,
        labels,
    )
    rows = merged[merged["split_role"].eq("test")].head(2).copy()
    rows.loc[rows.index[0], "setup"] = "higher_low"
    rows.loc[rows.index[1], "setup"] = "exhaustion_reversal"
    rows = _with_frozen_option_probabilities(rows)
    policy = MoverReplayPolicy(
        probability_threshold=0.0,
        top_k=10,
        minimum_ev_r=-2.0,
        expected_cost_r=0.0,
        rr_schedule="adaptive_55_65_75",
        setup_gate="pullback_structure",
    )
    prepared = prepare_policy_rows(rows, policy)

    assert prepared.iloc[0]["policy_gate_reason"] == "policy_pass"
    assert (
        prepared.iloc[1]["policy_gate_reason"]
        == "opposing_direction_diagnostic"
    )
    assert prepared.iloc[1]["counterfactual_available"]
    prepared["portfolio_accepted"] = False
    prepared["portfolio_net_r"] = np.nan
    attribution = all_candidate_selection_attribution(prepared)
    assert bool(
        attribution.iloc[1]["exhaustion_reversal_diagnostic"]
    )
    assert (
        attribution.iloc[1]["selection_attribution"]
        == "exhaustion_reversal_diagnostic"
    )


def test_historical_label_alignment_schema_is_canonicalized():
    predictions, labels = _artifacts()
    labels = labels.drop(columns="direction_aligned")
    labels["policy_direction_eligible"] = True
    labels.loc[0, "policy_direction_eligible"] = False
    merged = merge_direction_predictions_and_option_labels(
        predictions,
        labels,
    )
    row = merged[
        merged["option_candidate_id"].eq(labels.loc[0, "candidate_id"])
    ].copy()
    row = _with_frozen_option_probabilities(row)
    policy = MoverReplayPolicy(
        probability_threshold=0.0,
        top_k=10,
        minimum_ev_r=-2.0,
        expected_cost_r=0.0,
        rr_schedule="adaptive_55_65_75",
        setup_gate="all_aligned",
    )
    prepared = prepare_policy_rows(row, policy)

    assert prepared.iloc[0]["direction_aligned"] == False  # noqa: E712
    assert (
        prepared.iloc[0]["policy_gate_reason"]
        == "opposing_direction_diagnostic"
    )


def test_later_validation_hit_labels_cannot_refit_option_calibrator():
    predictions, labels = _artifacts()
    config = PortfolioReplayConfig(max_daily_trades=None)
    original = run_historical_mover_replay(
        predictions,
        labels,
        policies=_policies(),
        portfolio_config=config,
        search_config=_search(),
        bootstrap_samples=100,
    )
    selection_ids = set(
        original.validation_partition_audit.loc[
            original.validation_partition_audit[
                "validation_subrole"
            ].eq("policy_selection"),
            "option_candidate_id",
        ].astype(str)
    )
    changed = labels.copy()
    selection_mask = changed["candidate_id"].astype(str).isin(selection_ids)
    for target in (1, 2, 3, 4):
        changed.loc[selection_mask, f"target_{target}r_hit"] = ~changed.loc[
            selection_mask, f"target_{target}r_hit"
        ]
    rerun = run_historical_mover_replay(
        predictions,
        changed,
        policies=_policies(),
        portfolio_config=config,
        search_config=_search(),
        bootstrap_samples=100,
    )

    audit_columns = [
        "probability_column",
        "setup_gate",
        "moneyness_variant",
        "target_r",
        "status",
        "x_thresholds_json",
        "y_thresholds_json",
        "smoothed_base_rate",
        "isotonic_weight",
    ]
    pd.testing.assert_frame_equal(
        original.option_hit_calibration_audit[audit_columns],
        rerun.option_hit_calibration_audit[audit_columns],
    )
    probability_columns = [
        f"option_p_hit_{target}r" for target in (1, 2, 3, 4)
    ]
    pd.testing.assert_frame_equal(
        original.test_diagnostics[probability_columns],
        rerun.test_diagnostics[probability_columns],
    )


def test_missing_target_hit_labels_fail_closed_with_explicit_abstention():
    predictions, labels = _artifacts()
    hit_columns = [
        f"target_{target}r_hit" for target in (1, 2, 3, 4)
    ]
    result = run_historical_mover_replay(
        predictions,
        labels.drop(columns=hit_columns),
        policies=_policies(),
        portfolio_config=PortfolioReplayConfig(max_daily_trades=None),
        search_config=_search(),
        bootstrap_samples=100,
    )

    assert result.fold_policies["status"].eq("validation_abstain").all()
    assert result.fold_policies["abstain_reason"].eq(
        "option_hit_calibration_unavailable"
    ).all()
    assert result.option_hit_calibration_audit["status"].eq(
        "unavailable"
    ).all()
    assert result.option_hit_calibration_audit[
        "fit_failure_reason"
    ].eq("target_hit_label_missing").all()
    assert result.test_accepted.empty


def test_atm_and_itm1_are_separate_validation_selected_policy_trials():
    predictions, base_labels = _artifacts()
    predictions = predictions.copy()
    predictions["episode_id"] = predictions["candidate_id"]
    variants = []
    for moneyness in ("ATM", "ITM1"):
        labels = base_labels.copy()
        labels["episode_id"] = labels["candidate_id"]
        labels["candidate_id"] = (
            labels["candidate_id"]
            + "|moneyness="
            + moneyness.lower()
        )
        labels["moneyness_variant"] = moneyness
        if moneyness == "ITM1":
            validation_selection = labels["episode_id"].str.startswith(
                "validation|"
            ) & labels["episode_id"].str.contains(
                r"2026-01-(?:0[89]|1[2])", regex=True
            )
            for target in (1, 2, 3, 4):
                labels.loc[
                    validation_selection,
                    f"target_{target}r_base_net_r",
                ] = -2.0
        variants.append(labels)
    option_labels = pd.concat(variants, ignore_index=True)
    policies = tuple(
        MoverReplayPolicy(
            probability_threshold=0.0,
            top_k=1,
            minimum_ev_r=-2.0,
            expected_cost_r=0.0,
            cost_scenario="base",
            moneyness_variant=moneyness,
        )
        for moneyness in ("ATM", "ITM1")
    )
    result = run_historical_mover_replay(
        predictions,
        option_labels,
        policies=policies,
        portfolio_config=PortfolioReplayConfig(max_daily_trades=None),
        search_config=_search(allow_abstain=False),
        join_columns=("episode_id",),
        bootstrap_samples=100,
    )

    assert set(result.policy_leaderboard["moneyness_variant"]) == {
        "ATM",
        "ITM1",
    }
    assert result.fold_policies.loc[0, "moneyness_variant"] == "ATM"
    assert set(result.test_diagnostics["moneyness_variant"]) == {
        "ATM",
        "ITM1",
    }
    selected = result.test_diagnostics[result.test_diagnostics["policy_signal"]]
    assert selected["moneyness_variant"].eq("ATM").all()
    assert set(
        result.option_hit_calibration_audit["moneyness_variant"]
    ) == {"ATM", "ITM1"}


def test_default_grid_stays_small_and_counts_schedule_setup_trials():
    policies = load_policy_grid(None)

    assert len(policies) == 320
    assert len({policy.policy_id for policy in policies}) == 320
    assert {policy.top_k for policy in policies} == {2, 3, 5, 10}
    assert {policy.cost_scenario for policy in policies} == {
        "tick_stress"
    }
    assert {policy.rr_schedule for policy in policies} == {
        "adaptive_55_65_75",
        "adaptive_60_70_80",
    }
    assert {policy.setup_gate for policy in policies} == {
        "all_aligned",
        "pullback_structure",
        "opening",
        "vwap",
        "direct_mover_continuation",
    }
    assert {policy.moneyness_variant for policy in policies} == {
        "ATM",
        "ITM1",
    }


def test_global_trial_inventory_is_hashed_and_validatable():
    directional_inventory = {
        "schema": 1,
        "status": "complete_research_only",
        "evaluation_fingerprint": "e" * 64,
        "evaluation_start_date": "2024-07-01",
        "fair_kronos_evaluation_cutoff_verified": True,
        "unique_upstream_variant_count": 2,
        "variant_fold_evaluations": 4,
        "labels_and_horizons_searched": [
            {"label_name": "medium_60m", "horizon_minutes": 60}
        ],
        "backends_requested": ["logistic"],
        "feature_tiers_searched": [
            "mover_history",
            "baseline_plus_kronos",
        ],
        "variants": [
            {
                "label_name": "medium_60m",
                "horizon_minutes": 60,
                "candidate": "mover_history_logistic",
                "tier": "mover_history",
                "backend": "logistic",
            },
            {
                "label_name": "medium_60m",
                "horizon_minutes": 60,
                "candidate": "baseline_plus_kronos_logistic",
                "tier": "baseline_plus_kronos",
                "backend": "logistic",
            },
        ],
    }
    directional_inventory["inventory_sha256"] = hashlib.sha256(
        json.dumps(
            directional_inventory,
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
    ).hexdigest()
    policies = _policies()
    combined = combine_global_trial_inventory(
        directional_inventory=directional_inventory,
        policies=policies,
        selected_directional_horizon="medium_60m",
        outer_folds=(1, 2),
        prediction_sha256="a" * 64,
        option_label_sha256="b" * 64,
    )
    verified, valid, failure = validate_global_trial_inventory(
        combined,
        policies=policies,
        outer_folds=(1, 2),
    )
    assert valid is True
    assert failure is None
    assert verified["status"] == "verified"
    assert verified["combined_search_path_count"] == 4
    assert len(verified["inventory_sha256"]) == 64


def test_cli_input_audit_rejects_partial_label_manifest(tmp_path):
    prediction_root = tmp_path / "predictions"
    label_root = tmp_path / "labels"
    prediction_root.mkdir()
    label_root.mkdir()
    prediction_path = prediction_root / "oos_predictions_medium_60m.parquet"
    label_path = label_root / "manifest.parquet"
    pd.DataFrame(
        {
            "episode_id": ["E1", "E2"],
            "label_name": ["medium_60m", "medium_60m"],
            "evaluation_fold": [1, 1],
            "split_role": ["validation", "test"],
            "score_status": ["scored", "scored"],
            "horizon_minutes": [60, 60],
            "policy_context_eligible": [True, True],
            "context_audit_status": ["pass", "pass"],
            "nse_entry_validation_eligible": [True, True],
                "source_common_feature_support": [True, True],
                "prediction_source_grain": [
                    "first_entry_episode",
                    "first_entry_episode",
                ],
                "prediction_canonical_key": [
                    "episode_id",
                    "episode_id",
                ],
        }
    ).to_parquet(prediction_path, index=False)
    label_audit_rows = []
    for setup_number, episode_id in enumerate(("E1", "E2"), start=1):
        for moneyness in ("ATM", "ITM1"):
            label_audit_rows.append(
                {
                    "candidate_id": (
                        f"C{setup_number}|moneyness={moneyness.lower()}"
                    ),
                    "setup_candidate_id": f"C{setup_number}",
                    "episode_id": episode_id,
                    "moneyness_variant": moneyness,
                    "input_fingerprint": (
                        f"fingerprint-{setup_number}-{moneyness}"
                    ),
                    "fingerprint_scope": "full_option_path",
                    "label_engine_version": LABEL_ENGINE_VERSION,
                    "cost_model_policy": "synthetic_test_policy",
                    "label_config_json": '{"entry_offset": 0}',
                    "cost_model_json": '{"brokerage": 20}',
                    "policy_data_eligible": True,
                    "historical_only": True,
                    "orders_or_live_quotes_used": False,
                }
            )
    pd.DataFrame(label_audit_rows).to_parquet(label_path, index=False)
    leaderboard_path = prediction_root / "validation_leaderboard.parquet"
    pd.DataFrame(
        {
            "label_name": ["medium_60m"],
            "fold": [1],
            "candidate": ["side_time_base_rate"],
            "tier": ["side_time_base_rate"],
            "backend": ["side_time_rate"],
            "status": ["ok"],
        }
    ).to_parquet(leaderboard_path, index=False)
    evaluation_fingerprint = "e" * 64
    minute_fingerprint = "a" * 64
    entry_fingerprint = "b" * 64
    context_fingerprint = "c" * 64
    directional_inventory_path = (
        prediction_root / "directional_trial_inventory.json"
    )
    directional_inventory = {
        "schema": 1,
        "status": "complete_research_only",
        "evaluation_fingerprint": evaluation_fingerprint,
        "evaluation_start_date": "2024-07-01",
        "fair_kronos_evaluation_cutoff_verified": True,
        "label_engine": "exact_clock_one_minute_v1",
        "builder_realized_columns_used": False,
        "minute_store_identity_sha256": minute_fingerprint,
        "entry_validation_fingerprint": entry_fingerprint,
        "context_audit_fingerprint": context_fingerprint,
        "common_support_challenger_selection_verified": True,
        "labels_and_horizons_searched": [
            {
                "label_name": "medium_60m",
                "horizon_minutes": 60,
            }
        ],
        "folds": [{"label_name": "medium_60m", "fold": 1}],
        "validation_leaderboard_sha256": hashlib.sha256(
            leaderboard_path.read_bytes()
        ).hexdigest(),
    }
    directional_inventory["inventory_sha256"] = hashlib.sha256(
        json.dumps(
            directional_inventory,
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
    ).hexdigest()
    directional_inventory_path.write_text(
        json.dumps(directional_inventory)
    )
    (prediction_root / "summary.json").write_text(
        json.dumps(
            {
                "status": "complete_research_only",
                "evaluation_fingerprint": evaluation_fingerprint,
                "evaluation_start_date": "2024-07-01",
                "kronos_pretraining_end_date": "2024-06-30",
                "fair_kronos_evaluation_cutoff_verified": True,
                "label_engine": "exact_clock_one_minute_v1",
                "builder_realized_columns_used": False,
                "minute_store_identity_sha256": minute_fingerprint,
                "entry_validation_fingerprint": entry_fingerprint,
                "entry_validation_status": "verified",
                "context_audit_fingerprint": context_fingerprint,
                "context_audit_status": "verified",
                "common_support_challenger_selection_verified": True,
                    "numeric_imputation_allowed": False,
                    "canonical_source_grain": "first_entry_episode",
                    "canonical_key": "episode_id",
                    "prediction_join_columns": ["episode_id"],
                "directional_trial_inventory_sha256": (
                    directional_inventory["inventory_sha256"]
                ),
                "artifacts": {
                    "oos_predictions_by_label": {
                        "medium_60m": str(prediction_path)
                    },
                    "directional_trial_inventory": str(
                        directional_inventory_path
                    ),
                    "validation_leaderboard": str(leaderboard_path),
                },
            }
        )
    )
    label_summary_path = label_root / "summary.json"
    label_summary = {
        "status": "complete",
        "setup_ledger_final": True,
        "label_engine_version": LABEL_ENGINE_VERSION,
        "full_history_confirmed": True,
        "full_history_scope_verified": True,
        "selection_filters_active": False,
        "max_events": None,
        "event_cap": None,
        "events_requested": 2,
        "source_setup_events_total": 2,
        "source_setup_event_ids_unique": 2,
        "events_processed": 2,
        "label_variants_requested": 4,
        "label_variants_processed": 4,
        "rows_emitted": 4,
        "moneyness_variants": ["ATM", "ITM1"],
        "moneyness_variant_count": 2,
    }
    label_summary_path.write_text(json.dumps(label_summary))

    _, _, audit = audit_historical_replay_inputs(
        prediction_path,
        label_path,
    )
    assert audit["directional_horizon"] == "medium_60m"
    label_summary["full_history_scope_verified"] = False
    label_summary_path.write_text(json.dumps(label_summary))
    with pytest.raises(ValueError, match="capped or filtered"):
        audit_historical_replay_inputs(prediction_path, label_path)
    label_summary["full_history_scope_verified"] = True
    label_summary["status"] = "paused_network_budget"
    label_summary_path.write_text(json.dumps(label_summary))
    with pytest.raises(ValueError, match="not complete"):
        audit_historical_replay_inputs(prediction_path, label_path)


def test_deflated_sharpe_reports_available_or_explicit_reason():
    available = deflated_probabilistic_sharpe(
        test_session_net_r=pd.Series(
            [0.2, -0.1, 0.4, 0.0, 0.3, -0.05, 0.25]
        ),
        validation_trial_sharpes=pd.Series(
            [0.10, 0.20, -0.05, 0.30, 0.15]
        ),
        policy_variants_tried=5,
        policy_evaluations_tried=15,
    )
    unavailable = deflated_probabilistic_sharpe(
        test_session_net_r=pd.Series([0.0, 0.0, 0.0]),
        validation_trial_sharpes=pd.Series([0.1, 0.2]),
        policy_variants_tried=2,
        policy_evaluations_tried=2,
    )

    assert available["status"] == "available"
    assert 0 <= available["probabilistic_sharpe_vs_zero"] <= 1
    assert 0 <= available["deflated_sharpe_probability"] <= 1
    assert available["policy_variants_tried"] == 5
    assert unavailable["status"] == "unavailable"
    assert (
        unavailable["unavailable_reason"]
        == "zero_or_invalid_test_session_variance"
    )
