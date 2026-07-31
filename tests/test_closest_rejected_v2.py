from __future__ import annotations

import pandas as pd

from kronos_dhan.closest_rejected_v2 import (
    ClosestRejectedV2Config,
    _session_block_bootstrap_ci,
    prepare_closest_rejected_candidates,
    run_closest_rejected_v2,
)
from kronos_dhan.historical_mover_replay import session_block_bootstrap_ci
from kronos_dhan.portfolio_replay import PortfolioReplayConfig


def _row(
    candidate_id: str,
    *,
    checkpoint: str = "09:45",
    symbol: str = "AAA",
    probability_lower: float = 0.49,
    probability: float = 0.51,
    setup: str = "higher_low",
    moneyness: str = "ITM1",
    entry_time: str = "2026-01-05 09:46:00",
    exit_time: str = "2026-01-05 10:00:00",
    net_r: float = 1.0,
    eligible: bool = True,
    portfolio_accepted: bool = False,
) -> dict[str, object]:
    row: dict[str, object] = {
        "evaluation_fold": 1,
        "split_role": "test",
        "date": "2026-01-05",
        "checkpoint": checkpoint,
        "option_candidate_id": candidate_id,
        "symbol": symbol,
        "decision_time": "2026-01-05 " + checkpoint + ":00",
        "entry_time": entry_time,
        "signal_complete_time": entry_time,
        "setup": setup,
        "moneyness_variant": moneyness,
        "merge_status": "both",
        "checkpoint_join_status": "matched",
        "score_status": "scored",
        "probability": probability,
        "probability_lower": probability_lower,
        "direction_aligned": True,
        "forecast_stale_at_setup_entry": False,
        "checkpoint_score_expired_at_setup": False,
        "signal_complete_time_source_conflict": False,
        "eligible_for_model_selection": eligible,
        "failure_reason": "none" if eligible else "future_path_missing",
        "risk_per_lot_rupees": 1000.0,
        "label__feature_selection_rank": 1,
        "label__feature_volume_ratio": 2.0,
        "portfolio_accepted": portfolio_accepted,
    }
    for column in (
        "label__policy_data_eligible",
        "label__data_has_entry_minute",
        "label__data_has_pre_entry_bar",
        "label__data_pre_entry_fresh",
        "label__data_entry_delay_ok",
        "label__liquidity_ok",
        "label__risk_ok",
        "label__risk_structure_stop_ok",
        "label__risk_lot_size_ok",
    ):
        row[column] = True
    for target in (1, 2, 3, 4):
        row[f"label__target_{target}r_resolved"] = eligible
        row[f"label__target_{target}r_exit_time"] = exit_time
        row[f"label__target_{target}r_base_net_r"] = net_r
        row[f"label__target_{target}r_net_1p5x_r"] = net_r - 0.05
        row[f"label__target_{target}r_net_2x_r"] = net_r - 0.10
        row[f"label__target_{target}r_tick_stress_net_r"] = net_r - 0.15
    return row


def _prepare(*rows: dict[str, object]) -> pd.DataFrame:
    return prepare_closest_rejected_candidates(pd.DataFrame(rows))


def test_probability_controls_frozen_reward_target() -> None:
    audit = _prepare(
        _row("low", checkpoint="09:45", probability_lower=0.54),
        _row("high", checkpoint="10:45", probability_lower=0.76),
    ).set_index("option_candidate_id")
    assert audit.at["low", "target_r"] == 4.0
    assert audit.at["high", "target_r"] == 1.0


def test_future_outcome_changes_cannot_change_selection() -> None:
    rows = [
        _row("closer", probability_lower=0.49, net_r=-1.0),
        _row("farther", probability_lower=0.45, net_r=4.0),
    ]
    first = _prepare(*rows)
    rows[0]["label__target_4r_base_net_r"] = 99.0
    rows[1]["label__target_4r_base_net_r"] = -99.0
    second = _prepare(*rows)
    assert first.loc[first["fallback_selected"], "option_candidate_id"].tolist() == ["closer"]
    assert second.loc[second["fallback_selected"], "option_candidate_id"].tolist() == ["closer"]


def test_unavailable_selected_path_is_not_substituted() -> None:
    audit = _prepare(
        _row("closest_missing", probability_lower=0.49, eligible=False),
        _row("available_runner_up", probability_lower=0.45, eligible=True),
    ).set_index("option_candidate_id")
    assert bool(audit.at["closest_missing", "fallback_selected"])
    assert not bool(audit.at["closest_missing", "counterfactual_available"])
    assert not bool(audit.at["available_runner_up", "fallback_selected"])


def test_hard_failures_are_never_selected() -> None:
    stale = _row("stale", probability_lower=0.50)
    stale["forecast_stale_at_setup_entry"] = True
    misaligned = _row("misaligned", probability_lower=0.50)
    misaligned["direction_aligned"] = False
    valid = _row("valid", probability_lower=0.40)
    audit = _prepare(stale, misaligned, valid).set_index("option_candidate_id")
    assert audit.at["stale", "hard_gate_reason"] == "forecast_stale_at_setup_entry"
    assert audit.at["misaligned", "hard_gate_reason"] == "direction_not_aligned"
    assert bool(audit.at["valid", "fallback_selected"])


def test_unmatched_diagnostic_row_may_have_null_option_id() -> None:
    unmatched = _row("placeholder")
    unmatched["option_candidate_id"] = None
    unmatched["merge_status"] = "left_only"
    audit = _prepare(unmatched, _row("valid"))
    assert audit.loc[audit["option_candidate_id"].isna(), "hard_gate_reason"].tolist() == [
        "exact_option_label_missing"
    ]
    assert audit.loc[audit["fallback_selected"], "option_candidate_id"].tolist() == ["valid"]


def test_one_per_checkpoint_and_existing_v1_trade_blocks_fallback() -> None:
    blocked = _row("already", checkpoint="10:45", portfolio_accepted=True)
    runner_up = _row("blocked_runner", checkpoint="10:45")
    audit = _prepare(
        _row("a"),
        _row("b", probability_lower=0.48),
        blocked,
        runner_up,
    )
    selected = audit[audit["fallback_selected"]]
    assert selected["option_candidate_id"].tolist() == ["a"]
    assert selected.groupby(["evaluation_fold", "date", "checkpoint"]).size().max() == 1


def test_itm1_wins_an_exact_causal_tie() -> None:
    audit = _prepare(
        _row("atm", moneyness="ATM"),
        _row("itm", moneyness="ITM1"),
    )
    assert audit.loc[audit["fallback_selected"], "option_candidate_id"].tolist() == ["itm"]


def test_portfolio_capacity_and_cooldown_remain_enforced() -> None:
    rows = pd.DataFrame(
        [
            _row("first", symbol="AAA", checkpoint="09:45", exit_time="2026-01-05 10:00:00"),
            _row(
                "second",
                symbol="AAA",
                checkpoint="10:45",
                entry_time="2026-01-05 10:46:00",
                exit_time="2026-01-05 11:10:00",
            ),
        ]
    )
    result = run_closest_rejected_v2(
        rows,
        horizon_label="test",
        config=ClosestRejectedV2Config(bootstrap_samples=100),
        portfolio_config=PortfolioReplayConfig(max_simultaneous_positions=5),
    )
    assert result.summary["fallback_signals"] == 2
    assert result.portfolio.summary["accepted_count"] == 1
    assert result.rejected["decision_reason"].tolist() == ["same_symbol_reentry_cooldown"]
    assert result.summary["live_trading_authorized"] is False
    assert result.summary["order_endpoints_authorized"] is False


def test_vectorized_bootstrap_matches_v1_reference() -> None:
    accepted = pd.DataFrame(
        {
            "entry_time": pd.to_datetime(
                ["2026-01-05 10:00", "2026-01-05 11:00", "2026-01-06 10:00"]
            ),
            "stressed_net_r": [1.0, -0.5, 2.0],
            "stressed_net_pnl_rupees": [100.0, -50.0, 200.0],
        }
    )
    sessions = pd.to_datetime(["2026-01-05", "2026-01-06", "2026-01-07"])
    reference = session_block_bootstrap_ci(
        accepted, all_sessions=sessions, samples=100, seed=19
    )
    vectorized = _session_block_bootstrap_ci(
        accepted, all_sessions=sessions, samples=100, seed=19
    )
    pd.testing.assert_frame_equal(vectorized, reference)
