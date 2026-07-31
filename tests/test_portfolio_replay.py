import pandas as pd
import pytest

from kronos_dhan.portfolio_replay import (
    PortfolioReplayConfig,
    replay_candidate_portfolio,
)


def _candidate(
    candidate_id,
    symbol,
    entry,
    exit_,
    *,
    ev=0.3,
    probability=0.6,
    rank=1,
    risk=100.0,
    net_r=1.0,
    transaction_cost=0.0,
    slippage=0.0,
):
    entry = pd.Timestamp(entry)
    return {
        "candidate_id": candidate_id,
        "symbol": symbol,
        "decision_time": entry - pd.Timedelta(minutes=1),
        "entry_time": entry,
        "exit_time": pd.Timestamp(exit_),
        "net_r": net_r,
        "calibrated_probability": probability,
        "calibrated_ev_r": ev,
        "selection_rank": rank,
        "risk_rupees": risk,
        "base_transaction_cost_rupees": transaction_cost,
        "base_slippage_rupees": slippage,
    }


def test_overlap_symbol_and_daily_caps_have_explicit_reasons():
    rows = [
        _candidate("a", "AAA", "2026-01-05 10:00", "2026-01-05 10:30", ev=0.9),
        _candidate("b", "AAA", "2026-01-05 10:00", "2026-01-05 10:40", ev=0.8),
        _candidate("c", "BBB", "2026-01-05 10:00", "2026-01-05 10:30", ev=0.7),
        _candidate("d", "CCC", "2026-01-05 10:00", "2026-01-05 10:20", ev=0.6),
        _candidate(
            "e",
            "CCC",
            "2026-01-05 10:30",
            "2026-01-05 11:00",
            ev=0.5,
            risk=50.0,
        ),
        _candidate(
            "f",
            "DDD",
            "2026-01-05 10:31",
            "2026-01-05 11:00",
            ev=0.4,
            risk=10.0,
        ),
    ]
    result = replay_candidate_portfolio(
        pd.DataFrame(rows),
        config=PortfolioReplayConfig(
            max_simultaneous_positions=2,
            max_positions_per_symbol=1,
            max_daily_trades=3,
            max_daily_risk_rupees=300.0,
        ),
    )

    decisions = result.decisions.set_index("candidate_id")
    assert decisions.loc["a", "decision_reason"] == "accepted"
    assert decisions.loc["b", "decision_reason"] == "per_symbol_position_cap"
    assert decisions.loc["c", "decision_reason"] == "accepted"
    assert decisions.loc["d", "decision_reason"] == "simultaneous_position_cap"
    # Both 10:00 positions exit exactly at 10:30, so they no longer consume
    # capacity when e enters.
    assert decisions.loc["e", "decision_reason"] == "accepted"
    assert decisions.loc["e", "active_positions_before"] == 0
    assert decisions.loc["f", "decision_reason"] == "daily_trade_cap"
    assert result.accepted["candidate_id"].tolist() == ["a", "c", "e"]


def test_daily_risk_cap_can_skip_large_candidate_and_accept_next_one():
    rows = [
        _candidate(
            "first",
            "AAA",
            "2026-01-05 10:00",
            "2026-01-05 10:10",
            ev=0.9,
            risk=100.0,
        ),
        _candidate(
            "too_large",
            "BBB",
            "2026-01-05 10:15",
            "2026-01-05 10:20",
            ev=0.8,
            risk=60.0,
        ),
        _candidate(
            "fits",
            "CCC",
            "2026-01-05 10:15",
            "2026-01-05 10:20",
            ev=0.7,
            risk=50.0,
        ),
    ]
    result = replay_candidate_portfolio(
        pd.DataFrame(rows),
        config=PortfolioReplayConfig(
            max_simultaneous_positions=3,
            max_daily_trades=None,
            max_daily_risk_rupees=150.0,
        ),
    )
    reasons = result.decisions.set_index("candidate_id")["decision_reason"].to_dict()
    assert reasons == {
        "first": "accepted",
        "too_large": "daily_risk_cap",
        "fits": "accepted",
    }


def test_same_symbol_reentry_waits_sixty_minutes_after_accepted_exit():
    rows = [
        _candidate(
            "first",
            "AAA",
            "2026-01-05 10:00",
            "2026-01-05 10:10",
            ev=0.9,
        ),
        _candidate(
            "too_early",
            "AAA",
            "2026-01-05 11:09:59",
            "2026-01-05 11:20",
            ev=0.8,
        ),
        _candidate(
            "boundary",
            "AAA",
            "2026-01-05 11:10",
            "2026-01-05 11:30",
            ev=0.7,
        ),
    ]
    result = replay_candidate_portfolio(
        pd.DataFrame(rows),
        config=PortfolioReplayConfig(max_daily_trades=None),
    )
    decisions = result.decisions.set_index("candidate_id")
    assert decisions.loc["first", "decision_reason"] == "accepted"
    assert (
        decisions.loc["too_early", "decision_reason"]
        == "same_symbol_reentry_cooldown"
    )
    assert decisions.loc["boundary", "decision_reason"] == "accepted"
    assert decisions.loc[
        "too_early", "previous_same_symbol_accepted_exit_time"
    ] == pd.Timestamp("2026-01-05 10:10")
    assert decisions.loc[
        "too_early", "same_symbol_reentry_eligible_time"
    ] == pd.Timestamp("2026-01-05 11:10")
    assert result.summary[
        "same_symbol_reentry_cooldown_rejections"
    ] == 1
    assert result.rejected["candidate_id"].tolist() == ["too_early"]
    assert result.rejected["counterfactual_stressed_net_r"].notna().all()


def test_same_symbol_reentry_cooldown_is_frozen():
    with pytest.raises(ValueError, match="frozen at 60"):
        PortfolioReplayConfig(
            same_symbol_reentry_cooldown_minutes=59
        )


def test_same_timestamp_tie_is_deterministic_and_never_uses_future_return():
    rows = [
        _candidate(
            "z_candidate",
            "ZZZ",
            "2026-01-05 10:00",
            "2026-01-05 11:00",
            ev=0.5,
            probability=0.7,
            rank=1,
            net_r=100.0,
        ),
        _candidate(
            "a_candidate",
            "AAA",
            "2026-01-05 10:00",
            "2026-01-05 11:00",
            ev=0.5,
            probability=0.7,
            rank=1,
            net_r=-1.0,
        ),
    ]
    config = PortfolioReplayConfig(
        max_simultaneous_positions=1,
        max_daily_trades=None,
    )
    forward = replay_candidate_portfolio(pd.DataFrame(rows), config=config)
    reversed_ = replay_candidate_portfolio(pd.DataFrame(rows[::-1]), config=config)

    assert forward.accepted["candidate_id"].tolist() == ["a_candidate"]
    assert reversed_.accepted["candidate_id"].tolist() == ["a_candidate"]
    assert (
        forward.decisions.set_index("candidate_id")["decision_reason"].to_dict()
        == reversed_.decisions.set_index("candidate_id")["decision_reason"].to_dict()
    )


def test_cost_stress_equity_drawdown_and_daily_metrics():
    rows = [
        _candidate(
            "winner",
            "AAA",
            "2026-01-05 10:00",
            "2026-01-05 11:00",
            net_r=1.0,
            risk=100.0,
            transaction_cost=10.0,
            slippage=5.0,
        ),
        _candidate(
            "loser",
            "BBB",
            "2026-01-05 11:01",
            "2026-01-05 12:00",
            net_r=-0.5,
            risk=100.0,
            transaction_cost=10.0,
            slippage=5.0,
        ),
    ]
    result = replay_candidate_portfolio(
        pd.DataFrame(rows),
        config=PortfolioReplayConfig(
            initial_equity_rupees=1_000.0,
            max_daily_trades=None,
            transaction_cost_multiplier=2.0,
            slippage_multiplier=3.0,
        ),
    )

    # Each trade pays an extra 10 transaction-cost rupees and 10 slippage
    # rupees compared with its already-net base result.
    assert result.accepted["stressed_net_pnl_rupees"].tolist() == [80.0, -70.0]
    assert result.equity_curve["equity_rupees"].tolist() == [1_080.0, 1_010.0]
    assert result.summary["final_equity_rupees"] == 1_010.0
    assert result.summary["max_drawdown_rupees"] == 70.0
    daily = result.daily_metrics.iloc[0]
    assert daily["accepted_entries"] == 2
    assert daily["realized_exits"] == 2
    assert daily["stressed_net_pnl_rupees"] == 10.0
    assert daily["ending_equity_rupees"] == 1_010.0


def test_probability_ev_rank_gates_do_not_force_a_trade():
    rows = [
        _candidate(
            "low_probability",
            "AAA",
            "2026-01-05 10:00",
            "2026-01-05 10:30",
            probability=0.49,
            ev=1.0,
            rank=1,
        ),
        _candidate(
            "low_ev",
            "BBB",
            "2026-01-05 10:00",
            "2026-01-05 10:30",
            probability=0.8,
            ev=-0.01,
            rank=1,
        ),
        _candidate(
            "low_rank",
            "CCC",
            "2026-01-05 10:00",
            "2026-01-05 10:30",
            probability=0.8,
            ev=0.5,
            rank=4,
        ),
    ]
    result = replay_candidate_portfolio(
        pd.DataFrame(rows),
        config=PortfolioReplayConfig(
            min_calibrated_probability=0.5,
            min_calibrated_ev_r=0.0,
            max_selection_rank=3,
            max_daily_trades=None,
        ),
    )

    assert result.accepted.empty
    assert result.summary["accepted_count"] == 0
    assert set(result.rejected["decision_reason"]) == {
        "below_probability_gate",
        "below_ev_gate",
        "outside_rank_gate",
    }
    assert result.summary["final_equity_rupees"] == pytest.approx(1_000_000.0)


def test_empty_fold_returns_schema_complete_zero_trade_result():
    columns = [
        "candidate_id",
        "symbol",
        "decision_time",
        "entry_time",
        "exit_time",
        "net_r",
        "calibrated_probability",
        "calibrated_ev_r",
        "selection_rank",
        "risk_rupees",
    ]
    result = replay_candidate_portfolio(pd.DataFrame(columns=columns))

    assert result.decisions.empty
    assert result.accepted.empty
    assert result.rejected.empty
    assert result.equity_curve.empty
    assert result.daily_metrics.empty
    assert result.summary["accepted_count"] == 0
    assert result.summary["final_equity_rupees"] == 1_000_000.0


def test_fast_validation_mode_changes_only_daily_report():
    rows = [
        _candidate(
            "winner",
            "AAA",
            "2026-01-05 10:00",
            "2026-01-05 10:30",
            net_r=1.0,
        ),
        _candidate(
            "capacity_reject",
            "BBB",
            "2026-01-05 10:00",
            "2026-01-05 10:30",
            ev=0.1,
            net_r=-1.0,
        ),
    ]
    config = PortfolioReplayConfig(
        max_simultaneous_positions=1,
        max_daily_trades=None,
    )
    detailed = replay_candidate_portfolio(
        pd.DataFrame(rows),
        config=config,
    )
    fast = replay_candidate_portfolio(
        pd.DataFrame(rows),
        config=config,
        include_daily_metrics=False,
    )

    pd.testing.assert_frame_equal(detailed.decisions, fast.decisions)
    pd.testing.assert_frame_equal(detailed.equity_curve, fast.equity_curve)
    assert detailed.summary == fast.summary
    assert not detailed.daily_metrics.empty
    assert fast.daily_metrics.empty
    assert list(detailed.daily_metrics.columns) == list(
        fast.daily_metrics.columns
    )
