"""Causality and attribution tests for the Kronos-first mover strategy."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from kronos_dhan.mover_kronos import (
    accumulated_candidate_checkpoints,
    context_diagnostics,
    contexts_for_decision,
    directionalize_kronos_features,
    long_history_features,
    selection_attribution,
)


def _bars(index: pd.DatetimeIndex) -> pd.DataFrame:
    values = np.arange(len(index), dtype=float) + 100.0
    return pd.DataFrame(
        {
            "open": values,
            "high": values + 1.0,
            "low": values - 1.0,
            "close": values + 0.25,
            "volume": np.arange(len(index), dtype=float) + 1_000.0,
        },
        index=index,
    )


def test_accumulated_candidates_keep_earlier_names_and_freeze_direction():
    selected = pd.DataFrame(
        [
            {
                "date": "2026-07-27",
                "checkpoint": "09:45",
                "symbol": "A",
                "side": "gainer",
                "rank": 1,
                "return_pct": 2.0,
            },
            {
                "date": "2026-07-27",
                "checkpoint": "09:45",
                "symbol": "B",
                "side": "loser",
                "rank": 1,
                "return_pct": -2.0,
            },
            {
                "date": "2026-07-27",
                "checkpoint": "10:45",
                "symbol": "B",
                "side": "gainer",
                "rank": 1,
                "return_pct": 1.0,
            },
            {
                "date": "2026-07-27",
                "checkpoint": "10:45",
                "symbol": "C",
                "side": "loser",
                "rank": 1,
                "return_pct": -3.0,
            },
        ]
    )
    output = accumulated_candidate_checkpoints(selected)
    at_1045 = output[output["checkpoint"].eq("10:45")].set_index("symbol")
    assert set(at_1045.index) == {"A", "B", "C"}
    assert at_1045.loc["A", "desired_direction"] == "call"
    assert at_1045.loc["B", "desired_direction"] == "put"
    assert at_1045.loc["B", "current_side"] == "gainer"
    assert at_1045["accumulated_count"].eq(3).all()
    assert at_1045["exact_current_count"].eq(2).all()
    assert at_1045.loc["A", "candidate_cohort"] == "accumulated_carryforward"
    assert at_1045.loc["B", "candidate_cohort"] == "exact_current_ten"
    assert not bool(at_1045.loc["A", "in_exact_current_ten"])
    assert bool(at_1045.loc["B", "in_exact_current_ten"])
    assert at_1045.loc["B", "episode_id"] == "2026-07-27|B|09:45"
    assert (
        at_1045.loc["B", "checkpoint_candidate_id"]
        == "2026-07-27|10:45|B"
    )
    assert at_1045.loc["B", "candidate_key"] == at_1045.loc[
        "B", "checkpoint_candidate_id"
    ]


def test_candidate_ids_and_counts_are_invariant_to_input_order():
    selected = pd.DataFrame(
        [
            ("2026-07-27", "09:45", " a ", "gainer", 1, 2.0),
            ("2026-07-27", "09:45", "B", "loser", 1, -2.0),
            ("2026-07-27", "10:45", "C", "gainer", 1, 3.0),
            ("2026-07-27", "10:45", "B", "loser", 1, -2.5),
            ("2026-07-27", "11:45", "D", "loser", 1, -4.0),
        ],
        columns=["date", "checkpoint", "symbol", "side", "rank", "return_pct"],
    )
    original = accumulated_candidate_checkpoints(selected)
    shuffled = accumulated_candidate_checkpoints(
        selected.sample(frac=1.0, random_state=42)
    )
    columns = [
        "checkpoint_candidate_id",
        "episode_id",
        "candidate_cohort",
        "accumulated_count",
        "exact_current_count",
    ]
    pd.testing.assert_frame_equal(original[columns], shuffled[columns])
    grouped = original.groupby(["date", "checkpoint"])
    assert grouped["accumulated_count"].nunique().eq(1).all()
    assert grouped.size().eq(grouped["accumulated_count"].first()).all()
    assert original["checkpoint_candidate_id"].is_unique
    assert set(original["symbol"]) == {"A", "B", "C", "D"}


def test_contexts_use_only_completed_bars():
    one_index = pd.date_range("2026-07-27 09:15", periods=100, freq="min")
    five_index = pd.date_range("2026-07-27 09:15", periods=20, freq="5min")
    contexts = contexts_for_decision(
        _bars(one_index),
        _bars(five_index),
        pd.Timestamp("2026-07-27 10:45"),
    )
    assert contexts["1m"].index.max() == pd.Timestamp("2026-07-27 10:44")
    assert contexts["5m"].index.max() == pd.Timestamp("2026-07-27 10:40")


def _regular_history(
    *,
    days: pd.DatetimeIndex,
    frequency: str,
    final_day_end: str,
) -> pd.DataFrame:
    indexes = []
    for day in days:
        end = (
            final_day_end
            if day == days[-1]
            else ("15:29" if frequency == "1min" else "15:25")
        )
        indexes.append(
            pd.date_range(
                f"{day.date()} 09:15",
                f"{day.date()} {end}",
                freq=frequency,
            )
        )
    return _bars(indexes[0].append(indexes[1:]))


def test_strict_context_gate_requires_512_rows_and_exact_cutoff():
    days = pd.bdate_range("2026-07-16", "2026-07-27")
    decision = pd.Timestamp("2026-07-27 13:45")
    one = _regular_history(
        days=days,
        frequency="1min",
        final_day_end="13:44",
    )
    five = _regular_history(
        days=days,
        frequency="5min",
        final_day_end="13:40",
    )
    contexts = contexts_for_decision(one, five, decision, strict=True)
    diagnostics = context_diagnostics(
        contexts,
        decision_time=decision,
    )
    assert diagnostics["context_ready"]
    assert diagnostics["context_1m_rows"] == 512
    assert diagnostics["context_5m_rows"] == 512
    assert diagnostics["context_1m_exact_cutoff"]
    assert diagnostics["context_5m_exact_cutoff"]

    # A future row cannot repair a missing final completed candle.
    missing_last = one.drop(pd.Timestamp("2026-07-27 13:44"))
    future = _bars(pd.DatetimeIndex([pd.Timestamp("2026-07-27 13:46")]))
    missing_with_future = pd.concat([missing_last, future])
    incomplete = contexts_for_decision(missing_with_future, five, decision)
    failed = context_diagnostics(incomplete, decision_time=decision)
    assert not failed["context_ready"]
    assert failed["context_1m_rows"] == 512
    assert not failed["context_1m_exact_cutoff"]
    assert any(
        reason.startswith("1m_cutoff=")
        for reason in failed["failure_reasons"]
    )
    with pytest.raises(ValueError, match="1m_cutoff"):
        contexts_for_decision(
            missing_with_future,
            five,
            decision,
            strict=True,
        )


def test_long_features_are_unchanged_by_future_rows():
    one_index = pd.date_range("2026-07-24 09:15", periods=800, freq="min")
    five_index = pd.date_range("2026-07-20 09:15", periods=800, freq="5min")
    one = _bars(one_index)
    five = _bars(five_index)
    decision = pd.Timestamp("2026-07-24 10:45")
    before = long_history_features(one, five, decision)
    future_one = pd.concat(
        [
            one,
            _bars(pd.DatetimeIndex([pd.Timestamp("2026-07-28 10:00")])),
        ]
    )
    future_five = pd.concat(
        [
            five,
            _bars(pd.DatetimeIndex([pd.Timestamp("2026-07-28 10:00")])),
        ]
    )
    after = long_history_features(future_one, future_five, decision)
    for key in before:
        left, right = before[key], after[key]
        assert (pd.isna(left) and pd.isna(right)) or left == right


def test_put_direction_reverses_probability_and_quantiles():
    raw = {
        "kronos_5m_12_p_up_raw": 0.8,
        "kronos_5m_12_q10_pct": -0.2,
        "kronos_5m_12_q50_pct": 0.1,
        "kronos_5m_12_q90_pct": 0.5,
    }
    output = directionalize_kronos_features(raw, -1)
    assert np.isclose(output["kronos_5m_12_p_desired_raw"], 0.2)
    assert np.isclose(output["kronos_5m_12_direction_q10_pct"], -0.5)
    assert np.isclose(output["kronos_5m_12_direction_q50_pct"], -0.1)
    assert np.isclose(output["kronos_5m_12_direction_q90_pct"], 0.2)


def test_attribution_explains_a_missed_winner():
    frame = pd.DataFrame(
        [
            {
                "date": "2026-07-27",
                "checkpoint": "09:45",
                "symbol": "A",
                "model_selected": True,
                "realized_net_r": -0.2,
                "raw_direction_ok": True,
                "p_direction": 0.7,
                "p_direction_floor": 0.6,
                "conservative_ev_r": 0.2,
                "setup_available": True,
                "option_data_available": True,
            },
            {
                "date": "2026-07-27",
                "checkpoint": "09:45",
                "symbol": "B",
                "model_selected": False,
                "realized_net_r": 1.5,
                "raw_direction_ok": False,
                "p_direction": 0.4,
                "p_direction_floor": 0.6,
                "conservative_ev_r": -0.1,
                "setup_available": True,
                "option_data_available": True,
            },
        ]
    )
    output = selection_attribution(frame).iloc[0]
    assert output["winner_symbol"] == "B"
    assert output["miss_reason"] == "raw_kronos_direction_gate"
    assert np.isclose(output["selection_regret_r"], 1.7)
    assert output["option_setup_winner_symbol"] == "B"
    assert output["selected_translation_category"] == (
        "underlying_outcome_unavailable"
    )


def test_attribution_separates_underlying_and_option_setup_winners():
    frame = pd.DataFrame(
        [
            {
                "date": "2026-07-27",
                "checkpoint": "10:45",
                "symbol": "A",
                "model_selected": True,
                "realized_underlying_direction_pct": 3.0,
                "realized_net_r": -0.4,
                "raw_direction_ok": True,
                "p_direction": 0.75,
                "p_direction_floor": 0.60,
                "conservative_ev_r": 0.30,
                "setup_available": True,
                "option_data_available": True,
            },
            {
                "date": "2026-07-27",
                "checkpoint": "10:45",
                "symbol": "B",
                "model_selected": False,
                "realized_underlying_direction_pct": 1.0,
                "realized_net_r": 1.8,
                "raw_direction_ok": True,
                "p_direction": 0.70,
                "p_direction_floor": 0.60,
                "conservative_ev_r": 0.20,
                "setup_available": True,
                "option_data_available": True,
            },
        ]
    )
    output = selection_attribution(frame).iloc[0]
    assert output["underlying_winner_symbol"] == "A"
    assert output["option_setup_winner_symbol"] == "B"
    assert bool(output["underlying_winner_selected"])
    assert not bool(output["option_setup_winner_selected"])
    assert output["selected_underperformance_category"] == (
        "selected_losses_missed_option_winner"
    )
    assert output["selected_translation_category"] == (
        "underlying_to_option_payoff_failure"
    )
    assert np.isclose(output["underlying_selection_regret"], 0.0)


def test_attribution_marks_setup_translation_failure():
    frame = pd.DataFrame(
        [
            {
                "date": "2026-07-27",
                "checkpoint": "11:45",
                "symbol": "A",
                "model_selected": True,
                "underlying_directional_return_pct": 2.0,
                "realized_net_r": np.nan,
                "raw_direction_ok": True,
                "p_direction": 0.8,
                "p_direction_floor": 0.6,
                "conservative_ev_r": 0.4,
                "setup_available": False,
                "option_data_available": True,
            },
            {
                "date": "2026-07-27",
                "checkpoint": "11:45",
                "symbol": "B",
                "model_selected": False,
                "underlying_directional_return_pct": 0.5,
                "realized_net_r": 0.5,
                "raw_direction_ok": True,
                "p_direction": 0.7,
                "p_direction_floor": 0.6,
                "conservative_ev_r": 0.2,
                "setup_available": True,
                "option_data_available": True,
            },
        ]
    )
    output = selection_attribution(frame).iloc[0]
    assert output["underlying_winner_symbol"] == "A"
    assert output["option_setup_winner_symbol"] == "B"
    assert output["selected_translation_category"] == (
        "setup_translation_failure"
    )
