from __future__ import annotations

import math

import pandas as pd
import pytest

from kronos_dhan.option_costs import (
    OptionCostModel,
    historical_option_cost_model,
)
from kronos_dhan.option_counterfactual import (
    LongOptionLabelConfig,
    OptionLabelCandidate,
    label_fixed_strike_long_option,
    label_fixed_strike_long_options,
    recompute_long_option_cost_stresses,
)
from kronos_dhan.option_history import RollingOptionPanel


def _option_frame(
    timestamps: list[str],
    strikes: list[float],
    opens: list[float],
    highs: list[float],
    lows: list[float],
    closes: list[float],
    *,
    volume: float = 2_000,
    oi: float = 6_000,
) -> pd.DataFrame:
    count = len(timestamps)
    return pd.DataFrame(
        {
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "iv": [20.0] * count,
            "volume": [volume] * count,
            "strike": strikes,
            "oi": [oi] * count,
            "spot": [105.0] * count,
        },
        index=pd.to_datetime(timestamps),
    )


def _underlying(timestamps: list[str]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "open": [105.0] * len(timestamps),
            "high": [106.0] * len(timestamps),
            "low": [104.0] * len(timestamps),
            "close": [105.0] * len(timestamps),
            "volume": [50_000.0] * len(timestamps),
        },
        index=pd.to_datetime(timestamps),
    )


def _gainer_panel(*, volume: float = 2_000, oi: float = 6_000):
    selection = _option_frame(
        ["2026-01-05 10:04"],
        [100],
        [9.8],
        [10.1],
        [9.7],
        [10.0],
        volume=volume,
        oi=oi,
    )
    # At entry the relative bucket has rolled.  The selected 100 strike now
    # lives in CALL ATM-2 and must remain fixed for the whole path.
    wrong_new_strike = _option_frame(
        [
            "2026-01-05 10:05",
            "2026-01-05 10:06",
            "2026-01-05 10:07",
            "2026-01-05 10:08",
            "2026-01-05 10:09",
        ],
        [105] * 5,
        [30] * 5,
        [31] * 5,
        [29] * 5,
        [30] * 5,
    )
    fixed = _option_frame(
        [
            "2026-01-05 10:05",
            "2026-01-05 10:06",
            "2026-01-05 10:07",
            "2026-01-05 10:08",
            "2026-01-05 10:09",
        ],
        [100] * 5,
        [10, 11, 15, 20, 25],
        [11, 13.2, 18.5, 24, 30],
        [9.8, 10.5, 14, 19, 24],
        [10.5, 13, 18, 23, 29],
    )
    return RollingOptionPanel(
        {
            ("CALL", -1): pd.concat([selection, wrong_new_strike]),
            ("CALL", -2): fixed,
        }
    )


def _candidate(
    thesis: str = "gainer",
    *,
    direction: str | None = None,
) -> OptionLabelCandidate:
    return OptionLabelCandidate(
        candidate_id=f"ABC|{thesis}",
        symbol="ABC",
        signal_time=pd.Timestamp("2026-01-05 10:00"),
        thesis_side=thesis,
        setup="higher_low",
        structure_stop=100.0 if thesis == "gainer" else 110.0,
        declared_direction=direction,
        features={"kronos_direction_probability": 0.7},
    )


def test_gainer_is_call_and_fixed_actual_strike_is_not_teleported():
    panel = _gainer_panel()
    timestamps = [str(x) for x in panel.timestamps]
    row = label_fixed_strike_long_option(
        _candidate(),
        panel,
        _underlying(timestamps),
        contract_metadata={"lot_size": 100, "expiry": "2026-01-27"},
        cost_model=OptionCostModel(slippage_pct_per_side=0.0),
    )
    assert row["failure_reason"] == "NONE"
    assert row["label_status"] == "labeled_eligible"
    assert row["option_type"] == "CALL"
    assert row["entry_offset"] == -1
    assert row["strike_selection_time"] == pd.Timestamp("2026-01-05 10:04")
    assert row["entry_time"] == pd.Timestamp("2026-01-05 10:06")
    assert row["entry_delay_minutes"] == 1
    assert row["subminute_exit_supported"] is False
    assert row["actual_strike"] == 100
    assert row["entry_premium"] == 11
    assert row["target_4r_hit"]
    assert row["target_4r_gross_r"] == 4
    assert row["target_4r_exit_premium"] == pytest.approx(24.2)
    assert row["latency_stress_entry_time"] == pd.Timestamp(
        "2026-01-05 10:07"
    )
    assert row["latency_stress_entry_premium"] == 15
    assert row["latency_stress_adverse_tick_entry_premium"] == 15.05
    assert row["feature_kronos_direction_probability"] == 0.7
    assert row["target_4r_base_cost_rupees"] > 0
    assert (
        row["target_4r_cost_2x_rupees"]
        == 2 * row["target_4r_base_cost_rupees"]
    )


def test_direct_baseline_cannot_fill_decision_boundary_and_has_stress():
    times = [
        "2026-01-05 10:04",
        "2026-01-05 10:05",
        "2026-01-05 10:06",
        "2026-01-05 10:07",
        "2026-01-05 10:08",
        "2026-01-05 10:09",
    ]
    panel = RollingOptionPanel(
        {
            ("CALL", -1): _option_frame(
                times,
                [100] * len(times),
                [9.8, 1.0, 10.0, 12.0, 18.0, 24.0],
                [10.1, 2.0, 11.0, 14.0, 22.0, 30.0],
                [9.7, 0.8, 9.8, 11.5, 17.5, 23.5],
                [10.0, 1.5, 10.5, 13.0, 21.0, 29.0],
            )
        }
    )
    candidate = OptionLabelCandidate(
        candidate_id="ABC|direct",
        symbol="ABC",
        signal_time=pd.Timestamp("2026-01-05 10:00"),
        signal_complete_time=pd.Timestamp("2026-01-05 10:05"),
        thesis_side="gainer",
        setup="direct_mover_continuation",
        structure_stop=100.0,
    )

    row = label_fixed_strike_long_option(
        candidate,
        panel,
        _underlying(times),
        contract_metadata={"lot_size": 100},
    )

    assert row["entry_not_before"] == pd.Timestamp(
        "2026-01-05 10:06"
    )
    assert row["entry_time"] == pd.Timestamp("2026-01-05 10:06")
    assert row["entry_premium"] == 10.0
    assert row["entry_premium"] != 1.0
    assert row["latency_stress_entry_time"] == pd.Timestamp(
        "2026-01-05 10:07"
    )
    assert row["latency_stress_entry_premium"] == 12.0
    assert row["target_4r_latency_plus_1m_resolved"] is True
    assert (
        row["target_4r_latency_plus_1m_tick_stress_net_r"]
        < row["target_4r_latency_plus_1m_base_net_r"]
    )
    assert row["minimum_evidenced_trade_duration_seconds"] == 60
    assert row["subminute_exit_supported"] is False


def test_zero_latency_entry_configuration_is_forbidden():
    with pytest.raises(ValueError, match="preregistered at one"):
        LongOptionLabelConfig(minimum_entry_latency_minutes=0)


def test_loser_thesis_is_always_put():
    times = [
        "2026-01-05 10:04",
        "2026-01-05 10:05",
        "2026-01-05 10:06",
    ]
    panel = RollingOptionPanel(
        {
            ("PUT", 1): _option_frame(
                times,
                [110] * 3,
                [10, 10, 11],
                [10.5, 11, 13.2],
                [9.8, 9.8, 10.5],
                [10, 10.5, 13],
            )
        }
    )
    row = label_fixed_strike_long_option(
        _candidate("loser"),
        panel,
        _underlying(times),
        contract_metadata={"lot_size": 100},
    )
    assert row["option_type"] == "PUT"
    assert row["direction"] == "put"
    assert row["entry_offset"] == 1
    assert row["actual_strike"] == 110


def test_low_liquidity_is_one_explicit_reason_but_path_is_still_labeled():
    panel = _gainer_panel(volume=100, oi=100)
    row = label_fixed_strike_long_option(
        _candidate(),
        panel,
        _underlying([str(x) for x in panel.timestamps]),
        contract_metadata={"lot_size": 100},
    )
    assert row["failure_reason"] == "PRE_ENTRY_VOLUME_LOW"
    assert row["liquidity_volume_ok"] is False
    assert row["liquidity_oi_ok"] is False
    assert row["path_labeled"] is True
    assert row["label_status"] == "labeled_ineligible"
    assert row["target_4r_hit"] is True


def test_missing_fixed_entry_returns_row_instead_of_none():
    selection = _option_frame(
        ["2026-01-05 10:04"],
        [100],
        [10],
        [10.5],
        [9.5],
        [10],
    )
    wrong = _option_frame(
        ["2026-01-05 10:05", "2026-01-05 10:06"],
        [105, 105],
        [20, 20],
        [21, 21],
        [19, 19],
        [20, 20],
    )
    panel = RollingOptionPanel({("CALL", -1): pd.concat([selection, wrong])})
    row = label_fixed_strike_long_option(
        _candidate(),
        panel,
        _underlying(
            [
                "2026-01-05 10:04",
                "2026-01-05 10:05",
                "2026-01-05 10:06",
            ]
        ),
        contract_metadata={"lot_size": 100},
    )
    assert isinstance(row, dict)
    assert row["failure_reason"] == "FIXED_STRIKE_ENTRY_MISSING"
    assert row["actual_strike"] == 100
    assert row["path_labeled"] is False
    assert math.isnan(row["target_1r_gross_r"])


def test_trade_cannot_reach_a_third_session():
    times = [
        "2026-01-05 10:04",
        "2026-01-05 10:05",
        "2026-01-05 10:06",
        "2026-01-05 15:29",
        "2026-01-06 09:15",
        "2026-01-06 15:15",
        "2026-01-07 09:15",
    ]
    panel = RollingOptionPanel(
        {
            ("CALL", -1): _option_frame(
                times,
                [100] * len(times),
                [10, 10, 10, 10, 10, 11, 25],
                [11, 11, 11, 11, 11, 12, 30],
                [9.8, 9.8, 9.8, 9.8, 9.8, 10, 24],
                [10, 10, 10, 10, 10, 11, 29],
            )
        }
    )
    row = label_fixed_strike_long_option(
        _candidate(),
        panel,
        _underlying(times),
        contract_metadata={"lot_size": 100},
    )
    assert row["failure_reason"] == "NONE"
    assert row["target_4r_exit_reason"] == "time_exit"
    assert row["target_4r_exit_time"] == pd.Timestamp("2026-01-06 15:15")
    assert row["target_4r_exit_premium"] == 11


def test_cost_stresses_are_recomputable_and_tick_stress_is_separate():
    model = OptionCostModel(slippage_pct_per_side=0.0)
    result = recompute_long_option_cost_stresses(
        10,
        16,
        100,
        cost_model=model,
        tick_size=0.05,
    )
    assert result["base_cost_rupees"] == model.round_trip(10, 16, 100)
    assert result["cost_1p5x_rupees"] == 1.5 * result["base_cost_rupees"]
    assert result["cost_2x_rupees"] == 2 * result["base_cost_rupees"]
    assert result["tick_stress_entry_premium"] == 10.05
    assert result["tick_stress_exit_premium"] == 15.95
    assert result["tick_stress_execution_drag_rupees"] == pytest.approx(10)
    assert result["tick_stress_total_cost_rupees"] == pytest.approx(
        result["tick_stress_transaction_cost_rupees"] + 10
    )


def test_cost_stresses_can_use_distinct_entry_and_exit_date_regimes():
    entry_model = historical_option_cost_model("2024-09-30")
    exit_model = historical_option_cost_model("2024-10-01")
    result = recompute_long_option_cost_stresses(
        10,
        16,
        100,
        cost_model=entry_model,
        exit_cost_model=exit_model,
        tick_size=0.05,
    )
    expected = entry_model.order_cost(10, 100, "buy") + (
        exit_model.order_cost(16, 100, "sell")
    )
    assert result["base_cost_rupees"] == pytest.approx(expected)
    assert result["base_cost_rupees"] != pytest.approx(
        entry_model.round_trip(10, 16, 100)
    )


def test_label_uses_exit_date_cost_resolver_for_each_realized_exit():
    panel = _gainer_panel()
    entry_model = OptionCostModel(
        slippage_pct_per_side=0.0,
        stt_sell_pct=0.01,
    )
    exit_model = OptionCostModel(
        slippage_pct_per_side=0.0,
        stt_sell_pct=0.25,
    )
    row = label_fixed_strike_long_option(
        _candidate(),
        panel,
        _underlying([str(value) for value in panel.timestamps]),
        contract_metadata={"lot_size": 100},
        cost_model=entry_model,
        exit_cost_model_for_date=lambda _: exit_model,
    )
    expected = entry_model.order_cost(11, 100, "buy") + (
        exit_model.order_cost(24.2, 100, "sell")
    )
    assert row["target_4r_base_cost_rupees"] == pytest.approx(expected)
    assert row["target_4r_exit_cost_model_stt_sell_pct"] == 0.25


def test_structure_stop_breach_before_delayed_fill_rejects_entry():
    selection = _option_frame(
        ["2026-01-05 15:27"],
        [100],
        [10],
        [10.5],
        [9.5],
        [10],
    )
    delayed_fill = _option_frame(
        ["2026-01-05 15:29"],
        [100],
        [10],
        [11],
        [9.8],
        [10.5],
    )
    panel = RollingOptionPanel(
        {("CALL", -1): pd.concat([selection, delayed_fill])}
    )
    candidate = OptionLabelCandidate(
        candidate_id="ABC|delayed",
        symbol="ABC",
        signal_time=pd.Timestamp("2026-01-05 15:23"),
        signal_complete_time=pd.Timestamp("2026-01-05 15:28"),
        thesis_side="gainer",
        setup="higher_low",
        structure_stop=100.0,
    )
    underlying = pd.DataFrame(
        {
            "open": [104.0],
            "high": [105.0],
            "low": [99.0],
            "close": [104.0],
            "volume": [50_000.0],
        },
        index=pd.to_datetime(["2026-01-05 15:28"]),
    )

    row = label_fixed_strike_long_option(
        candidate,
        panel,
        underlying,
        contract_metadata={"lot_size": 100},
    )

    assert row["entry_time"] == pd.Timestamp("2026-01-05 15:29")
    assert row["entry_delay_minutes"] == 1
    assert row["entry_delay_structure_stop_survived"] is False
    assert (
        row["failure_reason"]
        == "STRUCTURE_STOP_BREACHED_BEFORE_ENTRY"
    )
    assert row["path_labeled"] is False
    assert row["eligible_for_model_selection"] is False


def test_batch_cardinality_and_direction_mismatch_reason():
    panel = _gainer_panel()
    underlying = _underlying([str(x) for x in panel.timestamps])
    good = _candidate()
    mismatch = _candidate(direction="put")
    rows = label_fixed_strike_long_options(
        [
            (good, panel, underlying, {"lot_size": 100}),
            (mismatch, panel, underlying, {"lot_size": 100}),
        ]
    )
    assert len(rows) == 2
    assert list(rows["candidate_id"]) == [good.candidate_id, mismatch.candidate_id]
    assert rows.iloc[0]["failure_reason"] == "NONE"
    assert rows.iloc[1]["failure_reason"] == "THESIS_DIRECTION_MISMATCH"
    # Thesis wins: even a contradictory upstream field cannot turn a gainer
    # into a put label.
    assert rows.iloc[1]["option_type"] == "CALL"
