import numpy as np
import pandas as pd
import pytest

from kronos_dhan.option_mover import (
    SetupEvent,
    detect_setup,
    detect_setups_session,
)
from kronos_dhan.underlying_study import (
    align_official_cash_reference,
    direction_placebo_event,
    event_outcome,
    mover_baseline_event,
    placebo_event,
    selected_symbol_sessions,
    simulate_underlying_trade,
)


def test_official_previous_close_is_aligned_to_adjusted_intraday_scale():
    index = pd.to_datetime(
        [
            "2024-08-01 09:15",
            "2024-08-01 09:20",
            "2024-08-02 09:15",
        ]
    )
    frame = pd.DataFrame(
        {
            "open": [50.0, 50.5, 51.0],
            "high": [51.0, 51.0, 52.0],
            "low": [49.0, 50.0, 50.0],
            "close": [50.5, 50.75, 51.5],
            "volume": [100, 100, 100],
        },
        index=index,
    )
    official = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-08-01", "2024-08-02"]),
            "open": [100.0, 102.0],
            "prev_close": [98.0, 100.0],
        }
    )
    aligned = align_official_cash_reference(frame, official)
    assert aligned.loc[pd.Timestamp("2024-08-01"), "previous_close"] == 49.0
    assert aligned.loc[pd.Timestamp("2024-08-02"), "previous_close"] == 50.0
    assert (
        aligned.loc[pd.Timestamp("2024-08-02"), "previous_close_source"]
        == "official_previous_close_scaled_by_known_open"
    )


def test_small_open_auction_difference_keeps_official_price_scale():
    frame = pd.DataFrame(
        {
            "open": [100.4],
            "high": [101.0],
            "low": [99.0],
            "close": [100.5],
            "volume": [100],
        },
        index=pd.DatetimeIndex(["2026-01-05 09:15"]),
    )
    official = pd.DataFrame(
        {
            "date": [pd.Timestamp("2026-01-05")],
            "open": [100.0],
            "prev_close": [99.0],
        }
    )
    aligned = align_official_cash_reference(frame, official)
    row = aligned.iloc[0]
    assert row["raw_open_scale"] == pytest.approx(1.004)
    assert row["corporate_action_scale"] == pytest.approx(1.0)
    assert row["previous_close"] == pytest.approx(99.0)


def test_underlying_outcome_enters_next_bar_open_and_signs_put():
    index = pd.date_range("2026-01-01 10:00", periods=5, freq="5min")
    frame = pd.DataFrame(
        {
            "open": [100, 99, 98, 97, 96],
            "high": [101, 100, 99, 98, 97],
            "low": [99, 98, 97, 96, 95],
            "close": [100, 99, 98, 97, 96],
            "volume": 100,
        },
        index=index,
    )
    event = SetupEvent(
        "X", index[0], "put", "lower_high", 100, 101, -1, {"atr_pct": 1.0}
    )
    out = event_outcome(event, frame, horizons=(1, 3))
    assert out is not None
    assert out["entry_time"] == index[1]
    assert out["entry_price"] == 99
    assert out["return_3bar_pct"] > 0
    assert out["mfe_3bar_pct"] > 0


def test_mover_baseline_uses_last_completed_checkpoint_bar():
    index = pd.date_range("2026-01-02 09:15", periods=8, freq="5min")
    frame = pd.DataFrame(
        {
            "open": range(100, 108),
            "high": range(101, 109),
            "low": range(99, 107),
            "close": range(100, 108),
            "volume": 100,
        },
        index=index,
    )
    selection = type(
        "Selection",
        (),
        {
            "date": pd.Timestamp("2026-01-02"),
            "first_checkpoint": "09:45",
            "first_side": "gainer",
            "first_rank": 1,
            "return_pct": 5.0,
            "accumulated_count": 10,
        },
    )()
    event = mover_baseline_event("X", frame, selection)
    assert event is not None
    assert event.timestamp == pd.Timestamp("2026-01-02 09:40")
    assert event.direction == "call"


def test_selected_sessions_expose_earliest_side_and_rank():
    selected = pd.DataFrame(
        {
            "date": pd.to_datetime(["2026-01-05", "2026-01-05"]),
            "checkpoint": ["09:45", "10:45"],
            "symbol": ["X", "X"],
            "side": ["gainer", "loser"],
            "rank": [2, 1],
            "return_pct": [3.0, -1.0],
            "first_checkpoint": ["09:45", "09:45"],
        }
    )
    row = selected_symbol_sessions(selected).iloc[0]
    assert row["first_side"] == "gainer"
    assert row["first_rank"] == 2


def test_underlying_trade_is_stop_first_when_both_barriers_touch():
    index = pd.date_range("2026-01-01 10:00", periods=3, freq="5min")
    frame = pd.DataFrame(
        {
            "open": [100, 100, 100],
            "high": [101, 104, 101],
            "low": [99, 96, 99],
            "close": [100, 100, 100],
            "volume": 100,
        },
        index=index,
    )
    event = SetupEvent(
        "X", index[0], "call", "higher_low", 100, 97, 1, {"atr_pct": 3.0}
    )
    result = simulate_underlying_trade(
        event, frame, stop_kind="structure", target_r=1
    )
    assert result is not None
    assert result["reason"] == "stop"
    assert result["net_r"] == -1


def test_underlying_trade_cannot_leak_into_a_third_session():
    index = pd.to_datetime(
        [
            "2026-01-05 10:00",
            "2026-01-05 10:05",
            "2026-01-06 09:15",
            "2026-01-06 15:25",
            "2026-01-07 09:15",
        ]
    )
    frame = pd.DataFrame(
        {
            "open": [100, 100, 100, 100, 100],
            "high": [100.5, 100.5, 100.5, 100.5, 110],
            "low": [99.5, 99.5, 99.5, 99.5, 99.5],
            "close": [100, 100, 100, 100, 110],
            "volume": 100,
        },
        index=index,
    )
    event = SetupEvent(
        "X", index[0], "call", "higher_low", 100, 98, 1, {"atr_pct": 1.0}
    )
    result = simulate_underlying_trade(
        event, frame, stop_kind="atr", target_r=4, max_bars=150
    )
    assert result is not None
    assert result["reason"] == "time_exit"
    assert result["net_r"] == 0
    outcome = event_outcome(event, frame, horizons=(3, 4))
    assert outcome is not None
    assert np.isfinite(outcome["return_3bar_pct"])
    assert np.isnan(outcome["return_4bar_pct"])


def test_direction_placebo_mirrors_structure_distance():
    event = SetupEvent(
        "X", pd.Timestamp("2026-01-01 10:00"), "call", "higher_low",
        100, 98, 2, {"atr_pct": 1.0},
    )
    flipped = direction_placebo_event(event)
    assert flipped.direction == "put"
    assert flipped.structure_stop == 102


def test_time_placebo_never_precedes_watchlist_eligibility():
    index = pd.date_range("2026-01-05 09:15", periods=75, freq="5min")
    frame = pd.DataFrame(
        {
            "open": 100,
            "high": 101,
            "low": 99,
            "close": 100,
            "volume": 100,
        },
        index=index,
    )
    eligible_from = pd.Timestamp("2026-01-05 12:45")
    event = SetupEvent(
        "X",
        pd.Timestamp("2026-01-05 13:00"),
        "call",
        "higher_low",
        100,
        98,
        1,
        {"atr_pct": 1.0},
        eligible_from,
    )
    placebo = placebo_event(event, frame, seed=1)
    assert placebo is not None
    assert placebo.timestamp >= eligible_from


def test_single_pass_detector_matches_causal_prefix_detector():
    rng = np.random.default_rng(20260728)
    index = pd.date_range("2026-01-05 09:15", periods=75, freq="5min")
    close = 100 + np.cumsum(rng.normal(0.03, 0.45, len(index)))
    spread = rng.uniform(0.10, 0.65, len(index))
    frame = pd.DataFrame(
        {
            "open": close + rng.normal(0, 0.10, len(index)),
            "high": close + spread,
            "low": close - spread,
            "close": close,
            "volume": rng.integers(100, 5000, len(index)),
        },
        index=index,
    )
    previous_close = 99.5
    earliest = pd.Timestamp("2026-01-05 09:45")
    slow = []
    for i in range(7, len(frame)):
        timestamp = frame.index[i]
        if timestamp < earliest:
            continue
        prefix = frame.iloc[: i + 1]
        event = detect_setup(
            "X",
            prefix,
            previous_close=previous_close,
            rank_return_pct=(float(prefix["close"].iloc[-1]) / previous_close - 1)
            * 100,
        )
        if event is not None:
            slow.append(event)
    fast = detect_setups_session(
        "X",
        frame,
        previous_close=previous_close,
        earliest_timestamp=earliest,
        cooldown=pd.Timedelta(0),
    )
    assert [
        (event.timestamp, event.direction, event.setup)
        for event in fast
    ] == [
        (event.timestamp, event.direction, event.setup)
        for event in slow
    ]
    np.testing.assert_allclose(
        [event.structure_stop for event in fast],
        [event.structure_stop for event in slow],
    )
    np.testing.assert_allclose(
        [event.reference_price for event in fast],
        [event.reference_price for event in slow],
    )
