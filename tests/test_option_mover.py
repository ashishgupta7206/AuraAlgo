from __future__ import annotations

import pandas as pd

from kronos_dhan.option_history import HistoricalOptionBar
from kronos_dhan.option_mover import (
    accumulated_mover_watchlists,
    enforce_monotone_probabilities,
    select_adaptive_target,
    simulate_long_option,
)


def _frame(prior_close: float, closes: list[float]) -> pd.DataFrame:
    prior = pd.DataFrame(
        {
            "open": [prior_close],
            "high": [prior_close],
            "low": [prior_close],
            "close": [prior_close],
            "volume": [100],
        },
        index=pd.to_datetime(["2026-01-04 15:25"]),
    )
    idx = pd.date_range("2026-01-05 09:15", periods=len(closes), freq="5min")
    today = pd.DataFrame(
        {
            "open": closes,
            "high": [x + 0.2 for x in closes],
            "low": [x - 0.2 for x in closes],
            "close": closes,
            "volume": [100] * len(closes),
        },
        index=idx,
    )
    return pd.concat([prior, today])


def test_watchlist_uses_only_completed_bars_and_accumulates():
    bars = {
        f"S{i}": _frame(100.0, [100 + i] * 19 + [100 - i])
        for i in range(1, 8)
    }
    out = accumulated_mover_watchlists(bars, top_n=1)
    first = out[pd.Timestamp("2026-01-05 09:45")]
    second = out[pd.Timestamp("2026-01-05 10:45")]
    assert first == ("S1", "S7")
    assert set(first).issubset(second)
    assert {"S1", "S7"}.issubset(second)


def test_probability_curve_is_monotone_and_target_is_conservative():
    monotone = enforce_monotone_probabilities({1: 0.70, 2: 0.55, 3: 0.60, 4: 0.39})
    assert monotone == {1: 0.70, 2: 0.55, 3: 0.55, 4: 0.39}
    selected = select_adaptive_target(
        monotone,
        probability_lowers={1: 0.65, 2: 0.51, 3: 0.42, 4: 0.36},
        costs_r=0.03,
        non_hit_r_lowers={1: -1.0, 2: -1.0, 3: -1.0, 4: -1.0},
    )
    assert selected is not None
    assert selected.target_r == 4
    assert selected.conservative_ev_r > 0.10
    assert (
        select_adaptive_target(monotone, costs_r=0.03)
        is None
    )


def _bar(ts: str, o: float, h: float, l: float, c: float) -> HistoricalOptionBar:
    return HistoricalOptionBar(
        timestamp=pd.Timestamp(ts),
        option_type="CALL",
        requested_offset=-1,
        strike=100.0,
        open=o,
        high=h,
        low=l,
        close=c,
        iv=20,
        volume=5000,
        oi=10000,
        spot=101,
    )


def test_option_simulator_is_stop_first_and_never_switches_strike():
    bars = [
        _bar("2026-01-05 10:01", 10.0, 10.5, 9.8, 10.2),
        # 7 stop and 16 (2R target) both occur: conservative result is stop.
        _bar("2026-01-05 10:02", 10.2, 16.5, 6.5, 14.0),
    ]
    result = simulate_long_option(bars, target_r=2, direction="call")
    assert result is not None
    assert result.reason == "stop"
    assert result.net_r == -1.0
    assert result.strike == 100.0


def test_trailing_stop_moves_to_breakeven():
    bars = [
        _bar("2026-01-05 10:01", 10.0, 13.2, 9.9, 13.0),
        _bar("2026-01-05 10:02", 13.0, 13.1, 9.8, 10.0),
    ]
    result = simulate_long_option(bars, target_r=3, direction="call")
    assert result is not None
    assert result.reason == "stop"
    assert result.net_r == 0.0


def test_structure_stop_is_detected_during_missing_option_minute():
    bars = [
        _bar("2026-01-05 10:00", 10.0, 10.5, 9.8, 10.2),
        _bar("2026-01-05 10:02", 9.5, 10.0, 9.2, 9.7),
    ]
    underlying = pd.DataFrame(
        {
            "open": [100, 100, 97],
            "high": [101, 101, 99],
            "low": [99, 97, 96],
            "close": [100, 98, 97],
            "volume": 100,
        },
        index=pd.to_datetime(
            [
                "2026-01-05 10:00",
                "2026-01-05 10:01",
                "2026-01-05 10:02",
            ]
        ),
    )
    result = simulate_long_option(
        bars,
        target_r=4,
        underlying_bars=underlying,
        structure_stop=98,
        direction="call",
    )
    assert result is not None
    assert result.reason == "structure_stop"
    assert result.exit_time == pd.Timestamp("2026-01-05 10:02")
    assert result.exit_price == 9.5
