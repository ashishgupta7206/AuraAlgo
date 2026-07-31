"""Minimize Dhan rolling-option requests while preserving fixed strikes."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import time

import pandas as pd

from .option_history import RollingOptionPanel


@dataclass(frozen=True)
class FixedStrikeNeed:
    entry_time: pd.Timestamp
    strike: float
    required_offsets: tuple[int, ...]
    outside_available_window: bool


def two_session_window(
    timestamps: pd.DatetimeIndex,
    entry_time: pd.Timestamp,
) -> pd.DatetimeIndex:
    eligible = timestamps[timestamps >= pd.Timestamp(entry_time)]
    if eligible.empty:
        return eligible
    sessions = pd.DatetimeIndex(eligible.normalize().unique()).sort_values()
    if len(sessions) >= 2:
        cutoff = sessions[1] + pd.Timedelta(hours=15, minutes=15)
    else:
        cutoff = sessions[0] + pd.Timedelta(days=1, hours=15, minutes=15)
    return eligible[eligible <= cutoff]


def required_offsets_for_fixed_strike(
    base_panel: RollingOptionPanel,
    *,
    option_type: str,
    entry_offset: int,
    signal_complete: pd.Timestamp,
    strike_interval: float,
    max_offset: int = 3,
    minimum_entry_latency_minutes: int = 1,
) -> FixedStrikeNeed | None:
    """Infer only the relative buckets needed to follow one actual strike."""
    if strike_interval <= 0:
        raise ValueError("strike_interval must be positive")
    if minimum_entry_latency_minutes != 1:
        raise ValueError(
            "minimum_entry_latency_minutes is preregistered at one"
        )
    signal_complete = pd.Timestamp(signal_complete)
    prior_timestamps = base_panel.timestamps[
        base_panel.timestamps < signal_complete
    ]
    entry_not_before = signal_complete + pd.Timedelta(
        minutes=minimum_entry_latency_minutes
    )
    entry_timestamps = base_panel.timestamps[
        base_panel.timestamps >= entry_not_before
    ]
    if prior_timestamps.empty or entry_timestamps.empty:
        return None
    selection_time = prior_timestamps[-1]
    entry_time = entry_timestamps[0]
    selection = base_panel.relative_bar(
        option_type,
        entry_offset,
        selection_time,
    )
    if selection is None:
        return None
    required = {int(entry_offset)}
    outside = False
    for timestamp in two_session_window(base_panel.timestamps, entry_time):
        relative = base_panel.relative_bar(option_type, entry_offset, timestamp)
        if relative is None:
            continue
        # Dhan's ATM+N label means N strike intervals above the instantaneous
        # ATM strike for both calls and puts.
        atm_strike = relative.strike - entry_offset * strike_interval
        needed = int(
            round((selection.strike - atm_strike) / strike_interval)
        )
        if abs(needed) > max_offset:
            outside = True
        else:
            required.add(needed)
    return FixedStrikeNeed(
        entry_time=entry_time,
        strike=selection.strike,
        required_offsets=tuple(sorted(required)),
        outside_available_window=outside,
    )
