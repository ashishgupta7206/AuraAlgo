"""Triple-barrier outcome labeling (López de Prado) with net-of-cost R.

For each historical signal: walk forward through subsequent bars until the
stop (lower barrier), the target (upper barrier) or the time barrier is hit.
When stop AND target are both touched inside one bar, we assume the LOSS
(conservative — intrabar path is unknown).

label = 1  iff the trade made money NET of transaction costs
(meta-labeling target: "was acting on this signal profitable").
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from ..costs import CostModel


@dataclass
class BarrierOutcome:
    label: int            # 1 = profitable net of costs
    gross_r: float        # R-multiple before costs
    net_r: float          # R-multiple after costs
    bars_held: int
    exit_reason: str      # target | stop | stop_gap | time
    exit_time: pd.Timestamp
    exit_price: float


def triple_barrier_outcome(
    df: pd.DataFrame,
    event_pos: int,
    entry: float,
    stop: float,
    target: float,
    max_bars: int,
    cost_model: CostModel,
    qty: int = 1,
) -> BarrierOutcome | None:
    """Label the signal at integer position event_pos of df. None if history ends
    before any barrier can resolve (event too close to the end of data)."""
    if entry <= stop:
        return None
    last_pos = min(event_pos + max_bars, len(df) - 1)
    if last_pos <= event_pos:
        return None

    exit_price, exit_reason, exit_pos = None, None, None
    for j in range(event_pos + 1, last_pos + 1):
        op = float(df["open"].iloc[j])
        lo = float(df["low"].iloc[j])
        hi = float(df["high"].iloc[j])
        # A stop cannot fill at the stale stop price after a gap through it.
        # Use the next executable bar open for adverse gaps.
        if op <= stop:
            exit_price, exit_reason, exit_pos = op, "stop_gap", j
            break
        if lo <= stop:                       # loss first when ambiguous
            exit_price, exit_reason, exit_pos = stop, "stop", j
            break
        if hi >= target:
            exit_price, exit_reason, exit_pos = target, "target", j
            break

    if exit_price is None:
        # time barrier: exit at close of the last examined bar
        if last_pos < event_pos + max_bars:
            return None  # data ran out before the vertical barrier — unresolved
        exit_pos = last_pos
        exit_price = float(df["close"].iloc[exit_pos])
        exit_reason = "time"

    risk = entry - stop
    gross_r = (exit_price - entry) / risk
    cost_r = cost_model.round_trip_r(entry, exit_price, stop, qty)
    net_r = gross_r - cost_r
    return BarrierOutcome(
        label=int(net_r > 0),
        gross_r=round(gross_r, 4),
        net_r=round(net_r, 4),
        bars_held=exit_pos - event_pos,
        exit_reason=exit_reason,
        exit_time=df.index[exit_pos],
        exit_price=round(exit_price, 2),
    )
