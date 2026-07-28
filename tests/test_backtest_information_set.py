"""No-look-ahead and executable-price checks for the equity backtester."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from kronos_dhan.backtest import _closed_slice, _intraday_holding_bars
from kronos_dhan.costs import CostModel
from kronos_dhan.ml.labeling import triple_barrier_outcome


def test_higher_timeframe_bar_is_visible_only_after_close():
    frame = pd.DataFrame(
        {"close": [100.0, 101.0]},
        index=pd.to_datetime(["2026-07-01 09:15", "2026-07-01 10:15"]),
    )
    assert _closed_slice(frame, "1h", pd.Timestamp("2026-07-01 10:00")).empty
    visible = _closed_slice(frame, "1h", pd.Timestamp("2026-07-01 10:15"))
    assert list(visible.index) == [pd.Timestamp("2026-07-01 09:15")]


def test_intraday_horizon_never_crosses_session():
    index = pd.to_datetime(
        [
            "2026-07-01 15:00",
            "2026-07-01 15:15",
            "2026-07-02 09:15",
            "2026-07-02 09:30",
        ]
    )
    frame = pd.DataFrame({"close": [1, 1, 1, 1]}, index=index)
    assert _intraday_holding_bars(frame, 0, 25, "INTRADAY") == 1
    assert _intraday_holding_bars(frame, 1, 25, "INTRADAY") == 0
    assert _intraday_holding_bars(frame, 1, 25, "CNC") == 25


def test_stop_gap_fills_at_open_not_stale_stop():
    frame = pd.DataFrame(
        {
            "open": [100.0, 95.0, 95.0],
            "high": [101.0, 97.0, 96.0],
            "low": [99.0, 94.0, 94.0],
            "close": [100.0, 95.0, 95.0],
        },
        index=pd.date_range("2026-07-01 10:00", periods=3, freq="15min"),
    )
    outcome = triple_barrier_outcome(
        frame, 0, 100.0, 98.0, 104.0, 2, CostModel(), 1
    )
    assert outcome is not None
    assert outcome.exit_reason == "stop_gap"
    assert outcome.exit_price == 95.0
    assert outcome.gross_r < -1.0


if __name__ == "__main__":
    test_higher_timeframe_bar_is_visible_only_after_close()
    test_intraday_horizon_never_crosses_session()
    test_stop_gap_fills_at_open_not_stale_stop()
    print("Backtest information-set tests passed.")
