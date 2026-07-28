"""Offline scenario-path metrics for Kronos option use."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from kronos_dhan.kronos_model import KronosForecaster


def _frame():
    index = pd.date_range("2026-07-01 09:15", periods=80, freq="15min")
    close = np.linspace(100, 102, len(index))
    frame = pd.DataFrame(
        {
            "open": close,
            "high": close + 0.2,
            "low": close - 0.2,
            "close": close,
            "volume": 10_000.0,
            "amount": close * 10_000.0,
        },
        index=index,
    )
    return frame


class FakePredictor:
    def __init__(self):
        self.calls = 0
        self.last_y_timestamp = None

    def predict(self, df, x_timestamp, y_timestamp, pred_len, **kwargs):
        self.last_y_timestamp = pd.DatetimeIndex(y_timestamp)
        drift = (-0.01, 0.01, 0.02)[self.calls % 3]
        self.calls += 1
        last = float(df["close"].iloc[-1])
        closes = np.linspace(last, last * (1 + drift), pred_len)
        return pd.DataFrame(
            {
                "open": closes,
                "high": closes + 0.2,
                "low": closes - 0.2,
                "close": closes,
                "volume": 10_000.0,
                "amount": closes * 10_000.0,
            },
            index=pd.DatetimeIndex(y_timestamp),
        )


def test_forecast_exposes_terminal_rv_and_uncertainty_paths():
    forecaster = KronosForecaster(
        {
            "context": 80,
            "sample_count": 3,
            "temperature": 1.0,
            "top_p": 0.9,
        }
    )
    forecaster._predictor = FakePredictor()
    one = forecaster.forecast(_frame(), "15m", 4)
    assert one is not None
    assert np.isfinite(one.terminal_move_pct)
    assert one.predicted_rv_pct >= 0
    assert one.predicted_range_pct > 0

    distribution = forecaster.forecast_distribution(
        _frame(), "15m", 4, path_count=3
    )
    assert distribution is not None
    assert len(distribution.paths) == 3
    assert 0 < distribution.p_terminal_up < 1
    assert distribution.terminal_q10_pct < distribution.terminal_q90_pct


def test_forecast_accepts_reviewed_future_session_timestamps():
    forecaster = KronosForecaster(
        {
            "context": 80,
            "sample_count": 1,
            "temperature": 1.0,
            "top_p": 0.9,
        }
    )
    predictor = FakePredictor()
    forecaster._predictor = predictor
    reviewed_sessions = pd.to_datetime(
        ["2026-09-11 09:15", "2026-09-15 09:15"]
    )
    frame = _frame()
    frame.index = pd.date_range(
        "2026-05-22 09:15", periods=len(frame), freq="D"
    )
    frame = frame.loc[frame.index <= pd.Timestamp("2026-09-10 09:15")].tail(80)
    forecast = forecaster.forecast(
        frame,
        "1d",
        2,
        y_timestamps=reviewed_sessions,
    )
    assert forecast is not None
    assert predictor.last_y_timestamp.equals(
        pd.DatetimeIndex(reviewed_sessions)
    )


if __name__ == "__main__":
    test_forecast_exposes_terminal_rv_and_uncertainty_paths()
    test_forecast_accepts_reviewed_future_session_timestamps()
    print("Kronos-distribution tests passed.")
