import pandas as pd

from kronos_dhan.kronos_model import Forecast, ForecastDistribution
from kronos_dhan.option_kronos import (
    implied_horizon_move_pct,
    kronos_scenario_features,
    volatility_edge_pct,
)


class FakeForecaster:
    cfg = {"model": "fake"}

    def __init__(self):
        self.calls = []

    def forecast_distribution(self, frame, timeframe, horizon, path_count):
        self.calls.append((timeframe, frame.index[-1], len(frame), horizon, path_count))
        paths = []
        last = float(frame["close"].iloc[-1])
        index = pd.date_range(frame.index[-1] + pd.Timedelta(minutes=1), periods=horizon, freq="min")
        for shift in (-0.01, 0.01):
            pred = pd.DataFrame(
                {
                    "open": last,
                    "high": last * (1 + shift),
                    "low": last * (1 + shift),
                    "close": [last * (1 + shift * (i + 1) / horizon) for i in range(horizon)],
                    "volume": 100,
                    "amount": 100 * last,
                },
                index=index,
            )
            paths.append(Forecast(timeframe, last, pred, 0, last, last, shift * 100))
        return ForecastDistribution(timeframe, tuple(paths), 0.5, -1, 0, 1, 1, 1)


def _bars(start, periods, frequency):
    index = pd.date_range(start, periods=periods, freq=frequency)
    return pd.DataFrame(
        {
            "open": 100.0,
            "high": 101.0,
            "low": 99.0,
            "close": 100.0,
            "volume": 100.0,
        },
        index=index,
    )


def test_kronos_context_is_completed_and_cached(tmp_path):
    fake = FakeForecaster()
    five = _bars("2026-01-01 09:15", 100, "5min")
    one = _bars("2026-01-01 09:15", 520, "1min")
    timestamp = pd.Timestamp("2026-01-01 15:00")
    first = kronos_scenario_features(
        fake,
        symbol="X",
        timestamp=timestamp,
        five_minute=five,
        one_minute=one,
        path_count=2,
        cache_root=tmp_path,
    )
    second = kronos_scenario_features(
        fake,
        symbol="X",
        timestamp=timestamp,
        five_minute=five,
        one_minute=one,
        path_count=2,
        cache_root=tmp_path,
    )
    assert first == second
    assert len(fake.calls) == 2
    assert fake.calls[0][1] <= timestamp
    assert fake.calls[1][1] <= timestamp + pd.Timedelta(minutes=4)
    assert first["kronos_5m_3_p_up_raw"] == 0.5


def test_volatility_edge_compares_same_horizon_units():
    implied = implied_horizon_move_pct(20.0, 375)
    assert 1.2 < implied < 1.3
    assert volatility_edge_pct(2.0, 20.0, 375) > 0
