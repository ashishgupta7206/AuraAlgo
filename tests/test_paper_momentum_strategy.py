"""Causality and construction tests for the frozen paper-momentum strategy."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from experiments.paper_momentum_strategy import (
    MAX_NAME_WEIGHT,
    _capped_proportional_weights,
    build_paper_momentum_weights,
)


def _synthetic_prices(periods: int = 330) -> tuple[pd.DataFrame, pd.Series]:
    dates = pd.bdate_range("2025-01-01", periods=periods)
    stocks = {}
    for number in range(20):
        stocks[f"S{number:02d}"] = 100.0 * np.exp(
            np.arange(periods) * (0.0002 + number * 0.00002)
        )
    nifty = pd.Series(
        100.0 * np.exp(np.arange(periods) * 0.0003),
        index=dates,
        name="NIFTY",
    )
    return pd.DataFrame(stocks, index=dates), nifty


def test_capped_weights_sum_to_one_and_obey_cap() -> None:
    values = pd.Series({f"S{i}": float(i + 1) for i in range(20)})
    weights = _capped_proportional_weights(values, cap=MAX_NAME_WEIGHT)
    assert abs(weights.sum() - 1.0) < 1e-12
    assert weights.max() <= MAX_NAME_WEIGHT + 1e-12


def test_weights_are_empty_before_the_frozen_lookback() -> None:
    stocks, nifty = _synthetic_prices()
    weights, _ = build_paper_momentum_weights(stocks, nifty)
    assert weights.iloc[:252].abs().sum().sum() == 0.0


def test_future_price_change_cannot_change_earlier_weights() -> None:
    stocks, nifty = _synthetic_prices()
    original, _ = build_paper_momentum_weights(stocks, nifty)
    changed = stocks.copy()
    changed.iloc[-20:, 0] *= 10.0
    revised, _ = build_paper_momentum_weights(changed, nifty)
    cutoff = stocks.index[-21]
    pd.testing.assert_frame_equal(
        original.loc[:cutoff],
        revised.loc[:cutoff],
    )


def test_negative_nifty_twelve_month_trend_moves_to_cash() -> None:
    stocks, nifty = _synthetic_prices()
    falling_nifty = nifty.copy()
    falling_nifty.iloc[252:] = np.linspace(
        falling_nifty.iloc[0] * 0.9,
        falling_nifty.iloc[0] * 0.7,
        len(falling_nifty) - 252,
    )
    weights, decisions = build_paper_momentum_weights(stocks, falling_nifty)
    risk_off_dates = pd.to_datetime(decisions.loc[~decisions["risk_on"], "date"])
    assert len(risk_off_dates) > 0
    for date in risk_off_dates:
        assert weights.loc[date].sum() == 0.0


if __name__ == "__main__":
    test_capped_weights_sum_to_one_and_obey_cap()
    test_weights_are_empty_before_the_frozen_lookback()
    test_future_price_change_cannot_change_earlier_weights()
    test_negative_nifty_twelve_month_trend_moves_to_cash()
    print("Paper-momentum strategy tests passed.")
