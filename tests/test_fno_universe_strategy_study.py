"""Offline causality and universe-parsing checks for the broad F&O study."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from experiments.fno_universe_strategy_study import (
    benchmark_relative_metrics,
    breakout_state,
    current_fno_underlyings,
    portfolio_returns,
    rebalance_rank_weights,
)


def test_portfolio_signal_first_earns_next_day_return() -> None:
    dates = pd.date_range("2026-01-01", periods=4, freq="D")
    close = pd.DataFrame({"A": [100.0, 110.0, 99.0, 99.0]}, index=dates)
    signals = pd.DataFrame({"A": [1.0, 0.0, 0.0, 0.0]}, index=dates)
    result = portfolio_returns(close, signals, one_way_cost=0.0015)
    assert result.loc[dates[0], "gross_return"] == 0.0
    assert abs(result.loc[dates[1], "gross_return"] - 0.10) < 1e-12
    assert abs(result.loc[dates[1], "net_return"] - 0.0985) < 1e-12
    assert abs(result.loc[dates[2], "net_return"] + 0.0015) < 1e-12
    assert result.loc[dates[1], "gross_exposure"] == 1.0
    assert result.loc[dates[2], "gross_exposure"] == 0.0


def test_breakout_uses_only_prior_window_and_exit_is_stateful() -> None:
    dates = pd.date_range("2026-01-01", periods=5, freq="D")
    close = pd.DataFrame({"A": [1.0, 2.0, 3.0, 4.0, 1.0]}, index=dates)
    state = breakout_state(close, entry_days=2, exit_days=2)
    assert not state.loc[dates[1], "A"]
    assert state.loc[dates[2], "A"]
    assert state.loc[dates[3], "A"]
    assert not state.loc[dates[4], "A"]


def test_rank_selection_has_no_pre_rebalance_weights() -> None:
    dates = pd.date_range("2026-01-01", periods=4, freq="D")
    columns = [f"S{i}" for i in range(10)]
    scores = pd.DataFrame(
        [range(10), range(10), range(10), range(10)],
        index=dates,
        columns=columns,
        dtype=float,
    )
    eligible = pd.DataFrame(True, index=dates, columns=columns)
    weights = rebalance_rank_weights(
        scores,
        eligible,
        every=2,
        fraction=0.20,
        largest=True,
    )
    assert weights.loc[dates[0]].sum() == 0.0
    assert weights.loc[dates[1]].sum() == 1.0
    assert set(weights.loc[dates[1]][weights.loc[dates[1]] > 0].index) == {
        "S8",
        "S9",
    }


def test_hyphenated_fno_underlying_is_not_truncated() -> None:
    columns = [
        "SEM_EXM_EXCH_ID",
        "SEM_SMST_SECURITY_ID",
        "SEM_INSTRUMENT_NAME",
        "SEM_TRADING_SYMBOL",
        "SEM_EXPIRY_DATE",
        "SEM_SERIES",
    ]
    rows = [
        ["NSE", 999, "FUTSTK", "MCDOWELL-N-Aug2026-FUT", "2026-08-25", ""],
        ["NSE", 123, "EQUITY", "MCDOWELL-N", "", "EQ"],
        ["NSE", 13, "INDEX", "NIFTY", "0001-01-01", "X"],
        ["NSE", 25, "INDEX", "BANKNIFTY", "0001-01-01", "X"],
    ]
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / "master.csv"
        pd.DataFrame(rows, columns=columns).to_csv(path, index=False)
        instruments = current_fno_underlyings(
            path,
            as_of=pd.Timestamp("2026-07-28"),
        )
    by_symbol = {item.symbol: item for item in instruments}
    assert by_symbol["MCDOWELL-N"].security_id == "123"
    assert by_symbol["NIFTY"].security_id == "13"
    assert by_symbol["BANKNIFTY"].security_id == "25"


def test_benchmark_relative_metrics_are_zero_for_identical_paths() -> None:
    dates = pd.bdate_range("2026-01-01", periods=40)
    returns = pd.Series([0.001, -0.0005] * 20, index=dates)
    metrics = benchmark_relative_metrics(returns, returns)
    assert metrics["annual_excess_mean"] == 0.0
    assert metrics["relative_total_return"] == 0.0
    assert metrics["positive_excess_halfyear_fraction"] == 0.0


if __name__ == "__main__":
    test_portfolio_signal_first_earns_next_day_return()
    test_breakout_uses_only_prior_window_and_exit_is_stateful()
    test_rank_selection_has_no_pre_rebalance_weights()
    test_hyphenated_fno_underlying_is_not_truncated()
    test_benchmark_relative_metrics_are_zero_for_identical_paths()
    print("F&O universe strategy-study tests passed.")
