"""Execution-parity tests for the option research engine."""

from __future__ import annotations

import sys
from datetime import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from kronos_dhan.option_backtest import (
    Candidate,
    LegSpec,
    _structure_for,
    adverse_tick_stress,
    block_bootstrap_mean_lower_bound,
    build_daily_features,
    chronological_splits,
    execute_historical_structure,
    hac_t_stat,
    kronos_long_premium_candidate_grid,
    long_premium_candidate_grid,
    nifty_weekly_lot_size,
    performance_metrics,
    run_candidate_history,
)
from kronos_dhan.option_costs import OptionCostModel
from kronos_dhan.option_history import RollingOptionPanel


INDEX = pd.DatetimeIndex(
    [
        "2026-07-01 10:00",
        "2026-07-01 10:15",
        "2026-07-01 15:15",
    ],
    name="time",
)


def _frame(strikes, opens, closes):
    return pd.DataFrame(
        {
            "open": opens,
            "high": [max(a, b) + 0.5 for a, b in zip(opens, closes)],
            "low": [min(a, b) - 0.5 for a, b in zip(opens, closes)],
            "close": closes,
            "iv": [15.0, 15.0, 14.0],
            "volume": [10_000, 10_000, 10_000],
            "strike": strikes,
            "oi": [100_000, 100_000, 100_000],
            "spot": [100, 101, 110],
        },
        index=INDEX,
    )


def _panel():
    return RollingOptionPanel(
        {
            # At exit ATM has changed; the original 100 call moved to ATM-1.
            ("CALL", 0): _frame([100, 100, 110], [5, 6, 8], [6, 7, 8]),
            ("CALL", -1): _frame([90, 90, 100], [10, 11, 10], [11, 12, 12]),
            # The original 120 short leg moved from ATM+2 to ATM+1.
            ("CALL", 2): _frame([120, 120, 130], [1.5, 2, 0.5], [2, 2, 0.5]),
            ("CALL", 1): _frame([110, 110, 120], [3, 3, 1], [3, 3, 2]),
        }
    )


def test_next_bar_open_and_fixed_contract_exit_are_used():
    result = execute_historical_structure(
        _panel(),
        trade_date=pd.Timestamp("2026-07-01"),
        strategy="test",
        direction="up",
        specs=[LegSpec("buy", "CALL", 0), LegSpec("sell", "CALL", 2)],
        lot_size=65,
        cost_model=OptionCostModel(slippage_pct_per_side=0.0),
    )
    assert result is not None
    assert result.legs[0].entry_price == 6  # 10:15 open, not 10:00 close
    assert result.legs[0].exit_price == 10  # 15:15 open of fixed 100 call
    assert result.legs[1].exit_price == 1   # 15:15 open of fixed 120 call
    assert result.gross_pnl == 325
    assert result.net_pnl < result.gross_pnl
    assert result.max_loss > (6 - 2) * 65


def test_cost_stress_only_makes_results_worse():
    kwargs = dict(
        panel=_panel(),
        trade_date=pd.Timestamp("2026-07-01"),
        strategy="test",
        direction="up",
        specs=[LegSpec("buy", "CALL", 0), LegSpec("sell", "CALL", 2)],
        lot_size=65,
        cost_model=OptionCostModel(slippage_pct_per_side=0.0),
    )
    base = execute_historical_structure(**kwargs, cost_multiplier=1.0)
    stress = execute_historical_structure(**kwargs, cost_multiplier=1.5)
    assert base is not None and stress is not None
    assert stress.estimated_costs > base.estimated_costs
    assert stress.net_pnl < base.net_pnl


def test_adverse_tick_stress_charges_every_leg_entry_and_exit():
    result = execute_historical_structure(
        _panel(),
        trade_date=pd.Timestamp("2026-07-01"),
        strategy="test",
        direction="up",
        specs=[LegSpec("buy", "CALL", 0), LegSpec("sell", "CALL", 2)],
        lot_size=65,
        cost_model=OptionCostModel(slippage_pct_per_side=0.0),
    )
    assert result is not None
    base = pd.DataFrame([result.to_dict()])
    stressed = adverse_tick_stress(base, tick_size=0.05, ticks_per_execution=1)
    expected_extra = 2 * 2 * 65 * 0.05
    assert abs(
        stressed["estimated_costs"].iloc[0]
        - base["estimated_costs"].iloc[0]
        - expected_extra
    ) < 1e-9
    assert stressed["net_pnl"].iloc[0] < base["net_pnl"].iloc[0]


def test_week_block_bootstrap_lower_bound_tracks_edge_sign():
    dates = pd.date_range("2026-01-01", periods=70, freq="D")
    positive = pd.DataFrame({"date": dates, "net_r": [0.2] * len(dates)})
    negative = pd.DataFrame({"date": dates, "net_r": [-0.2] * len(dates)})
    assert block_bootstrap_mean_lower_bound(positive, samples=200) > 0
    assert block_bootstrap_mean_lower_bound(negative, samples=200) < 0


def test_missing_fixed_exit_is_max_loss_penalized_not_dropped():
    panel = RollingOptionPanel(
        {
            # Both entry strikes leave the available relative window by exit.
            ("CALL", 0): _frame([100, 100, 110], [5, 6, 8], [6, 7, 8]),
            ("CALL", 2): _frame([120, 120, 130], [1.5, 2, 0.5], [2, 2, 0.5]),
        }
    )
    result = execute_historical_structure(
        panel,
        trade_date=pd.Timestamp("2026-07-01"),
        strategy="test",
        direction="up",
        specs=[LegSpec("buy", "CALL", 0), LegSpec("sell", "CALL", 2)],
        lot_size=65,
        cost_model=OptionCostModel(slippage_pct_per_side=0.0),
    )
    assert result is not None
    assert result.data_status == "MISSING_EXIT_MAX_LOSS"
    assert len(result.missing_exit_legs) == 2
    assert result.net_pnl == -result.max_loss
    assert result.net_r == -1.0

    features = pd.DataFrame(
        [
            {
                "date": pd.Timestamp("2026-07-01"),
                "intraday_mom_pct": 0.5,
                "trend_5d_pct": 1.0,
                "har_rv_ann": 12.0,
                "atm_iv": 14.0,
                "forecast_to_straddle": 1.0,
                "iv_to_forecast": 1.0,
            }
        ]
    )
    history = run_candidate_history(
        panel,
        features,
        Candidate("debit_momentum", threshold=0.1, wing=2),
        lot_size=65,
        cost_model=OptionCostModel(slippage_pct_per_side=0.0),
    )
    assert len(history.trades) == 1
    coverage = history.coverage()
    assert coverage["signals"] == 1
    assert coverage["missing_exit_penalties"] == 1
    assert coverage["fixed_exit_coverage"] == 0.0


def _causal_feature_panel(*, last_close_spot: float, entry_option_open: float):
    days = pd.bdate_range("2026-06-22", periods=7)
    index = pd.DatetimeIndex(
        [
            day + pd.Timedelta(hours=hour, minutes=minute)
            for day in days
            for hour, minute in ((10, 0), (10, 15), (15, 15))
        ],
        name="time",
    )
    spots = []
    for day_number, _ in enumerate(days):
        base = 100.0 + day_number
        spots.extend([base, base + 0.1, base + 0.2])
    spots[-1] = last_close_spot

    def option_frame(option_type):
        opens = [5.0] * len(index)
        opens[-2] = entry_option_open
        closes = [5.0] * len(index)
        return pd.DataFrame(
            {
                "open": opens,
                "high": [6.0] * len(index),
                "low": [4.0] * len(index),
                "close": closes,
                "iv": [15.0] * len(index),
                "volume": [10_000.0] * len(index),
                "strike": [100.0] * len(index),
                "oi": [100_000.0] * len(index),
                "spot": spots,
            },
            index=index,
        )

    return RollingOptionPanel(
        {
            ("CALL", 0): option_frame("CALL"),
            ("PUT", 0): option_frame("PUT"),
        }
    )


def test_daily_features_do_not_use_current_close_or_entry_fill_to_signal():
    base = build_daily_features(
        _causal_feature_panel(last_close_spot=106.2, entry_option_open=5.0)
    )
    changed_future = build_daily_features(
        _causal_feature_panel(last_close_spot=250.0, entry_option_open=50.0)
    )
    assert len(base) == len(changed_future) == 7
    left = base.iloc[-1]
    right = changed_future.iloc[-1]
    assert left["trend_5d_pct"] == right["trend_5d_pct"]
    assert left["straddle_signal"] == right["straddle_signal"]


def test_chronological_splits_are_disjoint_and_ordered():
    features = pd.DataFrame({"date": pd.date_range("2026-01-01", periods=10)})
    splits = chronological_splits(features)
    assert not (splits["train"] & splits["validation"])
    assert not (splits["train"] & splits["test"])
    assert not (splits["validation"] & splits["test"])
    assert max(splits["train"]) < min(splits["validation"]) < min(splits["test"])


def test_nifty_weekly_lot_schedule_uses_point_in_time_sizes():
    assert nifty_weekly_lot_size(pd.Timestamp("2024-04-25")) == 50
    assert nifty_weekly_lot_size(pd.Timestamp("2024-04-26")) == 25
    assert nifty_weekly_lot_size(pd.Timestamp("2024-12-19")) == 25
    assert nifty_weekly_lot_size(pd.Timestamp("2024-12-20")) == 75
    assert nifty_weekly_lot_size(pd.Timestamp("2025-12-23")) == 75
    assert nifty_weekly_lot_size(pd.Timestamp("2025-12-24")) == 65


def test_long_premium_grid_never_creates_a_short_option_leg():
    row = pd.Series(
        {
            "intraday_mom_pct": 0.5,
            "trend_5d_pct": 1.0,
            "forecast_to_straddle": 2.0,
            "iv_to_forecast": 0.5,
        }
    )
    candidates = long_premium_candidate_grid()
    assert candidates
    for candidate in candidates:
        structure = _structure_for(candidate, row)
        assert structure is not None
        _, legs = structure
        assert legs
        assert all(leg.side == "buy" for leg in legs)


def test_kronos_grid_never_creates_a_short_option_leg():
    row = pd.Series(
        {
            "intraday_mom_pct": 0.0,
            "trend_5d_pct": 0.0,
            "terminal_q50_pct": 0.5,
            "kronos_direction_score_pct": 0.5,
            "kronos_forecast_to_straddle": 2.0,
            "kronos_rv_to_implied": 2.0,
        }
    )
    for candidate in kronos_long_premium_candidate_grid():
        structure = _structure_for(candidate, row)
        assert structure is not None
        _, legs = structure
        assert legs
        assert all(leg.side == "buy" for leg in legs)


def test_kronos_history_uses_requested_one_hour_exit():
    index = pd.DatetimeIndex(
        [
            "2026-07-01 10:00",
            "2026-07-01 10:15",
            "2026-07-01 11:15",
        ],
        name="time",
    )
    frame = pd.DataFrame(
        {
            "open": [5.0, 6.0, 9.0],
            "high": [6.0, 7.0, 10.0],
            "low": [4.0, 5.0, 8.0],
            "close": [5.5, 6.5, 9.5],
            "iv": [15.0] * 3,
            "volume": [10_000.0] * 3,
            "strike": [100.0] * 3,
            "oi": [100_000.0] * 3,
            "spot": [100.0, 101.0, 102.0],
        },
        index=index,
    )
    features = pd.DataFrame(
        [
            {
                "date": pd.Timestamp("2026-07-01"),
                "intraday_mom_pct": 0.0,
                "trend_5d_pct": 0.0,
                "har_rv_ann": 12.0,
                "atm_iv": 15.0,
                "forecast_to_straddle": 1.0,
                "iv_to_forecast": 1.0,
                "terminal_q50_pct": 0.5,
                "kronos_direction_score_pct": 0.5,
            }
        ]
    )
    history = run_candidate_history(
        RollingOptionPanel({("CALL", 0): frame}),
        features,
        Candidate("kronos_long_direction", threshold=0.1, wing=0),
        lot_size=65,
        cost_model=OptionCostModel(slippage_pct_per_side=0.0),
        entry_time=time(10, 15),
        exit_time=time(11, 15),
    )
    assert len(history.trades) == 1
    trade = history.trades.iloc[0]
    assert trade["entry_time"].endswith("10:15:00")
    assert trade["exit_time"].endswith("11:15:00")
    assert trade["gross_pnl"] == (9.0 - 6.0) * 65


def test_performance_metrics_reports_daily_hac_t_stat():
    returns = pd.Series(
        [0.10, 0.08, 0.12, 0.09, 0.11, 0.07, 0.13, 0.06, 0.14, 0.05]
    )
    trades = pd.DataFrame(
        {
            "date": pd.date_range("2026-01-01", periods=len(returns), freq="D"),
            "net_pnl": returns * 100.0,
            "net_r": returns,
        }
    )
    metrics = performance_metrics(trades)
    assert metrics["daily_hac_t_stat"] == hac_t_stat(returns)
    assert metrics["daily_hac_t_stat"] > 0


if __name__ == "__main__":
    test_next_bar_open_and_fixed_contract_exit_are_used()
    test_cost_stress_only_makes_results_worse()
    test_adverse_tick_stress_charges_every_leg_entry_and_exit()
    test_week_block_bootstrap_lower_bound_tracks_edge_sign()
    test_missing_fixed_exit_is_max_loss_penalized_not_dropped()
    test_daily_features_do_not_use_current_close_or_entry_fill_to_signal()
    test_chronological_splits_are_disjoint_and_ordered()
    test_nifty_weekly_lot_schedule_uses_point_in_time_sizes()
    print("Option-backtest tests passed.")
