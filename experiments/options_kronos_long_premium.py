"""One-hour NIFTY option-buying screen using cached Kronos forecasts."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import time
import json
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from kronos_dhan.config import load_config
from kronos_dhan.dhan_client import DhanClient
from kronos_dhan.option_backtest import (
    adverse_tick_stress,
    block_bootstrap_mean_lower_bound,
    build_daily_features,
    kronos_long_premium_candidate_grid,
    nifty_weekly_lot_size,
    performance_metrics,
    stress_trades,
    walk_forward_evaluate,
)
from kronos_dhan.option_costs import OptionCostModel
from kronos_dhan.option_history import fetch_rolling_option_panel

INDEX_RESEARCH = ROOT / "data_cache" / "index_option_research"
OUT = ROOT / "data_cache" / "options_kronos_long_premium"
ENTRY_TIME = time(10, 15)
EXIT_TIME = time(11, 15)
HORIZON_MINUTES = 60
TRADING_MINUTES_YEAR = 252 * 375
MAX_OFFSET = 10
MIN_ENTRY_VOLUME = 1_000.0
MIN_ENTRY_OI = 5_000.0


def _strict(value):
    if isinstance(value, dict):
        return {key: _strict(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_strict(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def run(*, start: str, end: str, paths: int) -> dict:
    summary_path = INDEX_RESEARCH / f"kronos_5m_12_p{paths}_summary.json"
    if not summary_path.exists():
        raise RuntimeError(f"missing Kronos feature summary: {summary_path}")
    forecast_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if forecast_summary.get("status") != "complete":
        raise RuntimeError("Kronos features are incomplete; refusing option evaluation")
    cfg = load_config()
    client = DhanClient(cfg["dhan_client_id"], cfg["dhan_access_token"])
    panel = fetch_rolling_option_panel(
        client,
        13,
        start,
        end,
        offsets=tuple(range(-MAX_OFFSET, MAX_OFFSET + 1)),
        option_types=("CALL", "PUT"),
        instrument="OPTIDX",
        expiry_flag="WEEK",
        expiry_code=1,
        interval=15,
    )
    features = build_daily_features(panel, exit_time=EXIT_TIME)
    forecasts = pd.read_parquet(
        INDEX_RESEARCH / f"kronos_5m_12_p{paths}.parquet"
    )
    features["date"] = pd.to_datetime(features["date"]).dt.normalize()
    forecasts["date"] = pd.to_datetime(forecasts["date"]).dt.normalize()
    features = features.merge(
        forecasts,
        on="date",
        how="inner",
        validate="one_to_one",
    )
    features["kronos_direction_confidence"] = (
        2.0 * (features["p_terminal_up"] - 0.5).abs()
    )
    features["kronos_direction_score_pct"] = (
        features["terminal_q50_pct"].abs()
        * features["kronos_direction_confidence"]
    )
    features["kronos_forecast_to_straddle"] = (
        features["spot_signal"] * features["range_q50_pct"] / 100.0
    ) / features["straddle_signal"].replace(0.0, np.nan)
    implied_rv = features["atm_iv"] * math.sqrt(
        HORIZON_MINUTES / TRADING_MINUTES_YEAR
    )
    features["kronos_rv_to_implied"] = (
        features["rv_q50_pct"] / implied_rv.replace(0.0, np.nan)
    )

    candidates = kronos_long_premium_candidate_grid()
    costs = OptionCostModel()
    folds, oos = walk_forward_evaluate(
        panel,
        features,
        lot_size=nifty_weekly_lot_size,
        candidates=candidates,
        warmup_sessions=160,
        validation_sessions=50,
        test_sessions=50,
        min_train_trades=25,
        min_validation_trades=6,
        min_entry_volume=MIN_ENTRY_VOLUME,
        min_entry_oi=MIN_ENTRY_OI,
        cost_model=costs,
        entry_time=ENTRY_TIME,
        exit_time=EXIT_TIME,
    )
    OUT.mkdir(parents=True, exist_ok=True)
    features.to_parquet(OUT / f"features_p{paths}.parquet", index=False)
    folds.to_csv(OUT / f"folds_p{paths}.csv", index=False)
    oos.to_csv(OUT / f"oos_trades_p{paths}.csv", index=False)

    base = performance_metrics(oos)
    stress15_frame = stress_trades(oos, 1.5)
    stress20_frame = stress_trades(oos, 2.0)
    tick_frame = adverse_tick_stress(stress15_frame)
    stress15 = performance_metrics(stress15_frame)
    stress20 = performance_metrics(stress20_frame)
    tick = performance_metrics(tick_frame)
    weekly_lcb = block_bootstrap_mean_lower_bound(
        tick_frame,
        value_column="net_r",
    )
    selected = folds[folds["status"].eq("SELECTED")] if len(folds) else folds
    selected_fraction = float(len(selected) / len(folds)) if len(folds) else 0.0
    fold_returns = folds.get(
        "test_stress15_mean_r",
        pd.Series(-math.inf, index=folds.index, dtype=float),
    )
    positive_fold_fraction = (
        float(fold_returns.fillna(-math.inf).gt(0).mean()) if len(folds) else 0.0
    )
    missing = (
        int(oos["data_status"].eq("MISSING_EXIT_MAX_LOSS").sum())
        if len(oos)
        else 0
    )
    gates = {
        "at_least_8_selected_folds": len(selected) >= 8,
        "selected_fold_fraction_at_least_75pct": selected_fraction >= 0.75,
        "at_least_100_oos_trades": base["trades"] >= 100,
        "no_missing_exit_imputations": missing == 0,
        "positive_mean_r_1_5x_costs": stress15["mean_r"] > 0,
        "positive_mean_r_2x_costs": stress20["mean_r"] > 0,
        "positive_1_5x_plus_tick": tick["mean_r"] > 0,
        "weekly_block_lcb95_positive": weekly_lcb > 0,
        "base_daily_hac_t_stat_at_least_2": base["daily_hac_t_stat"] >= 2.0,
        "positive_test_fold_fraction_at_least_70pct": positive_fold_fraction >= 0.70,
    }
    all_gates = all(gates.values())
    verdict = (
        "P2_SCREEN_PROMISING_REQUIRES_P5"
        if all_gates and paths == 2
        else "RESEARCH_SCREEN_PASS"
        if all_gates
        else "REJECT"
    )
    report = {
        "status": "complete",
        "strategy_scope": "one-hour NIFTY option purchases only",
        "start": start,
        "end": end,
        "path_count": paths,
        "forecast_summary": forecast_summary,
        "complete_joined_sessions": int(len(features)),
        "candidate_count": len(candidates),
        "candidates": [candidate.key for candidate in candidates],
        "minimum_entry_volume": MIN_ENTRY_VOLUME,
        "minimum_entry_open_interest": MIN_ENTRY_OI,
        "entry_time": ENTRY_TIME.isoformat(),
        "exit_time": EXIT_TIME.isoformat(),
        "cost_model": asdict(costs),
        "folds": int(len(folds)),
        "selected_folds": int(len(selected)),
        "selected_fold_fraction": selected_fraction,
        "positive_test_fold_fraction_1_5x": positive_fold_fraction,
        "missing_exit_max_loss_penalties": missing,
        "base": base,
        "stress_1_5x": stress15,
        "stress_2x": stress20,
        "stress_1_5x_plus_tick": tick,
        "weekly_block_bootstrap_net_r_lcb95": weekly_lcb,
        "gates": gates,
        "verdict": verdict,
        "live_orders_enabled": False,
    }
    (OUT / f"manifest_p{paths}.json").write_text(
        json.dumps(_strict(report), indent=2, allow_nan=False),
        encoding="utf-8",
    )
    print(folds.to_string(index=False) if len(folds) else "no folds")
    print(json.dumps(_strict(report), indent=2, allow_nan=False))
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2024-01-01")
    parser.add_argument("--end", default="2026-07-27")
    parser.add_argument("--paths", type=int, default=2)
    args = parser.parse_args()
    run(start=args.start, end=args.end, paths=args.paths)


if __name__ == "__main__":
    main()
