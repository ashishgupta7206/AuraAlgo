"""Nested walk-forward screen restricted to buying NIFTY options.

The frozen grid contains outright ATM calls/puts after 10:00 momentum and ATM
straddles when causal HAR realized-volatility forecasts exceed the premium
hurdle.  It has no order route.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import date, timedelta
import json
import math
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from kronos_dhan.config import load_config
from kronos_dhan.dhan_client import DhanClient
from kronos_dhan.option_backtest import (
    adverse_tick_stress,
    block_bootstrap_mean_lower_bound,
    build_daily_features,
    long_premium_candidate_grid,
    nifty_weekly_lot_size,
    performance_metrics,
    stress_trades,
    walk_forward_evaluate,
)
from kronos_dhan.option_costs import OptionCostModel
from kronos_dhan.option_history import fetch_rolling_option_panel

OUT = ROOT / "data_cache" / "options_long_premium"
MAX_OFFSET = 10


def _strict(value):
    if isinstance(value, dict):
        return {key: _strict(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_strict(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def run(start: str, end: str, *, refresh: bool = False) -> dict:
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
        refresh=refresh,
    )
    features = build_daily_features(panel)
    candidates = long_premium_candidate_grid()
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
        cost_model=costs,
    )
    OUT.mkdir(parents=True, exist_ok=True)
    features.to_parquet(OUT / "features.parquet", index=False)
    folds.to_csv(OUT / "folds.csv", index=False)
    oos.to_csv(OUT / "oos_trades.csv", index=False)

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
    positive_fold_fraction = (
        float(
            folds.get(
                "test_stress15_mean_r",
                pd.Series(-math.inf, index=folds.index, dtype=float),
            )
            .fillna(-math.inf)
            .gt(0)
            .mean()
        )
        if len(folds)
        else 0.0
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
    report = {
        "status": "complete",
        "strategy_scope": "option purchases only",
        "start": str(start),
        "end": str(end),
        "complete_sessions": int(len(features)),
        "candidate_count": len(candidates),
        "candidates": [candidate.key for candidate in candidates],
        "expired_option_expiry_code": 1,
        "expired_option_expiry_meaning": "near expiry (current one-based endpoint)",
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
        "verdict": "RESEARCH_SCREEN_PASS" if all(gates.values()) else "REJECT",
        "live_orders_enabled": False,
    }
    (OUT / "manifest.json").write_text(
        json.dumps(_strict(report), indent=2, allow_nan=False),
        encoding="utf-8",
    )
    print(folds.to_string(index=False) if len(folds) else "no folds")
    print(json.dumps(_strict(report), indent=2, allow_nan=False))
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2024-01-01")
    parser.add_argument(
        "--end",
        default=(date.today() - timedelta(days=1)).isoformat(),
    )
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    run(args.start, args.end, refresh=args.refresh)


if __name__ == "__main__":
    main()
