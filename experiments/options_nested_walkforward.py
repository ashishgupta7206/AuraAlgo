"""Nested walk-forward robustness test across multiple NIFTY lot regimes.

Each non-overlapping test block uses only a rule selected from earlier
train/validation data.  The candidate grid and 1.5x-cost selection gate are
fixed before any fold's test P&L is read.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from kronos_dhan.config import load_config
from kronos_dhan.dhan_client import DhanClient
from kronos_dhan.option_backtest import (
    adverse_tick_stress,
    block_bootstrap_mean_lower_bound,
    build_daily_features,
    default_candidate_grid,
    nifty_weekly_lot_size,
    performance_metrics,
    stress_trades,
    walk_forward_evaluate,
)
from kronos_dhan.option_costs import OptionCostModel
from kronos_dhan.option_history import fetch_rolling_option_panel

OUT_DIR = ROOT / "data_cache" / "options_nested"
MAX_OFFSET = 10


def _strict_json(value):
    """Replace non-finite research statistics with JSON null."""
    if isinstance(value, dict):
        return {key: _strict_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_strict_json(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2024-01-01")
    parser.add_argument(
        "--end", default=(date.today() - timedelta(days=1)).isoformat()
    )
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()

    start = pd.Timestamp(args.start).date()
    end = pd.Timestamp(args.end).date()
    cfg = load_config()
    client = DhanClient(cfg["dhan_client_id"], cfg["dhan_access_token"])
    print(
        f"Nested WFO data: NIFTY {start} .. {end}, ATM +/- {MAX_OFFSET}, 15m",
        flush=True,
    )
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
        refresh=args.refresh,
    )
    print(
        f"Panel: {len(panel.frames)} series, {len(panel.timestamps)} timestamps",
        flush=True,
    )
    features = build_daily_features(panel)
    print(
        f"Complete sessions: {len(features)} "
        f"({features['date'].min().date()} .. {features['date'].max().date()})",
        flush=True,
    )

    costs = OptionCostModel()
    candidates = default_candidate_grid()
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
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    features.to_parquet(OUT_DIR / "features.parquet", index=False)
    folds.to_csv(OUT_DIR / "folds.csv", index=False)
    oos.to_csv(OUT_DIR / "oos_trades.csv", index=False)

    base = performance_metrics(oos)
    stress15 = performance_metrics(stress_trades(oos, 1.5))
    stress20 = performance_metrics(stress_trades(oos, 2.0))
    stress15_tick = adverse_tick_stress(stress_trades(oos, 1.5))
    stress15_tick_metrics = performance_metrics(stress15_tick)
    weekly_block_lcb95 = block_bootstrap_mean_lower_bound(
        stress15_tick, value_column="net_r"
    )
    selected = folds[folds["status"] == "SELECTED"] if not folds.empty else folds
    positive15_all_folds = (
        float((folds.get("test_stress15_mean_r", pd.Series(dtype=float)) > 0).sum())
        / len(folds)
        if len(folds)
        else 0.0
    )
    selected_fraction = float(len(selected) / len(folds)) if len(folds) else 0.0
    exit_penalties = (
        int((oos["data_status"] == "MISSING_EXIT_MAX_LOSS").sum())
        if not oos.empty
        else 0
    )
    gate_checks = {
        "at_least_8_selected_folds": len(selected) >= 8,
        "selected_fold_fraction_at_least_75pct": selected_fraction >= 0.75,
        "at_least_100_oos_trades": base["trades"] >= 100,
        "no_oos_missing_exit_imputations": exit_penalties == 0,
        "positive_mean_r_at_1_5x_costs": stress15["mean_r"] > 0,
        "positive_mean_r_at_2x_costs": stress20["mean_r"] > 0,
        "positive_after_1_5x_plus_one_tick_per_fill": (
            stress15_tick_metrics["mean_r"] > 0
        ),
        "weekly_block_bootstrap_lcb95_above_zero": weekly_block_lcb95 > 0,
        "base_daily_hac_t_stat_at_least_2": base["daily_hac_t_stat"] >= 2.0,
        "positive_1_5x_all_fold_fraction_at_least_70pct": (
            positive15_all_folds >= 0.70
        ),
    }
    verdict = "RESEARCH_SCREEN_PASS" if all(gate_checks.values()) else "REJECT"
    manifest = {
        "generated_at": pd.Timestamp.now().isoformat(),
        "research_revision": "nested-fixed-strike-causal-max-loss-v1",
        "start": start.isoformat(),
        "end": end.isoformat(),
        "complete_sessions": int(len(features)),
        "candidate_count": int(len(candidates)),
        "fold_count": int(len(folds)),
        "relative_option_window": f"ATM +/- {MAX_OFFSET}",
        "cost_model": asdict(costs),
        "lot_schedule": {
            "before_2024-04-26": 50,
            "2024-04-26_through_2024-12-19": 25,
            "2024-12-20_through_2025-12-23": 75,
            "from_2025-12-24": 65,
        },
        "base": base,
        "stress_1_5x": stress15,
        "stress_2_0x": stress20,
        "stress_1_5x_plus_one_tick_per_fill": stress15_tick_metrics,
        "weekly_block_bootstrap_net_r_lcb95": weekly_block_lcb95,
        "selected_fold_fraction": selected_fraction,
        "positive_1_5x_all_fold_fraction": positive15_all_folds,
        "oos_missing_exit_max_loss_penalties": exit_penalties,
        "missing_exit_policy": (
            "never drop an entered trade; assign full defined-risk max loss "
            "plus conservative exit fee/slippage reserve"
        ),
        "gate_checks": gate_checks,
        "verdict": verdict,
        "limitations": [
            "rolling candles do not contain historical bid/ask or queue position",
            f"fixed strikes outside ATM +/- {MAX_OFFSET} receive a max-loss penalty",
            "candidate selection risk remains despite nested walk-forward",
            "the historical lockbox has been inspected during development",
            "a screen pass is not a deployment gate and still requires a new forward sample",
        ],
    }
    (OUT_DIR / "manifest.json").write_text(
        json.dumps(
            _strict_json(manifest),
            indent=2,
            default=str,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    print("\nFold results:")
    columns = [
        "fold",
        "test_start",
        "test_end",
        "winner",
        "test_trades",
        "test_total_net",
        "test_stress15_total",
        "test_stress20_total",
    ]
    print(folds.reindex(columns=columns).to_string(index=False) if len(folds) else "no folds")
    print(f"\naggregate base: {base}")
    print(f"aggregate 1.5x: {stress15}")
    print(f"aggregate 2.0x: {stress20}")
    print(f"aggregate 1.5x + one adverse tick/fill: {stress15_tick_metrics}")
    print(f"weekly block-bootstrap 95% lower bound (net R): {weekly_block_lcb95}")
    print(f"gate checks: {gate_checks}")
    print(f"VERDICT: {verdict}")


if __name__ == "__main__":
    main()
