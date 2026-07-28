"""Walk-forward NIFTY options research using Dhan's rolling history.

This is intentionally not a deployment script.  It reconstructs fixed strikes,
enters on the next 15-minute bar, charges current per-leg costs, selects a rule
using train/validation only, and prints the untouched test result.

Default dates begin with the first NIFTY weekly contract using the current
65-unit lot size (06-Jan-2026), avoiding a silent historical lot-size change.
"""

from __future__ import annotations

import argparse
import json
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
    build_daily_features,
    chronological_splits,
    evaluate_grid,
    performance_metrics,
    run_candidate_history,
    stress_trades,
)
from kronos_dhan.option_costs import OptionCostModel
from kronos_dhan.option_history import fetch_rolling_option_panel

NIFTY_SECURITY_ID = 13
CURRENT_NIFTY_LOT = 65
MAX_OFFSET = 10
DEFAULT_START = "2026-01-06"
OUT_DIR = ROOT / "data_cache" / "options_research"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default=DEFAULT_START)
    parser.add_argument(
        "--end", default=(date.today() - timedelta(days=1)).isoformat()
    )
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()

    start = pd.Timestamp(args.start).date()
    end = pd.Timestamp(args.end).date()
    if end <= start:
        raise SystemExit("--end must be after --start")

    cfg = load_config()
    client = DhanClient(cfg["dhan_client_id"], cfg["dhan_access_token"])
    print(
        f"Fetching/caching NIFTY rolling weekly options {start} .. {end} "
        f"(ATM +/- {MAX_OFFSET}, CALL+PUT, 15m)",
        flush=True,
    )
    panel = fetch_rolling_option_panel(
        client,
        NIFTY_SECURITY_ID,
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
        f"Panel ready: {len(panel.frames)} relative series, "
        f"{len(panel.timestamps)} unique timestamps",
        flush=True,
    )

    features = build_daily_features(panel)
    if len(features) < 60:
        raise SystemExit(
            f"Only {len(features)} complete sessions; need at least 60 for walk-forward research"
        )
    print(
        f"Complete point-in-time sessions: {len(features)} "
        f"({features['date'].min().date()} .. {features['date'].max().date()})",
        flush=True,
    )

    costs = OptionCostModel()
    table, winner, split_trades = evaluate_grid(
        panel,
        features,
        lot_size=CURRENT_NIFTY_LOT,
        min_train_trades=15,
        min_validation_trades=5,
        cost_model=costs,
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # A rejected rerun must not leave winner files from an older experiment
    # next to a ``winner: null`` manifest.  These are generated artifacts, not
    # source data; each run owns the canonical files in this directory.
    for stale_winner in OUT_DIR.glob("winner_*_trades.csv"):
        stale_winner.unlink()
    features.to_parquet(OUT_DIR / "features.parquet", index=False)
    table.to_csv(OUT_DIR / "candidate_grid.csv", index=False)
    manifest = {
        "generated_at": pd.Timestamp.now().isoformat(),
        "research_revision": "fixed-strike-causal-max-loss-v2",
        "underlying": "NIFTY",
        "security_id": NIFTY_SECURITY_ID,
        "start": start.isoformat(),
        "end": end.isoformat(),
        "complete_sessions": int(len(features)),
        "candidate_count": int(len(table)),
        "lot_size": CURRENT_NIFTY_LOT,
        "relative_option_window": f"ATM +/- {MAX_OFFSET}",
        "cost_model": asdict(costs),
        "entry_rule": "signal from completed 10:00-labelled bar; next 10:15 bar open",
        "exit_rule": "same fixed strikes at 15:15 bar open",
        "selection_rule": "train/validation positive at 1.5x costs; test locked",
        "missing_exit_policy": (
            "never drop an entered trade; assign full defined-risk max loss "
            "plus conservative exit fee/slippage reserve"
        ),
        "known_limitations": [
            "Dhan rolling history has no bid/ask or queue data",
            f"relative-moneyness panels can lose a fixed strike outside ATM +/- {MAX_OFFSET}",
            "current fee/slippage estimates are proxies, not realized fills",
            "candidate search creates selection risk; forward shadow validation is required",
        ],
        "winner": winner.key if winner else None,
        "verdict": "HISTORICAL_CANDIDATE_ONLY" if winner else "REJECT",
    }
    (OUT_DIR / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )

    print("\nTop candidates by validation mean R:")
    display_cols = [
        "candidate",
        "train_trades",
        "train_fixed_exit_coverage",
        "train_missing_exit_penalties",
        "train_stress15_total_net",
        "validation_trades",
        "validation_fixed_exit_coverage",
        "validation_missing_exit_penalties",
        "validation_stress15_total_net",
        "validation_mean_r",
    ]
    print(table[display_cols].head(10).to_string(index=False))

    if winner is None:
        print(
            "\nVERDICT: no candidate passed the predeclared train/validation "
            "profitability gate at 1.5x estimated costs. Nothing is deployable."
        )
        return

    print(f"\nSelected without looking at test: {winner.key}")
    winner_history = run_candidate_history(
        panel,
        features,
        winner,
        lot_size=CURRENT_NIFTY_LOT,
        cost_model=costs,
    )
    splits = chronological_splits(features)
    manifest["winner_coverage"] = {
        split: winner_history.coverage(dates)
        for split, dates in splits.items()
    }
    (OUT_DIR / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    for split, trades in split_trades.items():
        trades.to_csv(OUT_DIR / f"winner_{split}_trades.csv", index=False)
        print(
            f"{split:>10}: {performance_metrics(trades)} | "
            f"coverage={winner_history.coverage(splits[split])}"
        )

    winner_all_2x = stress_trades(
        winner_history.trades,
        2.0,
    )
    test_dates = set(split_trades["test"]["date"]) if not split_trades["test"].empty else set()
    test_2x = winner_all_2x[winner_all_2x["date"].isin(test_dates)]
    print(f"test @ 2.0x costs: {performance_metrics(test_2x)}")
    print(
        "\nVERDICT: historical candidate only. It still needs live-chain shadow "
        "fills and a locked forward sample before any one-lot canary."
    )


if __name__ == "__main__":
    main()
