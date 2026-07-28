"""Create genuine point-in-time top/bottom F&O mover watchlists."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from kronos_dhan.config import CACHE_DIR, load_config
from kronos_dhan.mover_universe import checkpoint_returns, true_mover_watchlists

DATA = CACHE_DIR / "option_mover" / "full_underlyings"
HISTORY_DIR = CACHE_DIR / "fno_history"
OUT = CACHE_DIR / "option_mover" / "true_watchlists"


def run(min_coverage: float = 0.95) -> dict:
    cfg = load_config()
    mapping = pd.read_parquet(DATA / "symbol_mapping.parquet")
    daily_history = HISTORY_DIR / "daily_membership.parquet"
    history_path = (
        daily_history
        if daily_history.exists()
        else HISTORY_DIR / "monthly_membership.parquet"
    )
    history = pd.read_parquet(history_path)
    pieces, failures = [], {}
    for row in mapping.dropna(subset=["security_id"]).itertuples(index=False):
        path = DATA / f"{int(row.security_id)}_5m.parquet"
        if not path.exists():
            failures[row.historical_symbol] = "missing_underlying_file"
            continue
        try:
            values = checkpoint_returns(pd.read_parquet(path))
            if values.empty:
                failures[row.historical_symbol] = "no_checkpoint_data"
                continue
            values["symbol"] = row.historical_symbol
            values["security_id"] = int(row.security_id)
            pieces.append(values)
        except Exception as exc:
            failures[row.historical_symbol] = str(exc)[:300]
    returns = pd.concat(pieces, ignore_index=True) if pieces else pd.DataFrame()
    selected, audit = true_mover_watchlists(
        returns,
        history,
        top_n=int(cfg["option_mover"]["movers_each_side"]),
        min_universe_coverage=min_coverage,
    )
    OUT.mkdir(parents=True, exist_ok=True)
    returns.to_parquet(OUT / "checkpoint_returns.parquet", index=False)
    selected.to_parquet(OUT / "selected_movers.parquet", index=False)
    audit.to_parquet(OUT / "coverage_audit.parquet", index=False)
    accepted = audit[audit["accepted"]] if len(audit) else pd.DataFrame()
    summary = {
        "status": "complete",
        "membership_source": str(history_path),
        "symbols_with_returns": int(returns["symbol"].nunique()) if len(returns) else 0,
        "sessions": int(returns["date"].nunique()) if len(returns) else 0,
        "accepted_session_checkpoints": len(accepted),
        "rejected_session_checkpoints": int((~audit["accepted"]).sum()) if len(audit) else 0,
        "fully_accepted_sessions": int(
            audit.groupby("date")["accepted"].all().sum()
        ) if len(audit) else 0,
        "excluded_partial_sessions": int(
            (~audit.groupby("date")["accepted"].all()).sum()
        ) if len(audit) else 0,
        "median_universe_coverage": float(audit["coverage"].median()) if len(audit) else 0,
        "selection_rows": len(selected),
        "unique_selected_symbol_sessions": (
            int(selected[["date", "symbol"]].drop_duplicates().shape[0])
            if len(selected)
            else 0
        ),
        "failures": failures,
    }
    (OUT / "summary.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, default=str))
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--min-coverage", type=float, default=0.95)
    args = parser.parse_args()
    run(args.min_coverage)


if __name__ == "__main__":
    main()
