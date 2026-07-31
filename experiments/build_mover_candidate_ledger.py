"""Freeze the exact and accumulated candidate ledgers for Kronos-first tests."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from kronos_dhan.config import CACHE_DIR
from kronos_dhan.minute_csv import write_json_atomic
from kronos_dhan.mover_kronos import accumulated_candidate_checkpoints

SELECTED = (
    CACHE_DIR
    / "option_mover"
    / "true_watchlists"
    / "selected_movers.parquet"
)
MAPPING = (
    CACHE_DIR
    / "option_mover"
    / "full_underlyings"
    / "symbol_mapping.parquet"
)
OUT = CACHE_DIR / "option_mover" / "kronos_first"


def build_candidate_tables(
    selected: pd.DataFrame,
    mapping: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return exact cohorts, accumulated decisions, and first-entry episodes."""
    exact = selected.copy()
    exact["date"] = pd.to_datetime(exact["date"]).dt.normalize()
    exact["checkpoint"] = exact["checkpoint"].astype(str)
    exact["symbol"] = exact["symbol"].astype(str).str.strip().str.upper()
    exact_counts = exact.groupby(["date", "checkpoint"]).size()
    if not exact_counts.eq(10).all():
        bad = exact_counts[~exact_counts.eq(10)]
        raise ValueError(
            "accepted checkpoint does not contain exactly ten movers: "
            f"{bad.head().to_dict()}"
        )
    exact["exact_cohort_id"] = (
        exact["date"].dt.strftime("%Y-%m-%d")
        + "|"
        + exact["checkpoint"]
    )
    exact["exact_candidate_id"] = (
        exact["exact_cohort_id"] + "|" + exact["symbol"]
    )
    if exact["exact_candidate_id"].duplicated().any():
        raise ValueError("exact checkpoint candidate ids are not unique")

    decisions = accumulated_candidate_checkpoints(exact)
    decision_counts = decisions.groupby(["date", "checkpoint"]).size()
    declared = decisions.groupby(["date", "checkpoint"])[
        "accumulated_count"
    ].first()
    if not decision_counts.equals(declared.astype(int)):
        raise AssertionError("accumulated candidate counts do not match rows")
    for _, group in declared.groupby(level=0):
        if not group.is_monotonic_increasing:
            raise AssertionError("accumulated pool shrank within a session")

    resolved = mapping.loc[
        :,
        [
            "historical_symbol",
            "current_symbol",
            "security_id",
            "resolution",
        ],
    ].copy()
    resolved["historical_symbol"] = (
        resolved["historical_symbol"].astype(str).str.strip().str.upper()
    )
    if resolved["historical_symbol"].duplicated().any():
        raise ValueError("historical symbol mapping is not unique")
    decisions = decisions.merge(
        resolved,
        left_on="symbol",
        right_on="historical_symbol",
        how="left",
        validate="many_to_one",
    )
    if decisions["security_id"].isna().any():
        missing = decisions.loc[
            decisions["security_id"].isna(), "symbol"
        ].unique()
        raise ValueError(f"unmapped candidate symbols: {sorted(missing)}")
    decisions["security_id"] = decisions["security_id"].astype(int)

    episodes = decisions[decisions["new_this_checkpoint"]].copy()
    if episodes["episode_id"].duplicated().any():
        raise AssertionError("first-entry episode ids are not unique")
    expected_episodes = exact[["date", "symbol"]].drop_duplicates().shape[0]
    if len(episodes) != expected_episodes:
        raise AssertionError(
            f"episode count {len(episodes)} != {expected_episodes}"
        )
    exact = exact.sort_values(
        ["date", "checkpoint", "side", "rank", "symbol"],
        kind="stable",
    ).reset_index(drop=True)
    decisions = decisions.sort_values(
        ["decision_time", "symbol"], kind="stable"
    ).reset_index(drop=True)
    episodes = episodes.sort_values(
        ["decision_time", "symbol"], kind="stable"
    ).reset_index(drop=True)
    return exact, decisions, episodes


def _write_table(frame: pd.DataFrame, stem: str) -> None:
    frame.to_parquet(OUT / f"{stem}.parquet", index=False)
    frame.to_csv(
        OUT / f"{stem}.csv.gz",
        index=False,
        compression="gzip",
    )


def run() -> dict:
    selected = pd.read_parquet(SELECTED)
    mapping = pd.read_parquet(MAPPING)
    exact, decisions, episodes = build_candidate_tables(selected, mapping)
    OUT.mkdir(parents=True, exist_ok=True)
    prior_path = OUT / "exact_checkpoint_cohorts.parquet"
    reference_change: dict[str, int | float] = {}
    if prior_path.exists():
        prior = pd.read_parquet(prior_path)
        keys = ["date", "checkpoint", "symbol"]
        comparison = prior[
            keys + ["side", "rank", "return_pct"]
        ].merge(
            exact[keys + ["side", "rank", "return_pct"]],
            on=keys,
            how="outer",
            suffixes=("_prior", "_official"),
            indicator=True,
        )
        both = comparison[comparison["_merge"].eq("both")]
        reference_change = {
            "shared_selections": int(len(both)),
            "removed_selections": int(
                comparison["_merge"].eq("left_only").sum()
            ),
            "added_selections": int(
                comparison["_merge"].eq("right_only").sum()
            ),
            "shared_side_changes": int(
                both["side_prior"].ne(both["side_official"]).sum()
            ),
            "shared_rank_changes": int(
                both["rank_prior"].ne(both["rank_official"]).sum()
            ),
            "shared_mean_absolute_return_change_pct": float(
                (
                    both["return_pct_prior"]
                    - both["return_pct_official"]
                )
                .abs()
                .mean()
            ),
        }
        comparison.to_parquet(
            OUT / "ranking_reference_change.parquet",
            index=False,
        )
    _write_table(exact, "exact_checkpoint_cohorts")
    _write_table(decisions, "candidate_checkpoints")
    _write_table(episodes, "episodes")
    summary = {
        "status": "complete",
        "source": str(SELECTED),
        "source_sha256": hashlib.sha256(SELECTED.read_bytes()).hexdigest(),
        "exact_checkpoint_cohorts": int(
            exact[["date", "checkpoint"]].drop_duplicates().shape[0]
        ),
        "exact_selections": int(len(exact)),
        "accumulated_candidate_decisions": int(len(decisions)),
        "first_entry_episodes": int(len(episodes)),
        "historical_symbols": int(episodes["symbol"].nunique()),
        "security_ids": int(episodes["security_id"].nunique()),
        "direction_calls": int(episodes["desired_direction"].eq("call").sum()),
        "direction_puts": int(episodes["desired_direction"].eq("put").sum()),
        "mean_accumulated_by_checkpoint": {
            str(key): float(value)
            for key, value in decisions.groupby("checkpoint")[
                "accumulated_count"
            ].mean().items()
        },
        "direction_policy": (
            "frozen at first entry: first gainer=call, first loser=put"
        ),
        "prior_reference_change": reference_change,
    }
    write_json_atomic(OUT / "ledger_summary.json", summary)
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    run()
