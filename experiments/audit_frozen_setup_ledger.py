"""Audit causal setup detection and its binding to the frozen option plan."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SETUP_ROOT = (
    ROOT / "data_cache" / "option_mover" / "kronos_first" / "setups"
)
EPISODES = (
    ROOT
    / "data_cache"
    / "option_mover"
    / "kronos_first"
    / "episodes.parquet"
)
OPTION_MANIFEST = (
    ROOT
    / "data_cache"
    / "option_mover"
    / "historical_option_labels"
    / "runs"
    / "run_d7dd4ab256b6dc64428b"
    / "manifest.parquet"
)
DEFAULT_OUTPUT = (
    ROOT
    / "data_cache"
    / "option_mover"
    / "audits"
    / "frozen_setup_ledger_audit.json"
)
EXPECTED_FAMILIES = {
    "higher_low",
    "lower_high",
    "opening_retest",
    "opening_drive",
    "vwap_continuation",
    "vwap_reclaim",
    "vwap_reject",
    "exhaustion_reversal",
    "direct_mover_continuation",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json_atomic(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, default=str),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def run(output: Path = DEFAULT_OUTPUT) -> dict[str, Any]:
    events_path = SETUP_ROOT / "events.parquet"
    episode_audit_path = SETUP_ROOT / "episode_setup_audit.parquet"
    summary_path = SETUP_ROOT / "summary.json"
    for path in (
        events_path,
        episode_audit_path,
        summary_path,
        EPISODES,
        OPTION_MANIFEST,
    ):
        if not path.is_file():
            raise FileNotFoundError(path)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    events = pd.read_parquet(events_path)
    episode_audit = pd.read_parquet(episode_audit_path)
    episodes = pd.read_parquet(EPISODES)
    option_plan = pd.read_parquet(
        OPTION_MANIFEST,
        columns=[
            "episode_id",
            "symbol",
            "signal_time",
            "setup",
            "archive_status",
            "moneyness_variant",
            "source_event_direction",
            "unavailable_reason",
            "historical_only",
            "orders_or_live_quotes_used",
        ],
    )

    for column in ("timestamp", "eligible_from", "entry_time"):
        events[column] = pd.to_datetime(events[column])
    option_plan["signal_time"] = pd.to_datetime(option_plan["signal_time"])
    signal_complete = events["timestamp"] + pd.Timedelta(minutes=5)
    expected_entry = signal_complete
    regular_entry = events["entry_time"].eq(expected_entry)
    market_close_signal = events["timestamp"].dt.strftime("%H:%M").eq(
        "15:25"
    )
    delayed = ~regular_entry

    event_key = [
        "episode_id",
        "symbol",
        "timestamp",
        "setup",
    ]
    plan_key = [
        "episode_id",
        "symbol",
        "signal_time",
        "setup",
    ]
    late_events = events.loc[delayed, event_key].rename(
        columns={
            "timestamp": "signal_time",
        }
    )
    late_plan = late_events.merge(
        option_plan,
        on=plan_key,
        how="left",
        validate="one_to_many",
    )
    every_late_has_two_plan_rows = bool(
        late_plan.groupby(plan_key, dropna=False).size().eq(2).all()
        and len(late_plan) == len(late_events) * 2
    )
    no_late_planned = bool(
        late_plan["archive_status"].notna().all()
        and not late_plan["archive_status"].astype(str).eq("planned").any()
    )

    desired_mapping = np.where(
        events["first_side"].astype(str).eq("gainer"), "call", "put"
    )
    per_episode = events.groupby("episode_id", sort=False)
    aligned_by_episode = per_episode["direction_aligned"].any()
    data_eligible_by_episode = per_episode["policy_data_eligible"].any()
    episode_ids = set(episodes["episode_id"].astype(str))
    event_episode_ids = set(events["episode_id"].astype(str))

    checks = {
        "summary_is_complete_historical_only": bool(
            summary.get("status") == "complete"
            and summary.get("live_or_order_endpoints_used") is False
        ),
        "setup_event_hash_matches_summary": bool(
            summary.get("output_events_sha256") == sha256(events_path)
        ),
        "episode_audit_hash_matches_summary": bool(
            summary.get("output_episode_setup_audit_sha256")
            == sha256(episode_audit_path)
        ),
        "all_17644_tracked_stock_sessions_are_scanned": bool(
            len(episode_ids) == 17_644
            and event_episode_ids == episode_ids
            and events["episode_id"].nunique() == 17_644
        ),
        "all_setup_families_are_present": (
            set(events["setup_family"].astype(str)) == EXPECTED_FAMILIES
        ),
        "all_signals_complete_at_or_after_watchlist_eligibility": bool(
            signal_complete.ge(events["eligible_from"]).all()
        ),
        "all_signals_complete_at_or_after_0945": bool(
            signal_complete.dt.strftime("%H:%M").ge("09:45").all()
        ),
        "every_normal_signal_entry_is_completed_bar_time": bool(
            regular_entry.loc[~market_close_signal].all()
        ),
        "every_delayed_entry_is_an_unexecutable_1525_signal": bool(
            delayed.eq(market_close_signal).all()
        ),
        "every_unexecutable_1525_signal_has_both_option_variants": (
            every_late_has_two_plan_rows
        ),
        "unexecutable_1525_signals_are_never_planned_or_fetched": (
            no_late_planned
        ),
        "desired_direction_is_frozen_from_first_selection_side": bool(
            np.array_equal(
                events["desired_direction"].astype(str).to_numpy(),
                desired_mapping,
            )
        ),
        "policy_direction_flag_matches_direction_alignment": bool(
            events["policy_direction_eligible"]
            .astype(bool)
            .eq(events["direction_aligned"].astype(bool))
            .all()
        ),
        "every_tracked_stock_session_has_an_aligned_setup": bool(
            aligned_by_episode.all()
        ),
        "opposite_direction_setups_are_retained_as_diagnostics": bool(
            (~events["direction_aligned"].astype(bool)).sum() == 26_462
        ),
        "nse_data_gates_are_explicit": bool(
            set(events["policy_data_eligible"].dropna().unique())
            <= {True, False}
            and (~events["policy_data_eligible"].astype(bool)).sum() == 269
        ),
        "multiple_intraday_opportunities_are_preserved": bool(
            per_episode.size().max() == 7
            and per_episode.size().median() == 5
        ),
        "option_plan_preserves_historical_no_order_declarations": bool(
            option_plan["historical_only"].fillna(False).astype(bool).all()
            and not option_plan["orders_or_live_quotes_used"]
            .fillna(True)
            .astype(bool)
            .any()
        ),
    }
    result = {
        "status": "pass" if all(checks.values()) else "fail",
        "audit_version": "frozen_setup_ledger_v1",
        "checks": checks,
        "observed": {
            "tracked_stock_sessions": int(len(episode_ids)),
            "setup_events": int(len(events)),
            "aligned_events": int(
                events["direction_aligned"].astype(bool).sum()
            ),
            "opposite_direction_diagnostics": int(
                (~events["direction_aligned"].astype(bool)).sum()
            ),
            "data_eligible_events": int(
                events["policy_data_eligible"].astype(bool).sum()
            ),
            "unexecutable_1525_events": int(delayed.sum()),
            "unexecutable_1525_option_rows": int(len(late_plan)),
            "events_per_stock_session": {
                "minimum": int(per_episode.size().min()),
                "median": float(per_episode.size().median()),
                "maximum": int(per_episode.size().max()),
            },
            "setup_family_counts": {
                str(key): int(value)
                for key, value in events["setup_family"]
                .astype(str)
                .value_counts()
                .items()
            },
        },
        "causal_policy": {
            "watchlist_eligibility": (
                "completed signal time must be >= accumulated watchlist "
                "eligibility time"
            ),
            "normal_setup_entry": (
                "the setup ledger entry_time equals five-minute candle "
                "completion; the option label adds one full minute"
            ),
            "market_close": (
                "15:25 candle completes at 15:30 and is diagnostic-only; "
                "it is never carried to the next session as a stale entry"
            ),
            "ranking": (
                "all tracked candidates retain outcomes for diagnostics; "
                "future option outcomes never rank candidates"
            ),
        },
        "source_sha256": {
            str(events_path): sha256(events_path),
            str(episode_audit_path): sha256(episode_audit_path),
            str(EPISODES): sha256(EPISODES),
            str(OPTION_MANIFEST): sha256(OPTION_MANIFEST),
        },
        "future_option_outcomes_used_for_ranking": False,
        "live_or_order_endpoints_used": False,
        "promotion_verdict": "REJECT_PENDING_COMPLETE_BACKTEST",
    }
    write_json_atomic(output, result)
    print(json.dumps(result, indent=2, sort_keys=True))
    if result["status"] != "pass":
        raise SystemExit(1)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    run(args.output)


if __name__ == "__main__":
    main()
