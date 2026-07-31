"""Scan every mover episode for all requested causal five-minute setups."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from kronos_dhan.config import CACHE_DIR
from kronos_dhan.minute_csv import (
    read_security_csv,
    resample_one_to_five,
    write_json_atomic,
)
from kronos_dhan.underlying_study import (
    align_official_cash_reference,
    event_outcome,
    generate_setup_events_for_frame,
    mover_baseline_event,
)

EPISODES = (
    CACHE_DIR / "option_mover" / "kronos_first" / "episodes.parquet"
)
CASH = CACHE_DIR / "nse_cash_daily" / "cash_daily.parquet"
MINUTE_ROOT = CACHE_DIR / "option_mover" / "one_minute_csv"
MINUTE_MANIFEST = MINUTE_ROOT / "download_manifest.csv"
MINUTE_SUMMARY = MINUTE_ROOT / "summary.json"
OUT = CACHE_DIR / "option_mover" / "kronos_first" / "setups"
ENTRY_VALIDATION = (
    CACHE_DIR
    / "option_mover"
    / "nse_daily_validation"
    / "final_entry"
    / "session_validation.csv"
)
HOLDING_VALIDATION = (
    CACHE_DIR
    / "option_mover"
    / "nse_daily_validation"
    / "final_holding"
    / "session_validation.csv"
)
HOLDING_REQUIREMENTS = (
    CACHE_DIR
    / "option_mover"
    / "nse_daily_validation"
    / "holding_requirements"
    / "holding_candidates.parquet"
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _validation_rows(frame: pd.DataFrame, *, prefix: str) -> pd.DataFrame:
    required = {
        "date",
        "symbol",
        "intraday_structure_status",
        "intraday_structure_reason_codes",
    }
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(
            f"{prefix} validation report missing: {sorted(missing)}"
        )
    output = frame.loc[:, sorted(required)].copy()
    output["date"] = pd.to_datetime(output["date"], errors="coerce").dt.normalize()
    output["symbol"] = output["symbol"].astype("string").str.upper()
    if output[["date", "symbol"]].isna().any().any():
        raise ValueError(f"{prefix} validation contains invalid keys")
    if output.duplicated(["date", "symbol"]).any():
        raise ValueError(f"{prefix} validation contains duplicate keys")
    return output.rename(
        columns={
            "intraday_structure_status": (
                f"{prefix}_intraday_structure_status"
            ),
            "intraday_structure_reason_codes": (
                f"{prefix}_intraday_structure_reason_codes"
            ),
        }
    )


def attach_data_validation_eligibility(
    episodes: pd.DataFrame,
    entry_validation: pd.DataFrame,
    holding_requirements: pd.DataFrame,
    holding_validation: pd.DataFrame,
) -> pd.DataFrame:
    """Attach fail-closed entry and next-session structure gates."""
    required_episodes = {"episode_id", "date", "symbol"}
    missing = required_episodes.difference(episodes.columns)
    if missing:
        raise ValueError(f"episodes missing validation keys: {sorted(missing)}")
    output = episodes.copy()
    output["date"] = pd.to_datetime(output["date"], errors="coerce").dt.normalize()
    output["symbol"] = output["symbol"].astype("string").str.upper()
    entry = _validation_rows(entry_validation, prefix="entry")
    output = output.merge(
        entry,
        on=["date", "symbol"],
        how="left",
        validate="one_to_one",
    )

    required_holding = {"episode_id", "date", "symbol"}
    missing = required_holding.difference(holding_requirements.columns)
    if missing:
        raise ValueError(
            f"holding requirements missing: {sorted(missing)}"
        )
    holding_jobs = holding_requirements.loc[:, sorted(required_holding)].copy()
    holding_jobs["date"] = pd.to_datetime(
        holding_jobs["date"], errors="coerce"
    ).dt.normalize()
    holding_jobs["symbol"] = (
        holding_jobs["symbol"].astype("string").str.upper()
    )
    if holding_jobs["episode_id"].astype(str).duplicated().any():
        raise ValueError("holding requirements duplicate episode_id")
    holding = _validation_rows(holding_validation, prefix="holding")
    holding_jobs = holding_jobs.merge(
        holding,
        on=["date", "symbol"],
        how="left",
        validate="one_to_one",
    ).rename(columns={"date": "holding_date"})
    output = output.merge(
        holding_jobs.drop(columns="symbol"),
        on="episode_id",
        how="left",
        validate="one_to_one",
    )
    for column in (
        "entry_intraday_structure_status",
        "holding_intraday_structure_status",
        "entry_intraday_structure_reason_codes",
        "holding_intraday_structure_reason_codes",
    ):
        output[column] = output[column].fillna("MISSING_VALIDATION")
    output["entry_data_valid"] = output[
        "entry_intraday_structure_status"
    ].eq("pass")
    output["holding_data_valid"] = output[
        "holding_intraday_structure_status"
    ].eq("pass")
    output["policy_data_eligible"] = (
        output["entry_data_valid"] & output["holding_data_valid"]
    )
    return output


def _selection_frame(episodes: pd.DataFrame) -> pd.DataFrame:
    required = {
        "date",
        "symbol",
        "episode_id",
        "first_checkpoint",
        "first_side",
        "first_rank",
        "first_return_pct",
        "accumulated_count",
        "desired_direction",
    }
    missing = required.difference(episodes.columns)
    if missing:
        raise ValueError(f"episode ledger missing: {sorted(missing)}")
    selected = episodes.copy()
    selected["return_pct"] = selected["first_return_pct"].astype(float)
    return selected


def scan_symbol_setups(
    *,
    symbol: str,
    security_id: int,
    episodes: pd.DataFrame,
    one_minute: pd.DataFrame,
    cash_reference: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return common event outcomes and one audit row per episode."""
    selections = _selection_frame(episodes)
    five = resample_one_to_five(one_minute)
    cash = cash_reference[
        cash_reference["symbol"].astype(str).str.upper().eq(str(symbol).upper())
    ].copy()
    aligned_cash = align_official_cash_reference(five, cash)
    setup_events = generate_setup_events_for_frame(
        symbol,
        five,
        selections,
        previous_close_by_session=aligned_cash["previous_close"],
    )
    for selection in selections.itertuples(index=False):
        baseline = mover_baseline_event(symbol, five, selection)
        if baseline is not None:
            setup_events.append(baseline)
    episode_lookup = {
        (str(row.symbol), pd.Timestamp(row.date).normalize()): row
        for row in selections.itertuples(index=False)
    }
    rows: list[dict] = []
    for event in sorted(
        setup_events,
        key=lambda item: (item.timestamp, item.setup, item.direction),
    ):
        episode = episode_lookup.get(
            (str(event.symbol), pd.Timestamp(event.timestamp).normalize())
        )
        if episode is None:
            continue
        outcome = event_outcome(
            event,
            five,
            include_trade_variants=True,
        )
        if outcome is None:
            outcome = {
                **asdict(event),
                "outcome_status": "censored_or_missing_entry",
            }
            outcome.pop("features", None)
            outcome.update(event.features)
        else:
            outcome["outcome_status"] = "complete"
        aligned = str(event.direction) == str(episode.desired_direction)
        event_session = pd.Timestamp(event.timestamp).normalize()
        cash_row = (
            aligned_cash.loc[event_session]
            if event_session in aligned_cash.index
            else None
        )
        outcome.update(
            {
                "episode_id": str(episode.episode_id),
                "security_id": int(security_id),
                "first_checkpoint": str(episode.first_checkpoint),
                "first_side": str(episode.first_side),
                "desired_direction": str(episode.desired_direction),
                "direction_aligned": bool(aligned),
                "policy_direction_eligible": bool(aligned),
                "policy_data_eligible": bool(
                    episode.policy_data_eligible
                ),
                "entry_data_valid": bool(episode.entry_data_valid),
                "holding_data_valid": bool(episode.holding_data_valid),
                "entry_intraday_structure_reason_codes": str(
                    episode.entry_intraday_structure_reason_codes
                ),
                "holding_intraday_structure_reason_codes": str(
                    episode.holding_intraday_structure_reason_codes
                ),
                "holding_date": pd.Timestamp(episode.holding_date),
                "setup_family": (
                    "direct_mover_continuation"
                    if event.setup == "mover_baseline"
                    else str(event.setup)
                ),
                "previous_close": (
                    float(cash_row["previous_close"])
                    if cash_row is not None
                    else float("nan")
                ),
                "corporate_action_scale": (
                    float(cash_row["corporate_action_scale"])
                    if cash_row is not None
                    else float("nan")
                ),
                "previous_close_source": (
                    str(cash_row["previous_close_source"])
                    if cash_row is not None
                    else "unavailable"
                ),
            }
        )
        rows.append(outcome)
    events = pd.DataFrame(rows)
    counts = (
        events.groupby("episode_id").agg(
            setup_count=("episode_id", "size"),
            aligned_setup_count=("direction_aligned", "sum"),
            complete_outcome_count=(
                "outcome_status",
                lambda values: int(values.eq("complete").sum()),
            ),
        )
        if len(events)
        else pd.DataFrame(
            columns=[
                "setup_count",
                "aligned_setup_count",
                "complete_outcome_count",
            ]
        )
    )
    audit = selections[
        [
            "episode_id",
            "date",
            "symbol",
            "security_id",
            "desired_direction",
            "policy_data_eligible",
            "entry_data_valid",
            "holding_data_valid",
            "entry_intraday_structure_reason_codes",
            "holding_intraday_structure_reason_codes",
            "holding_date",
        ]
    ].copy()
    audit_dates = pd.to_datetime(audit["date"]).dt.normalize()
    audit["previous_close"] = audit_dates.map(aligned_cash["previous_close"])
    audit["corporate_action_scale"] = audit_dates.map(
        aligned_cash["corporate_action_scale"]
    )
    audit["previous_close_source"] = audit_dates.map(
        aligned_cash["previous_close_source"]
    ).fillna("unavailable")
    audit = audit.merge(
        counts,
        left_on="episode_id",
        right_index=True,
        how="left",
    )
    for column in (
        "setup_count",
        "aligned_setup_count",
        "complete_outcome_count",
    ):
        audit[column] = audit[column].fillna(0).astype(int)
    audit["setup_status"] = audit["setup_count"].gt(0).map(
        {True: "setup_detected", False: "no_setup_detected"}
    )
    audit["aligned_setup_available"] = audit["aligned_setup_count"].gt(0)
    return events, audit


_WORKER_EPISODES: pd.DataFrame | None = None
_WORKER_CASH: pd.DataFrame | None = None


def _load_validated_episodes() -> pd.DataFrame:
    for required_path in (
        ENTRY_VALIDATION,
        HOLDING_VALIDATION,
        HOLDING_REQUIREMENTS,
    ):
        if not required_path.exists():
            raise FileNotFoundError(
                f"required final data validation is missing: {required_path}"
            )
    return attach_data_validation_eligibility(
        pd.read_parquet(EPISODES),
        pd.read_csv(ENTRY_VALIDATION, low_memory=False),
        pd.read_parquet(HOLDING_REQUIREMENTS),
        pd.read_csv(HOLDING_VALIDATION, low_memory=False),
    )


def _scan_one_impl(
    symbol: str,
    episodes: pd.DataFrame,
    cash: pd.DataFrame,
) -> tuple[str, pd.DataFrame | None, pd.DataFrame | None, dict | None]:
    selections = episodes[episodes["symbol"].eq(symbol)].copy()
    ids = selections["security_id"].dropna().astype(int).unique()
    if len(ids) != 1:
        return (
            symbol,
            None,
            None,
            {"symbol": symbol, "reason": f"security_ids={ids.tolist()}"},
        )
    security_id = int(ids[0])
    try:
        one = read_security_csv(MINUTE_ROOT, security_id)
        if one.empty:
            raise ValueError("missing one-minute CSV")
        events, audit = scan_symbol_setups(
            symbol=symbol,
            security_id=security_id,
            episodes=selections,
            one_minute=one,
            cash_reference=cash,
        )
        return symbol, events, audit, None
    except Exception as exc:
        return (
            symbol,
            None,
            None,
            {
                "symbol": symbol,
                "security_id": security_id,
                "reason": f"{type(exc).__name__}: {exc}"[:1000],
            },
        )


def _initialize_setup_worker() -> None:
    global _WORKER_EPISODES, _WORKER_CASH
    _WORKER_EPISODES = _load_validated_episodes()
    _WORKER_CASH = pd.read_parquet(CASH)


def _scan_one_worker(
    symbol: str,
) -> tuple[str, pd.DataFrame | None, pd.DataFrame | None, dict | None]:
    if _WORKER_EPISODES is None or _WORKER_CASH is None:
        raise RuntimeError("setup worker was not initialized")
    return _scan_one_impl(symbol, _WORKER_EPISODES, _WORKER_CASH)


def run(*, max_symbols: int | None = None, workers: int = 1) -> dict:
    if not 1 <= int(workers) <= 4:
        raise ValueError("workers must be between 1 and 4")
    episodes = _load_validated_episodes()
    symbols = sorted(episodes["symbol"].astype(str).unique())
    if max_symbols is not None:
        symbols = symbols[: int(max_symbols)]
    events_pieces: list[pd.DataFrame] = []
    audit_pieces: list[pd.DataFrame] = []
    failures: list[dict] = []

    if int(workers) == 1:
        cash = pd.read_parquet(CASH)
        results = map(
            lambda symbol: _scan_one_impl(symbol, episodes, cash),
            symbols,
        )
        executor = None
    else:
        executor = ProcessPoolExecutor(
            max_workers=int(workers),
            initializer=_initialize_setup_worker,
        )
        results = executor.map(_scan_one_worker, symbols, chunksize=1)
    try:
        for number, (symbol, events, audit, failure) in enumerate(results, 1):
            if failure is not None:
                failures.append(failure)
                event_count = 0
            else:
                assert events is not None and audit is not None
                events_pieces.append(events)
                audit_pieces.append(audit)
                event_count = len(events)
            print(
                f"{number}/{len(symbols)} symbol={symbol} "
                f"events={event_count}",
                flush=True,
            )
    finally:
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)
    events = (
        pd.concat(events_pieces, ignore_index=True)
        if events_pieces
        else pd.DataFrame()
    )
    audit = (
        pd.concat(audit_pieces, ignore_index=True)
        if audit_pieces
        else pd.DataFrame()
    )
    OUT.mkdir(parents=True, exist_ok=True)
    events.to_parquet(OUT / "events.parquet", index=False)
    audit.to_parquet(OUT / "episode_setup_audit.parquet", index=False)
    pd.DataFrame(failures).to_csv(OUT / "failures.csv", index=False)
    minute_summary = json.loads(MINUTE_SUMMARY.read_text(encoding="utf-8"))
    summary = {
        "status": "complete" if not failures else "incomplete",
        "symbols_requested": len(symbols),
        "symbols_failed": len(failures),
        "episodes_audited": len(audit),
        "events": len(events),
        "aligned_events": int(events["direction_aligned"].sum())
        if len(events)
        else 0,
        "opposite_direction_diagnostics": int(
            (~events["direction_aligned"]).sum()
        )
        if len(events)
        else 0,
        "episodes_with_any_setup": int(audit["setup_count"].gt(0).sum())
        if len(audit)
        else 0,
        "episodes_with_aligned_setup": int(
            audit["aligned_setup_available"].sum()
        )
        if len(audit)
        else 0,
        "episodes_data_eligible": int(
            audit["policy_data_eligible"].sum()
        )
        if len(audit)
        else 0,
        "events_data_eligible": int(
            events["policy_data_eligible"].sum()
        )
        if len(events)
        else 0,
        "entry_validation_source": str(ENTRY_VALIDATION),
        "entry_validation_sha256": _sha256(ENTRY_VALIDATION),
        "holding_validation_source": str(HOLDING_VALIDATION),
        "holding_validation_sha256": _sha256(HOLDING_VALIDATION),
        "holding_requirements_source": str(HOLDING_REQUIREMENTS),
        "holding_requirements_sha256": _sha256(HOLDING_REQUIREMENTS),
        "input_episodes_path": str(EPISODES),
        "input_episodes_sha256": _sha256(EPISODES),
        "input_cash_reference_path": str(CASH),
        "input_cash_reference_sha256": _sha256(CASH),
        "input_minute_manifest_path": str(MINUTE_MANIFEST),
        "input_minute_manifest_sha256": _sha256(MINUTE_MANIFEST),
        "input_minute_summary_path": str(MINUTE_SUMMARY),
        "input_minute_summary_sha256": _sha256(MINUTE_SUMMARY),
        "minute_data_end": minute_summary.get("data_end_cap"),
        "output_events_sha256": _sha256(OUT / "events.parquet"),
        "output_episode_setup_audit_sha256": _sha256(
            OUT / "episode_setup_audit.parquet"
        ),
        "setup_engine_version": "kronos_first_setups_v2_nse_gated",
        "workers": int(workers),
        "setup_counts": (
            events["setup_family"].value_counts().to_dict()
            if len(events)
            else {}
        ),
        "live_or_order_endpoints_used": False,
    }
    write_json_atomic(OUT / "summary.json", summary)
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-symbols", type=int)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    run(max_symbols=args.max_symbols, workers=args.workers)


if __name__ == "__main__":
    main()
