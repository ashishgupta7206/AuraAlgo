"""Capped, resumable historical option acquisition for corrected mover setups.

This experiment consumes the corrected setup-event ledger and the canonical
one-minute NSE-equity CSV store.  It only calls Dhan's historical
``rollingoption`` archive.  A positive ``--max-events`` is mandatory unless a
future operator deliberately supplies ``--full-history-confirmed``; the script
therefore cannot accidentally start the large full-universe run.  Every setup
is expanded into the frozen ATM and one-step-ITM comparison while both variants
share the same immutable historical-request cache.
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from kronos_dhan.config import CACHE_DIR, load_config
from kronos_dhan.dhan_client import DhanClient
from kronos_dhan.historical_option_dataset import (
    ARCHIVE_MATURITY_CALENDAR_DAYS,
    COST_MODEL_POLICY,
    ImmutableEpisodeLabelStore,
    ImmutableOptionArchive,
    LABEL_ENGINE_VERSION,
    MAX_NETWORK_REQUESTS_PER_SETUP,
    PREREGISTERED_MONEYNESS_VARIANTS,
    acquire_and_label_historical_option,
    historical_setup_candidate_id,
    json_safe_row,
    plan_historical_option_episode,
)
from kronos_dhan.minute_csv import read_security_csv, write_json_atomic


DEFAULT_EVENTS = (
    CACHE_DIR / "option_mover" / "kronos_first" / "setups" / "events.parquet"
)
DAILY_MEMBERSHIP = CACHE_DIR / "fno_history" / "daily_membership.parquet"
UNDERLYING_ROOT = CACHE_DIR / "option_mover" / "one_minute_csv"
OUT = CACHE_DIR / "option_mover" / "historical_option_labels"
DEFAULT_NETWORK_REQUEST_BUDGET = 5_000
MAX_CONSECUTIVE_RETRYABLE_FAILURES = 5
PROCESSING_ORDER = "security_id_then_timestamp_for_io_locality_v1"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _advance_retryable_failure_circuit(
    current_count: int,
    archive_status: object,
) -> tuple[int, bool]:
    if str(archive_status) == "retryable_unavailable":
        updated = int(current_count) + 1
        return (
            updated,
            updated >= MAX_CONSECUTIVE_RETRYABLE_FAILURES,
        )
    return 0, False


class HistoricalDhanSource:
    """Narrow adapter exposing only the read-only expired-option method."""

    def __init__(self, client_id: str, access_token: str):
        self._client = DhanClient(client_id, access_token)

    def rolling_option_history(self, *args, **kwargs):
        return self._client.rolling_option_history(*args, **kwargs)


def _ordered_events(frame: pd.DataFrame) -> pd.DataFrame:
    required = {"symbol", "security_id", "timestamp", "structure_stop"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"corrected setup events missing: {sorted(missing)}")
    side_available = any(
        column in frame.columns
        for column in ("first_side", "desired_direction", "thesis_side")
    )
    setup_available = any(
        column in frame.columns
        for column in ("setup_family", "source_setup", "setup")
    )
    if not side_available or not setup_available:
        raise ValueError("events need first-side thesis and setup family")
    output = frame.copy()
    output["timestamp"] = pd.to_datetime(output["timestamp"])
    output["setup_candidate_id"] = [
        historical_setup_candidate_id(row)
        for row in output.to_dict("records")
    ]
    # Preserve the setup-grain id in ``candidate_id`` for planner input.  The
    # option labeler appends the preregistered moneyness variant.
    output["candidate_id"] = output["setup_candidate_id"]
    duplicated = output["setup_candidate_id"].duplicated(keep=False)
    if duplicated.any():
        examples = output.loc[
            duplicated,
            ["setup_candidate_id", "symbol", "timestamp"],
        ].head(10)
        raise ValueError(
            "corrected setup events contain duplicate candidate identities: "
            f"{examples.to_dict('records')}"
        )
    setup_column = next(
        column
        for column in ("setup_family", "source_setup", "setup")
        if column in output.columns
    )
    return output.sort_values(
        ["timestamp", "symbol", setup_column],
        kind="stable",
    ).reset_index(drop=True)


def _setup_ledger_audit(
    events_path: Path,
    events: pd.DataFrame,
) -> dict:
    """Prove that an acquisition input is the completed setup ledger."""

    summary_path = Path(events_path).parent / "summary.json"
    if not summary_path.exists():
        return {
            "final": False,
            "reason": f"missing setup summary {summary_path}",
            "summary_path": str(summary_path),
        }
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return {
            "final": False,
            "reason": f"invalid setup summary: {type(exc).__name__}: {exc}",
            "summary_path": str(summary_path),
        }
    episodes_path = (
        CACHE_DIR / "option_mover" / "kronos_first" / "episodes.parquet"
    )
    episode_reference = pd.DataFrame()
    if episodes_path.exists():
        episode_reference = pd.read_parquet(
            episodes_path,
            columns=["episode_id", "symbol"],
        )
        expected_episodes = len(episode_reference)
        expected_symbols = int(episode_reference["symbol"].nunique())
    else:
        expected_episodes = None
        expected_symbols = None
    provenance_pairs = (
        ("input_episodes_path", "input_episodes_sha256"),
        ("input_cash_reference_path", "input_cash_reference_sha256"),
        ("input_minute_manifest_path", "input_minute_manifest_sha256"),
        ("input_minute_summary_path", "input_minute_summary_sha256"),
        ("entry_validation_source", "entry_validation_sha256"),
        ("holding_validation_source", "holding_validation_sha256"),
        ("holding_requirements_source", "holding_requirements_sha256"),
    )
    provenance_checks: dict[str, bool] = {}
    for path_field, hash_field in provenance_pairs:
        raw_path = summary.get(path_field)
        expected_hash = summary.get(hash_field)
        source_path = Path(raw_path) if raw_path else None
        provenance_checks[f"{path_field}_exists"] = bool(
            source_path is not None and source_path.exists()
        )
        provenance_checks[f"{hash_field}_matches"] = bool(
            source_path is not None
            and source_path.exists()
            and expected_hash
            and _sha256(source_path) == expected_hash
        )
    audit_path = Path(events_path).parent / "episode_setup_audit.parquet"
    try:
        episode_audit = (
            pd.read_parquet(audit_path)
            if audit_path.exists()
            else pd.DataFrame()
        )
    except Exception:
        episode_audit = pd.DataFrame()
    reference_episode_ids = (
        set(episode_reference["episode_id"].astype(str))
        if "episode_id" in episode_reference
        else set()
    )
    audit_episode_ids = (
        episode_audit["episode_id"].astype(str)
        if "episode_id" in episode_audit
        else pd.Series(dtype=str)
    )
    event_episode_ids = (
        events["episode_id"].astype(str)
        if "episode_id" in events
        else pd.Series(dtype=str)
    )
    policy_values = events.get(
        "policy_data_eligible",
        pd.Series(index=events.index, dtype=object),
    )
    # Parquet commonly materializes booleans as numpy.bool_; accepting only
    # values that compare as booleans still rejects integers and strings.
    policy_is_canonical = policy_values.map(
        lambda value: isinstance(value, (bool, np.bool_))
    )
    holding_dates = pd.to_datetime(
        events.get("holding_date", pd.Series(dtype="datetime64[ns]")),
        errors="coerce",
    )
    maximum_holding_date = (
        holding_dates.max().normalize()
        if holding_dates.notna().any()
        else pd.NaT
    )
    minute_data_end = pd.to_datetime(
        summary.get("minute_data_end"), errors="coerce"
    )
    minute_summary_path = Path(summary.get("input_minute_summary_path", ""))
    minute_manifest_path = Path(summary.get("input_minute_manifest_path", ""))
    try:
        minute_summary = json.loads(
            minute_summary_path.read_text(encoding="utf-8")
        )
    except Exception:
        minute_summary = {}
    try:
        minute_manifest = pd.read_csv(minute_manifest_path)
    except Exception:
        minute_manifest = pd.DataFrame()
    actual_minute_data_end = pd.to_datetime(
        minute_summary.get("data_end_cap"), errors="coerce"
    )
    event_security_ids = set(
        pd.to_numeric(
            events.get("security_id", pd.Series(dtype=float)),
            errors="coerce",
        )
        .dropna()
        .astype(int)
    )
    manifest_security_ids = set(
        pd.to_numeric(
            minute_manifest.get("security_id", pd.Series(dtype=float)),
            errors="coerce",
        )
        .dropna()
        .astype(int)
    )
    checks = {
        "summary_complete": summary.get("status") == "complete",
        "zero_symbol_failures": int(summary.get("symbols_failed", -1)) == 0,
        "event_count_matches": int(summary.get("events", -1)) == len(events),
        "episode_audit_matches": (
            expected_episodes is not None
            and int(summary.get("episodes_audited", -1)) == expected_episodes
        ),
        "episode_audit_ids_are_unique": bool(
            expected_episodes is not None
            and len(audit_episode_ids) == expected_episodes
            and not audit_episode_ids.duplicated().any()
        ),
        "episode_audit_ids_match_reference": bool(
            reference_episode_ids
            and set(audit_episode_ids) == reference_episode_ids
        ),
        "event_episode_ids_are_known": bool(
            reference_episode_ids
            and set(event_episode_ids).issubset(reference_episode_ids)
        ),
        "symbol_universe_matches": (
            expected_symbols is not None
            and int(summary.get("symbols_requested", -1)) == expected_symbols
        ),
        "declares_no_live_or_order_endpoints": (
            summary.get("live_or_order_endpoints_used") is False
        ),
        "setup_engine_version_declared": bool(
            summary.get("setup_engine_version")
        ),
        "events_hash_matches": (
            bool(summary.get("output_events_sha256"))
            and _sha256(Path(events_path))
            == summary.get("output_events_sha256")
        ),
        "episode_audit_hash_matches": (
            audit_path.exists()
            and bool(summary.get("output_episode_setup_audit_sha256"))
            and _sha256(audit_path)
            == summary.get("output_episode_setup_audit_sha256")
        ),
        "data_policy_fields_present": {
            "policy_data_eligible",
            "holding_date",
        }.issubset(events.columns),
        "policy_data_eligibility_is_canonical_boolean": bool(
            len(policy_is_canonical) == len(events)
            and policy_is_canonical.all()
        ),
        "holding_dates_are_complete_and_valid": bool(
            len(holding_dates) == len(events)
            and holding_dates.notna().all()
        ),
        "events_data_eligible_count_matches": (
            "policy_data_eligible" in events
            and int(summary.get("events_data_eligible", -1))
            == int(
                events.loc[policy_is_canonical, "policy_data_eligible"].sum()
            )
        ),
        "registered_episode_path_matches": (
            bool(summary.get("input_episodes_path"))
            and Path(summary["input_episodes_path"]).resolve()
            == episodes_path.resolve()
        ),
        "minute_data_covers_maximum_holding_date": bool(
            not pd.isna(maximum_holding_date)
            and not pd.isna(minute_data_end)
            and pd.Timestamp(minute_data_end).normalize()
            >= maximum_holding_date
        ),
        "minute_summary_is_complete_historical_only": bool(
            minute_summary.get("status") == "complete"
            and int(minute_summary.get("security_ids_failed", -1)) == 0
            and minute_summary.get("live_or_order_endpoints_used") is False
        ),
        "minute_summary_data_end_matches_setup_summary": bool(
            not pd.isna(actual_minute_data_end)
            and not pd.isna(minute_data_end)
            and pd.Timestamp(actual_minute_data_end).normalize()
            == pd.Timestamp(minute_data_end).normalize()
        ),
        "minute_summary_covers_maximum_holding_date": bool(
            not pd.isna(maximum_holding_date)
            and not pd.isna(actual_minute_data_end)
            and pd.Timestamp(actual_minute_data_end).normalize()
            >= maximum_holding_date
        ),
        "minute_manifest_has_complete_event_security_ids": bool(
            event_security_ids
            and event_security_ids.issubset(manifest_security_ids)
            and "status" in minute_manifest
            and minute_manifest.loc[
                pd.to_numeric(
                    minute_manifest["security_id"],
                    errors="coerce",
                ).isin(event_security_ids),
                "status",
            ]
            .astype(str)
            .eq("complete")
            .all()
        ),
        **provenance_checks,
    }
    return {
        "final": all(checks.values()),
        "reason": "NONE" if all(checks.values()) else "failed final-ledger checks",
        "checks": checks,
        "summary_path": str(summary_path),
        "summary": summary,
        "expected_episodes": expected_episodes,
        "expected_symbols": expected_symbols,
    }


def run(
    *,
    events_path: Path = DEFAULT_EVENTS,
    max_events: int | None,
    plan_only: bool = False,
    full_history_confirmed: bool = False,
    start_date: str | None = None,
    end_date: str | None = None,
    symbol: str | None = None,
    setup_candidate_id: str | None = None,
    max_network_requests: int = DEFAULT_NETWORK_REQUEST_BUDGET,
) -> dict:
    if max_events is None and not full_history_confirmed:
        raise ValueError(
            "max_events is mandatory until the capped pilot is reviewed; "
            "full history requires full_history_confirmed=True"
        )
    if max_events is not None and max_events < 1:
        raise ValueError("max_events must be positive")
    if max_network_requests < 1:
        raise ValueError("max_network_requests must be positive")
    if full_history_confirmed and (
        max_events is not None
        or start_date is not None
        or end_date is not None
        or symbol is not None
        or setup_candidate_id is not None
        or Path(events_path).resolve() != DEFAULT_EVENTS.resolve()
    ):
        raise ValueError(
            "full_history_confirmed cannot be combined with custom events or "
            "event/date/symbol/setup filters"
        )
    if not Path(events_path).exists():
        raise FileNotFoundError(
            f"corrected setup ledger not found: {events_path}; "
            "run build_kronos_first_setups.py after minute data is complete"
        )
    membership_path = DAILY_MEMBERSHIP
    if not membership_path.exists():
        raise FileNotFoundError(
            "daily point-in-time F&O membership metadata is missing; "
            "monthly fallback is forbidden"
        )

    all_events = _ordered_events(pd.read_parquet(events_path))
    ledger_audit = _setup_ledger_audit(Path(events_path), all_events)
    if not plan_only and not ledger_audit["final"]:
        raise RuntimeError(
            "historical option acquisition requires the final setup ledger: "
            f"{ledger_audit['reason']} {ledger_audit.get('checks', {})}"
        )
    events = all_events
    if start_date is not None:
        events = events[
            events["timestamp"].dt.normalize()
            >= pd.Timestamp(start_date).normalize()
        ]
    if end_date is not None:
        events = events[
            events["timestamp"].dt.normalize()
            <= pd.Timestamp(end_date).normalize()
        ]
    if symbol is not None:
        events = events[
            events["symbol"].astype(str).str.upper().eq(str(symbol).upper())
        ]
    if setup_candidate_id is not None:
        events = events[
            events["setup_candidate_id"].astype(str).eq(
                str(setup_candidate_id)
            )
        ]
    if max_events is not None:
        events = events.head(int(max_events)).copy()
    if events.empty:
        raise ValueError("no setup events matched the requested filters")
    membership = pd.read_parquet(membership_path)
    membership_by_symbol = {
        str(group_symbol).upper(): group.reset_index(drop=True)
        for group_symbol, group in membership.groupby(
            membership["symbol"].astype(str).str.upper(),
            sort=False,
        )
    }
    input_hash = hashlib.sha256(Path(events_path).read_bytes()).hexdigest()
    membership_hash = _sha256(membership_path)
    setup_summary_hash = _sha256(Path(events_path).parent / "summary.json")
    minute_manifest_path = UNDERLYING_ROOT / "download_manifest.csv"
    minute_manifest_hash = (
        _sha256(minute_manifest_path)
        if minute_manifest_path.exists()
        else None
    )
    run_key = hashlib.sha256(
        json.dumps(
            {
                "events_sha256": input_hash,
                "max_events": max_events,
                "plan_only": plan_only,
                "start_date": start_date,
                "end_date": end_date,
                "symbol": symbol,
                "setup_candidate_id": setup_candidate_id,
                "max_network_requests": max_network_requests,
                "moneyness_variants": list(PREREGISTERED_MONEYNESS_VARIANTS),
                "membership_sha256": membership_hash,
                "setup_summary_sha256": setup_summary_hash,
                "minute_manifest_sha256": minute_manifest_hash,
                "label_engine_version": LABEL_ENGINE_VERSION,
                "cost_model_policy": COST_MODEL_POLICY,
                "full_history_confirmed": full_history_confirmed,
                "processing_order": PROCESSING_ORDER,
                "archive_maturity_calendar_days": (
                    ARCHIVE_MATURITY_CALENDAR_DAYS
                ),
            },
            sort_keys=True,
        ).encode()
    ).hexdigest()[:20]
    run_root = OUT / "runs" / f"run_{run_key}"
    archive = ImmutableOptionArchive(
        OUT,
        max_network_requests=max_network_requests,
    )
    labels = ImmutableEpisodeLabelStore(OUT)
    source = None
    if not plan_only:
        cfg = load_config()
        source = HistoricalDhanSource(
            cfg["dhan_client_id"],
            cfg["dhan_access_token"],
        )

    rows: list[dict] = []
    underlying_cache: OrderedDict[int, pd.DataFrame] = OrderedDict()
    resumed = 0
    pause_status = None
    consecutive_retryable_failures = 0
    processing_events = events.sort_values(
        ["security_id", "timestamp", "symbol", "setup_candidate_id"],
        kind="stable",
        na_position="last",
    ).reset_index(drop=True)
    event_records = processing_events.to_dict("records")
    work_items = [
        (event, variant)
        for event in event_records
        for variant in PREREGISTERED_MONEYNESS_VARIANTS
    ]
    for number, (event, variant) in enumerate(work_items, 1):
        raw_security = event.get("security_id")
        try:
            security_id = int(raw_security)
        except (TypeError, ValueError, OverflowError):
            security_id = -1
        raw_signal = pd.to_datetime(event.get("timestamp"), errors="coerce")
        signal_day = (
            pd.Timestamp(raw_signal).normalize()
            if not pd.isna(raw_signal)
            else pd.NaT
        )
        underlying_key = security_id
        if underlying_key not in underlying_cache:
            underlying_cache[underlying_key] = (
                read_security_csv(
                    UNDERLYING_ROOT,
                    security_id,
                )
                if security_id > 0
                else pd.DataFrame()
            )
            # Processing is security-local; two full histories cover the
            # current symbol plus one transition without repeated yearly-gzip
            # decompression for every stock-session setup.
            while len(underlying_cache) > 2:
                underlying_cache.popitem(last=False)
        else:
            underlying_cache.move_to_end(underlying_key)
        full_underlying = underlying_cache[underlying_key]
        raw_holding = pd.to_datetime(
            event.get("holding_date"),
            errors="coerce",
        )
        slice_end = (
            max(
                signal_day + pd.Timedelta(days=10),
                pd.Timestamp(raw_holding).normalize()
                + pd.Timedelta(days=1),
            )
            if not pd.isna(signal_day) and not pd.isna(raw_holding)
            else signal_day + pd.Timedelta(days=10)
            if not pd.isna(signal_day)
            else pd.NaT
        )
        underlying = (
            full_underlying.loc[
                (full_underlying.index >= signal_day)
                & (full_underlying.index <= slice_end)
            ]
            if (
                not full_underlying.empty
                and not pd.isna(signal_day)
                and not pd.isna(slice_end)
            )
            else pd.DataFrame()
        )
        symbol_membership = membership_by_symbol.get(
            str(event.get("symbol", "")).upper(),
            membership.iloc[0:0],
        )
        outcome = plan_historical_option_episode(
            event,
            membership_history=symbol_membership,
            underlying_1m=underlying,
            moneyness_variant=variant,
            require_exchange_session_calendar=True,
        )
        if outcome.plan is None:
            rows.append(dict(outcome.status_row))
            if plan_only and (
                number % 2_000 == 0 or number == len(work_items)
            ):
                print(
                    f"plan {number}/{len(work_items)} "
                    f"rows={len(rows)}",
                    flush=True,
                )
            continue
        plan = outcome.plan
        if plan_only:
            rows.append({**dict(outcome.status_row), **plan.to_dict()})
            if number % 2_000 == 0 or number == len(work_items):
                print(
                    f"plan {number}/{len(work_items)} "
                    f"rows={len(rows)}",
                    flush=True,
                )
            continue
        prior = labels.load(plan)
        if prior is not None:
            rows.append(prior)
            resumed += 1
            consecutive_retryable_failures = 0
            continue
        assert source is not None
        row = acquire_and_label_historical_option(
            plan,
            underlying_1m=underlying,
            source=source,
            archive=archive,
        )
        # Transient request failures remain visible in this run but are not
        # finalized, so a later invocation will retry them.
        if (
            row["archive_status"] != "retryable_unavailable"
            and not str(row["archive_status"]).startswith("paused_")
        ):
            row["immutable_label_path"] = str(labels.path_for(plan))
            labels.save(plan, row)
        rows.append(row)
        print(
            f"{number}/{len(work_items)} {plan.candidate.symbol} "
            f"{plan.moneyness_variant} "
            f"{row['archive_status']} {row.get('failure_reason')}",
            flush=True,
        )
        if str(row["archive_status"]).startswith("paused_"):
            pause_status = str(row["archive_status"])
            break
        (
            consecutive_retryable_failures,
            retryable_circuit_open,
        ) = _advance_retryable_failure_circuit(
            consecutive_retryable_failures,
            row["archive_status"],
        )
        if retryable_circuit_open:
            pause_status = "paused_retryable_failure_circuit_breaker"
            break

    manifest = pd.DataFrame([json_safe_row(row) for row in rows])
    run_root.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(run_root / "manifest.csv", index=False)
    manifest.to_parquet(run_root / "manifest.parquet", index=False)
    reason_counts = (
        manifest["unavailable_reason"].value_counts(dropna=False).to_dict()
        if "unavailable_reason" in manifest
        else {}
    )
    eligible_count = int(
        manifest.get(
            "eligible_for_model_selection",
            pd.Series(False, index=manifest.index),
        )
        .fillna(False)
        .astype(bool)
        .sum()
    )
    path_labeled_count = int(
        manifest.get(
            "path_labeled",
            pd.Series(False, index=manifest.index),
        )
        .fillna(False)
        .astype(bool)
        .sum()
    )
    completed_setup_events = (
        int(
            manifest.groupby("setup_candidate_id")
            .size()
            .eq(len(PREREGISTERED_MONEYNESS_VARIANTS))
            .sum()
        )
        if "setup_candidate_id" in manifest
        else 0
    )
    all_variants_processed = len(manifest) == len(work_items)
    summary = {
        "status": (
            "plan_only"
            if plan_only
            else pause_status
            if pause_status is not None
            else "complete"
            if (
                all_variants_processed
                and not manifest.get(
                    "archive_status", pd.Series(dtype=str)
                ).eq("retryable_unavailable").any()
            )
            else "incomplete_retryable"
        ),
        "events_source": str(events_path),
        "events_source_sha256": input_hash,
        "membership_source": str(membership_path),
        "membership_source_sha256": membership_hash,
        "setup_summary_sha256": setup_summary_hash,
        "minute_manifest_sha256": minute_manifest_hash,
        "label_engine_version": LABEL_ENGINE_VERSION,
        "cost_model_policy": COST_MODEL_POLICY,
        "plan_only": bool(plan_only),
        "processing_order": PROCESSING_ORDER,
        "underlying_read_strategy": (
            "one full security history per security-local processing block; "
            "event planner receives only its entry/holding slice"
        ),
        "archive_maturity_calendar_days": (
            ARCHIVE_MATURITY_CALENDAR_DAYS
        ),
        "events_requested": int(len(events)),
        "source_setup_events_total": int(len(all_events)),
        "source_setup_event_ids_unique": int(
            all_events["setup_candidate_id"].nunique()
        ),
        "setup_events_requested": int(len(events)),
        "label_variants_requested": int(len(work_items)),
        "events_processed": completed_setup_events,
        "setup_events_processed": completed_setup_events,
        "label_variants_processed": int(len(manifest)),
        "rows_emitted": int(len(manifest)),
        "moneyness_variants": list(PREREGISTERED_MONEYNESS_VARIANTS),
        "moneyness_variant_count": len(PREREGISTERED_MONEYNESS_VARIANTS),
        "option_type_counts": (
            manifest["option_type"].value_counts(dropna=False).to_dict()
            if "option_type" in manifest
            else {}
        ),
        "expiry_roll_label_rows": int(
            manifest.get(
                "request_crosses_front_expiry",
                pd.Series(False, index=manifest.index),
            )
            .fillna(False)
            .astype(bool)
            .sum()
        ),
        "maximum_network_requests_per_setup_upper_bound": (
            MAX_NETWORK_REQUESTS_PER_SETUP
        ),
        "immutable_request_cache_shared_across_moneyness_variants": True,
        "resumed_final_rows": resumed,
        "network_request_budget": max_network_requests,
        "network_requests_made": archive.network_requests,
        "max_events": max_events,
        "event_cap": max_events,
        "selection_start_date": start_date,
        "selection_end_date": end_date,
        "selection_symbol": symbol,
        "selection_setup_candidate_id": setup_candidate_id,
        "selection_filters_active": bool(
            max_events is not None
            or start_date is not None
            or end_date is not None
            or symbol is not None
            or setup_candidate_id is not None
            or Path(events_path).resolve() != DEFAULT_EVENTS.resolve()
        ),
        "full_history_confirmed": bool(full_history_confirmed),
        "full_history_scope_verified": bool(
            full_history_confirmed
            and max_events is None
            and start_date is None
            and end_date is None
            and symbol is None
            and setup_candidate_id is None
            and Path(events_path).resolve() == DEFAULT_EVENTS.resolve()
            and len(events) == len(all_events)
        ),
        "pause_status": pause_status,
        "retryable_failure_circuit_breaker_threshold": (
            MAX_CONSECUTIVE_RETRYABLE_FAILURES
        ),
        "consecutive_retryable_failures_at_stop": (
            consecutive_retryable_failures
        ),
        "setup_ledger_final": bool(ledger_audit["final"]),
        "setup_ledger_audit": ledger_audit,
        "archive_status_counts": (
            manifest["archive_status"].value_counts(dropna=False).to_dict()
            if "archive_status" in manifest
            else {}
        ),
        "failure_reason_counts": (
            manifest["failure_reason"].value_counts(dropna=False).to_dict()
            if "failure_reason" in manifest
            else {}
        ),
        "unavailable_reason_counts": reason_counts,
        "path_labeled_rows": path_labeled_count,
        "eligible_for_model_selection_rows": eligible_count,
        "eligible_for_model_selection_fraction": (
            eligible_count / len(manifest) if len(manifest) else 0.0
        ),
        "completion_scope": (
            "acquisition_and_explicit_row_processing_only; "
            "complete_does_not_mean_model_ready_or_profitable"
        ),
        "run_root": str(run_root),
        "immutable_archive_root": str(OUT),
        "historical_endpoint_only": True,
        "orders_or_live_quotes_used": False,
        "full_history_launched": bool(
            full_history_confirmed
            and max_events is None
            and not plan_only
        ),
    }
    write_json_atomic(run_root / "summary.json", summary)
    print(json.dumps(summary, indent=2, default=str))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--events", type=Path, default=DEFAULT_EVENTS)
    parser.add_argument("--max-events", type=int)
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--full-history-confirmed", action="store_true")
    parser.add_argument("--start-date")
    parser.add_argument("--end-date")
    parser.add_argument("--symbol")
    parser.add_argument("--setup-candidate-id")
    parser.add_argument(
        "--max-network-requests",
        type=int,
        default=DEFAULT_NETWORK_REQUEST_BUDGET,
    )
    args = parser.parse_args()
    run(
        events_path=args.events,
        max_events=args.max_events,
        plan_only=args.plan_only,
        full_history_confirmed=args.full_history_confirmed,
        start_date=args.start_date,
        end_date=args.end_date,
        symbol=args.symbol,
        setup_candidate_id=args.setup_candidate_id,
        max_network_requests=args.max_network_requests,
    )


if __name__ == "__main__":
    main()
