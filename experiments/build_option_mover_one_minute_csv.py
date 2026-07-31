"""Build the historical one-minute CSV store for the mover study.

The acquisition endpoint is Dhan's read-only NSE_EQ historical-candle route.
The canonical output is partitioned gzip CSV with explicit source metadata.
No order, quote, or live-market endpoint is imported or called.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from kronos_dhan.config import CACHE_DIR, load_config
from kronos_dhan.dhan_client import DhanClient
from kronos_dhan.minute_csv import (
    normalize_one_minute_bars,
    read_security_csv,
    write_json_atomic,
    write_security_csv,
)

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
OUT = CACHE_DIR / "option_mover" / "one_minute_csv"
SOURCE_NAME = "dhan_historical_nse_eq"
SOURCE_URL = "https://api.dhan.co/v2/charts/intraday"
AUTHENTICATION_MARKERS = ("DH-901", "DH-906", "HTTP 401")
AUDIT_FIELDS = (
    "rows",
    "sessions",
    "median_bars_per_session",
    "sessions_ge_370",
    "first_bar",
    "last_bar",
)


def build_download_requirements(
    selected: pd.DataFrame,
    mapping: pd.DataFrame,
    *,
    context_calendar_days: int = 45,
    exit_business_days: int = 2,
    data_end: pd.Timestamp | str | None = None,
) -> pd.DataFrame:
    """Resolve security-id ranges needed for all first-entry episodes."""
    required_selected = {"date", "checkpoint", "symbol"}
    missing = required_selected.difference(selected.columns)
    if missing:
        raise ValueError(f"selected movers missing columns: {sorted(missing)}")
    required_mapping = {"historical_symbol", "security_id", "resolution"}
    missing = required_mapping.difference(mapping.columns)
    if missing:
        raise ValueError(f"symbol mapping missing columns: {sorted(missing)}")
    if context_calendar_days < 1 or exit_business_days < 0:
        raise ValueError("invalid context or exit range")

    work = selected.loc[:, ["date", "checkpoint", "symbol"]].copy()
    work["date"] = pd.to_datetime(work["date"]).dt.normalize()
    work["symbol"] = work["symbol"].astype(str)
    checkpoint_order = {
        value: number
        for number, value in enumerate(("09:45", "10:45", "11:45", "12:45", "13:45"))
    }
    work["_checkpoint_order"] = work["checkpoint"].map(checkpoint_order)
    if work["_checkpoint_order"].isna().any():
        invalid = sorted(work.loc[work["_checkpoint_order"].isna(), "checkpoint"].unique())
        raise ValueError(f"unexpected checkpoints: {invalid}")
    first_entries = (
        work.sort_values(["date", "symbol", "_checkpoint_order"])
        .drop_duplicates(["date", "symbol"], keep="first")
        .drop(columns="_checkpoint_order")
    )
    resolved = mapping.loc[:, list(required_mapping)].copy()
    if resolved["historical_symbol"].duplicated().any():
        raise ValueError("historical symbol mapping is not unique")
    merged = first_entries.merge(
        resolved,
        left_on="symbol",
        right_on="historical_symbol",
        how="left",
        validate="many_to_one",
    )
    unresolved = merged.loc[merged["security_id"].isna(), "symbol"].unique().tolist()
    if unresolved:
        raise ValueError(f"unresolved candidate symbols: {sorted(unresolved)}")
    merged["security_id"] = merged["security_id"].astype(int)
    cap = pd.Timestamp(data_end).normalize() if data_end is not None else None
    rows: list[dict] = []
    for security_id, group in merged.groupby("security_id", sort=True):
        first_date = pd.Timestamp(group["date"].min()).normalize()
        last_date = pd.Timestamp(group["date"].max()).normalize()
        requested_end = last_date + pd.offsets.BDay(exit_business_days)
        if cap is not None:
            requested_end = min(pd.Timestamp(requested_end).normalize(), cap)
        rows.append(
            {
                "security_id": int(security_id),
                "requested_start": first_date
                - pd.Timedelta(days=context_calendar_days),
                "requested_end": requested_end,
                "first_candidate_date": first_date,
                "last_candidate_date": last_date,
                "candidate_episodes": int(len(group)),
                "historical_symbols": ",".join(sorted(group["symbol"].unique())),
                "resolutions": ",".join(sorted(group["resolution"].unique())),
            }
        )
    return pd.DataFrame(rows).sort_values("security_id").reset_index(drop=True)


def _existing_audit(
    security_id: int,
    *,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> dict:
    frame = read_security_csv(
        OUT,
        security_id,
        start=start,
        end=end + pd.Timedelta(days=1) - pd.Timedelta(minutes=1),
    )
    if frame.empty:
        return {
            "rows": 0,
            "sessions": 0,
            "median_bars_per_session": 0.0,
            "sessions_ge_370": 0,
            "first_bar": pd.NaT,
            "last_bar": pd.NaT,
        }
    counts = frame.groupby(frame.index.normalize()).size()
    return {
        "rows": int(len(frame)),
        "sessions": int(len(counts)),
        "median_bars_per_session": float(counts.median()),
        "sessions_ge_370": int(counts.ge(370).sum()),
        "first_bar": frame.index.min(),
        "last_bar": frame.index.max(),
    }


def _manifest_covers(
    previous: pd.DataFrame,
    security_id: int,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> bool:
    if previous.empty:
        return False
    rows = previous[
        previous["security_id"].eq(int(security_id))
        & previous["status"].eq("complete")
    ]
    if rows.empty:
        return False
    previous_start = pd.to_datetime(rows["requested_start"], errors="coerce").min()
    previous_end = pd.to_datetime(rows["requested_end"], errors="coerce").max()
    return bool(previous_start <= start and previous_end >= end)


def _complete_manifest_rows(
    previous: pd.DataFrame,
    security_id: int,
) -> pd.DataFrame:
    if previous.empty:
        return previous.iloc[0:0].copy()
    return previous[
        previous["security_id"].eq(int(security_id))
        & previous["status"].eq("complete")
    ].copy()


def missing_download_ranges(
    previous: pd.DataFrame,
    security_id: int,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Return only uncovered calendar edges for one contiguous request."""
    rows = _complete_manifest_rows(previous, security_id)
    if rows.empty:
        return [(start, end)]
    covered_start = pd.to_datetime(
        rows["requested_start"], errors="coerce"
    ).min()
    covered_end = pd.to_datetime(
        rows["requested_end"], errors="coerce"
    ).max()
    if pd.isna(covered_start) or pd.isna(covered_end):
        return [(start, end)]
    covered_start = pd.Timestamp(covered_start).normalize()
    covered_end = pd.Timestamp(covered_end).normalize()
    if end < covered_start or start > covered_end:
        return [(start, end)]
    missing: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    if start < covered_start:
        missing.append((start, covered_start - pd.Timedelta(days=1)))
    if end > covered_end:
        missing.append((covered_end + pd.Timedelta(days=1), end))
    return missing


def is_authentication_error(error: BaseException | str) -> bool:
    text = str(error)
    return any(marker in text for marker in AUTHENTICATION_MARKERS)


def _cached_audit(
    previous: pd.DataFrame,
    security_id: int,
    *,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> dict | None:
    rows = _complete_manifest_rows(previous, security_id)
    if rows.empty or not _manifest_covers(
        previous, security_id, start, end
    ):
        return None
    if not (OUT / f"security_id={int(security_id)}").exists():
        return None
    row = rows.sort_values(
        ["requested_start", "requested_end"], kind="stable"
    ).iloc[-1]
    audit: dict = {}
    for field in AUDIT_FIELDS:
        value = row.get(field)
        if field in {"first_bar", "last_bar"}:
            audit[field] = pd.to_datetime(value, errors="coerce")
        elif field == "median_bars_per_session":
            audit[field] = float(pd.to_numeric(value, errors="coerce"))
        else:
            numeric = pd.to_numeric(value, errors="coerce")
            audit[field] = int(numeric) if pd.notna(numeric) else 0
    audit["audit_source"] = "covering_complete_manifest"
    return audit


def _fetch_one(
    config: dict,
    requirement: dict,
    *,
    refresh: bool,
    previous: pd.DataFrame,
) -> dict:
    security_id = int(requirement["security_id"])
    start = pd.Timestamp(requirement["requested_start"]).normalize()
    end = pd.Timestamp(requirement["requested_end"]).normalize()
    if not refresh and _manifest_covers(previous, security_id, start, end):
        audit = _cached_audit(
            previous,
            security_id,
            start=start,
            end=end,
        )
        if audit is not None:
            return {
                **requirement,
                **audit,
                "status": "complete",
                "download_source": "cache",
                "error": "",
            }
    client = DhanClient(
        config["dhan_client_id"],
        config["dhan_access_token"],
    )
    ranges = (
        [(start, end)]
        if refresh
        else missing_download_ranges(
            previous,
            security_id,
            start,
            end,
        )
    )
    pieces: list[pd.DataFrame] = []
    for missing_start, missing_end in ranges:
        fetched = client.intraday_history_range(
            str(security_id),
            1,
            missing_start.date(),
            missing_end.date(),
            "NSE_EQ",
            "EQUITY",
        )
        clean = normalize_one_minute_bars(fetched)
        if not clean.empty:
            pieces.append(clean)
    security_folder = OUT / f"security_id={security_id}"
    if not pieces and not security_folder.exists():
        raise ValueError("historical endpoint returned no valid regular-session bars")
    if pieces:
        write_security_csv(
            pd.concat(pieces).sort_index(),
            OUT,
            security_id,
            source=SOURCE_NAME,
            exchange_segment="NSE_EQ",
            merge_existing=not refresh,
        )
    audit = _existing_audit(security_id, start=start, end=end)
    audit["audit_source"] = "csv_after_historical_fetch"
    return {
        **requirement,
        **audit,
        "status": "complete",
        "download_source": (
            SOURCE_NAME
            if refresh or len(ranges) == 1 and ranges[0] == (start, end)
            else f"cache+{SOURCE_NAME}"
        ),
        "error": "",
    }


def _error_result(
    requirement: dict,
    *,
    status: str,
    error: BaseException | str,
) -> dict:
    return {
        **requirement,
        "rows": 0,
        "sessions": 0,
        "median_bars_per_session": 0.0,
        "sessions_ge_370": 0,
        "first_bar": pd.NaT,
        "last_bar": pd.NaT,
        "audit_source": "not_available",
        "status": status,
        "download_source": SOURCE_NAME,
        "error": str(error)[:1000],
    }


def run(
    *,
    workers: int = 1,
    refresh: bool = False,
    max_security_ids: int | None = None,
    context_calendar_days: int = 45,
    data_end: str | None = None,
) -> dict:
    if workers < 1 or workers > 2:
        raise ValueError("workers must be 1 or 2 to respect the data API rate limit")
    if not SELECTED.exists() or not MAPPING.exists():
        raise FileNotFoundError("exact mover selections or security mapping is missing")
    config = load_config()
    selected = pd.read_parquet(SELECTED)
    mapping = pd.read_parquet(MAPPING)
    # Never use a partial current session in historical research by default.
    completed_day = pd.Timestamp.now().normalize() - pd.Timedelta(days=1)
    end_cap = min(
        pd.Timestamp(data_end).normalize() if data_end else completed_day,
        completed_day,
    )
    requirements = build_download_requirements(
        selected,
        mapping,
        context_calendar_days=context_calendar_days,
        data_end=end_cap,
    )
    if max_security_ids is not None:
        requirements = requirements.head(int(max_security_ids)).copy()
    OUT.mkdir(parents=True, exist_ok=True)
    mapping.to_csv(OUT / "symbol_mapping.csv", index=False)
    requirements.to_csv(OUT / "download_requirements.csv", index=False)
    manifest_path = OUT / "download_manifest.csv"
    previous = (
        pd.read_csv(manifest_path)
        if manifest_path.exists() and not refresh
        else pd.DataFrame()
    )
    rows: list[dict] = []
    authentication_blocker = ""
    with ThreadPoolExecutor(max_workers=workers) as pool:
        records = [row._asdict() for row in requirements.itertuples(index=False)]
        for offset in range(0, len(records), workers):
            batch = records[offset : offset + workers]
            futures = {
                pool.submit(
                    _fetch_one,
                    config,
                    requirement,
                    refresh=refresh,
                    previous=previous,
                ): requirement
                for requirement in batch
            }
            for future in as_completed(futures):
                requirement = futures[future]
                security_id = int(requirement["security_id"])
                try:
                    result = future.result()
                except Exception as exc:
                    if is_authentication_error(exc):
                        authentication_blocker = str(exc)[:1000]
                        result = _error_result(
                            requirement,
                            status="blocked_authentication",
                            error=exc,
                        )
                    else:
                        result = _error_result(
                            requirement,
                            status="failed",
                            error=exc,
                        )
                rows.append(result)
                print(
                    f"{len(rows)}/{len(requirements)} security={security_id} "
                    f"status={result['status']} rows={result['rows']} "
                    f"sessions={result['sessions']}",
                    flush=True,
                )
            if authentication_blocker:
                remaining = records[offset + len(batch) :]
                rows.extend(
                    _error_result(
                        requirement,
                        status="blocked_authentication",
                        error="not attempted after authentication failure",
                    )
                    for requirement in remaining
                )
                print(
                    f"authentication failed; {len(remaining)} later "
                    "security IDs were not attempted",
                    flush=True,
                )
            pd.DataFrame(rows).sort_values("security_id").to_csv(
                manifest_path,
                index=False,
            )
            if authentication_blocker:
                break
    manifest = pd.DataFrame(rows).sort_values("security_id")
    manifest.to_csv(manifest_path, index=False)
    summary = {
        "status": (
            "complete" if manifest["status"].eq("complete").all() else "incomplete"
        ),
        "generated_at": datetime.now().astimezone().isoformat(),
        "source": SOURCE_NAME,
        "source_url": SOURCE_URL,
        "exchange_segment": "NSE_EQ",
        "format": "gzip-compressed CSV partitioned by security_id/year",
        "security_ids_requested": int(len(manifest)),
        "security_ids_complete": int(manifest["status"].eq("complete").sum()),
        "security_ids_failed": int(manifest["status"].eq("failed").sum()),
        "security_ids_blocked_authentication": int(
            manifest["status"].eq("blocked_authentication").sum()
        ),
        "rows": int(manifest["rows"].sum()),
        "sessions": int(manifest["sessions"].sum()),
        "median_bars_per_session": float(
            manifest.loc[
                manifest["status"].eq("complete"),
                "median_bars_per_session",
            ].median()
        ),
        "data_end_cap": str(end_cap.date()),
        "refresh": bool(refresh),
        "authentication_blocked": bool(authentication_blocker),
        "live_or_order_endpoints_used": False,
    }
    write_json_atomic(OUT / "summary.json", summary)
    print(pd.Series(summary).to_json(indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--max-security-ids", type=int)
    parser.add_argument("--context-calendar-days", type=int, default=45)
    parser.add_argument("--data-end")
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    run(
        workers=args.workers,
        refresh=args.refresh,
        max_security_ids=args.max_security_ids,
        context_calendar_days=args.context_calendar_days,
        data_end=args.data_end,
    )


if __name__ == "__main__":
    main()
