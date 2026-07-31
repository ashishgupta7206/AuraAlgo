"""Audit mover one-minute CSV sessions against official NSE daily bhavcopies.

This utility is deliberately historical and read-only with respect to the
minute store.  Missing official archives are downloaded only when
``--download-missing`` is supplied.  Every candidate session receives either
PASS or explicit quarantine reason codes.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import sys
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from kronos_dhan.config import CACHE_DIR
from kronos_dhan.minute_csv import read_security_csv
from kronos_dhan.nse_bhavcopy import (
    BhavcopyCacheError,
    BhavcopyDownloadError,
    ValidationReason,
    ValidationStatus,
    ValidationTolerances,
    bhavcopy_cache_path,
    cached_archive_sha256,
    download_bhavcopy,
    read_bhavcopy_archive,
    validate_minute_session,
)

DEFAULT_CANDIDATES = (
    CACHE_DIR
    / "option_mover"
    / "true_watchlists"
    / "selected_movers.parquet"
)
DEFAULT_MAPPING = (
    CACHE_DIR
    / "option_mover"
    / "full_underlyings"
    / "symbol_mapping.parquet"
)
DEFAULT_MINUTE_ROOT = CACHE_DIR / "option_mover" / "one_minute_csv"
DEFAULT_BHAVCOPY_CACHE = CACHE_DIR / "nse_cash_bhavcopy"
DEFAULT_OUTPUT_ROOT = CACHE_DIR / "option_mover" / "nse_daily_validation"


def _read_table(path: Path) -> pd.DataFrame:
    suffixes = "".join(Path(path).suffixes).lower()
    if suffixes.endswith(".parquet"):
        return pd.read_parquet(path)
    if suffixes.endswith(".csv") or suffixes.endswith(".csv.gz"):
        return pd.read_csv(path)
    raise ValueError(f"unsupported input table: {path}")


def build_validation_jobs(
    candidates: pd.DataFrame,
    mapping: pd.DataFrame,
    *,
    start: pd.Timestamp | str,
    end: pd.Timestamp | str,
) -> pd.DataFrame:
    """Resolve unique candidate symbol-sessions to historical security ids."""
    required_candidates = {"date", "symbol"}
    missing = required_candidates.difference(candidates.columns)
    if missing:
        raise ValueError(f"candidate table missing columns: {sorted(missing)}")
    required_mapping = {"historical_symbol", "security_id"}
    missing = required_mapping.difference(mapping.columns)
    if missing:
        raise ValueError(f"mapping table missing columns: {sorted(missing)}")

    lower = pd.Timestamp(start).normalize()
    upper = pd.Timestamp(end).normalize()
    if lower > upper:
        raise ValueError("start must not be after end")

    jobs = candidates.loc[:, ["date", "symbol"]].copy()
    jobs["date"] = pd.to_datetime(jobs["date"], errors="coerce").dt.normalize()
    if jobs["date"].isna().any():
        raise ValueError("candidate table contains invalid dates")
    jobs["symbol"] = jobs["symbol"].astype("string").str.strip().str.upper()
    if jobs["symbol"].isna().any() or jobs["symbol"].eq("").any():
        raise ValueError("candidate table contains blank symbols")
    jobs = jobs.loc[jobs["date"].between(lower, upper)]
    jobs = jobs.drop_duplicates(["date", "symbol"]).copy()

    resolved = mapping.loc[:, ["historical_symbol", "security_id"]].copy()
    resolved["historical_symbol"] = (
        resolved["historical_symbol"]
        .astype("string")
        .str.strip()
        .str.upper()
    )
    if resolved["historical_symbol"].duplicated().any():
        duplicates = sorted(
            resolved.loc[
                resolved["historical_symbol"].duplicated(keep=False),
                "historical_symbol",
            ].dropna().unique()
        )
        raise ValueError(
            f"historical symbol mapping is ambiguous: {duplicates[:20]}"
        )
    jobs = jobs.merge(
        resolved,
        left_on="symbol",
        right_on="historical_symbol",
        how="left",
        validate="many_to_one",
    ).drop(columns="historical_symbol")
    return jobs.sort_values(["date", "symbol"]).reset_index(drop=True)


def _quarantine_record(
    day: pd.Timestamp,
    symbol: str,
    security_id: int | float | None,
    reason: ValidationReason,
    detail: str = "",
) -> dict[str, Any]:
    return {
        "date": day.date().isoformat(),
        "symbol": symbol,
        "series": "EQ",
        "security_id": security_id,
        "status": ValidationStatus.QUARANTINE.value,
        "reason_codes": reason.value,
        "detail": str(detail)[:1000],
    }


def _write_csv_exclusive(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"refusing to overwrite audit output: {path}")
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        frame.to_csv(temporary, index=False)
        # The run directory is unique and checked above; replace only publishes
        # a completed temporary file, never an existing report.
        if path.exists():
            raise FileExistsError(
                f"refusing to overwrite audit output: {path}"
            )
        os.replace(temporary, path)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def _write_json_exclusive(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"refusing to overwrite audit output: {path}")
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(
            json.dumps(payload, indent=2, default=str),
            encoding="utf-8",
        )
        if path.exists():
            raise FileExistsError(
                f"refusing to overwrite audit output: {path}"
            )
        os.replace(temporary, path)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def run(
    *,
    candidates_path: Path,
    mapping_path: Path,
    minute_root: Path,
    bhavcopy_cache: Path,
    output_dir: Path,
    start: str,
    end: str,
    download_missing: bool = False,
    max_jobs: int | None = None,
    tolerances: ValidationTolerances | None = None,
) -> dict[str, Any]:
    """Run a bounded historical validation and write immutable audit files."""
    candidates_path = Path(candidates_path)
    mapping_path = Path(mapping_path)
    minute_root = Path(minute_root)
    output_dir = Path(output_dir)
    if not candidates_path.exists() or not mapping_path.exists():
        raise FileNotFoundError("candidate selections or symbol mapping is missing")
    if not minute_root.exists():
        raise FileNotFoundError(f"one-minute CSV root is missing: {minute_root}")
    jobs = build_validation_jobs(
        _read_table(candidates_path),
        _read_table(mapping_path),
        start=start,
        end=end,
    )
    if max_jobs is not None:
        if int(max_jobs) < 1:
            raise ValueError("max_jobs must be positive")
        jobs = jobs.head(int(max_jobs)).copy()
    if jobs.empty:
        raise ValueError("no candidate sessions fall inside the requested range")

    limits = tolerances or ValidationTolerances()
    records: list[dict[str, Any]] = []
    sessions_downloaded = 0
    sessions_from_cache = 0
    ready_job_pieces: list[pd.DataFrame] = []
    bhavcopy_by_day: dict[
        pd.Timestamp,
        tuple[pd.DataFrame, str, str],
    ] = {}

    # Resolve and validate each official archive once.  Retain only the rows
    # needed by that day's candidate set (plus one sentinel row so a genuinely
    # missing candidate is classified as row-missing rather than date-missing).
    for number, (day, day_jobs) in enumerate(jobs.groupby("date", sort=True), 1):
        day = pd.Timestamp(day).normalize()
        archive_path = bhavcopy_cache_path(bhavcopy_cache, day)
        archive_was_cached = archive_path.exists()
        try:
            if archive_was_cached:
                bhavcopy = read_bhavcopy_archive(
                    archive_path,
                    expected_date=day,
                )
                sessions_from_cache += 1
            elif download_missing:
                archive_path = download_bhavcopy(day, bhavcopy_cache)
                bhavcopy = read_bhavcopy_archive(
                    archive_path,
                    expected_date=day,
                )
                sessions_downloaded += 1
            else:
                for job in day_jobs.itertuples(index=False):
                    records.append(
                        _quarantine_record(
                            day,
                            str(job.symbol),
                            job.security_id,
                            ValidationReason.BHAVCOPY_ARCHIVE_MISSING,
                            str(archive_path),
                        )
                    )
                continue
        except BhavcopyDownloadError as exc:
            for job in day_jobs.itertuples(index=False):
                records.append(
                    _quarantine_record(
                        day,
                        str(job.symbol),
                        job.security_id,
                        ValidationReason.BHAVCOPY_DOWNLOAD_FAILED,
                        str(exc),
                    )
                )
            continue
        except BhavcopyCacheError as exc:
            for job in day_jobs.itertuples(index=False):
                records.append(
                    _quarantine_record(
                        day,
                        str(job.symbol),
                        job.security_id,
                        ValidationReason.BHAVCOPY_ARCHIVE_INVALID,
                        str(exc),
                    )
                )
            continue

        archive_hash = cached_archive_sha256(archive_path)
        selected_symbols = {
            str(symbol).strip().upper() for symbol in day_jobs["symbol"]
        }
        bhavcopy_symbols = (
            bhavcopy["symbol"].astype("string").str.strip().str.upper()
        )
        compact_bhavcopy = bhavcopy.loc[
            bhavcopy_symbols.isin(selected_symbols)
        ].copy()
        compact_bhavcopy = pd.concat(
            [compact_bhavcopy, bhavcopy.head(1)],
            ignore_index=True,
        ).drop_duplicates()
        bhavcopy_by_day[day] = (
            compact_bhavcopy,
            str(archive_path),
            archive_hash,
        )
        ready_job_pieces.append(day_jobs.copy())
        print(
            f"archive {number}/{jobs['date'].nunique()} date={day.date()} "
            f"candidates={len(day_jobs)}",
            flush=True,
        )

    ready_jobs = (
        pd.concat(ready_job_pieces, ignore_index=True)
        if ready_job_pieces
        else jobs.iloc[0:0].copy()
    )
    missing_mapping = ready_jobs["security_id"].isna()
    for job in ready_jobs.loc[missing_mapping].itertuples(index=False):
        records.append(
            _quarantine_record(
                pd.Timestamp(job.date).normalize(),
                str(job.symbol),
                None,
                ValidationReason.SECURITY_MAPPING_MISSING,
            )
        )
    mapped_jobs = ready_jobs.loc[~missing_mapping].copy()
    if not mapped_jobs.empty:
        mapped_jobs["security_id"] = mapped_jobs["security_id"].astype("int64")

    # Load each multi-year security history exactly once, retain only its
    # requested sessions, and then run the unchanged per-session validator.
    # The previous date-major loop redundantly decompressed the same yearly CSV
    # dozens of times and made a full audit unnecessarily slow.
    security_groups = list(mapped_jobs.groupby("security_id", sort=True))
    for number, (security_id, security_jobs) in enumerate(security_groups, 1):
        security_id = int(security_id)
        security_folder = minute_root / f"security_id={security_id}"
        if not security_folder.exists():
            for job in security_jobs.itertuples(index=False):
                records.append(
                    _quarantine_record(
                        pd.Timestamp(job.date).normalize(),
                        str(job.symbol),
                        security_id,
                        ValidationReason.MINUTE_FILE_MISSING,
                        str(security_folder),
                    )
                )
            continue
        try:
            first_day = pd.to_datetime(security_jobs["date"]).min().normalize()
            last_day = pd.to_datetime(security_jobs["date"]).max().normalize()
            minute_all = read_security_csv(
                minute_root,
                security_id,
                start=first_day,
                end=last_day + pd.Timedelta(hours=23, minutes=59),
            )
            requested_days = {
                pd.Timestamp(day).normalize() for day in security_jobs["date"]
            }
            if minute_all.empty:
                minute_by_day: dict[pd.Timestamp, pd.DataFrame] = {}
            else:
                minute_days = pd.DatetimeIndex(minute_all.index).normalize()
                minute_relevant = minute_all.loc[
                    minute_days.isin(requested_days)
                ].copy()
                minute_by_day = {
                    pd.Timestamp(day).normalize(): frame.copy()
                    for day, frame in minute_relevant.groupby(
                        minute_relevant.index.normalize(),
                        sort=False,
                    )
                }
        except Exception as exc:
            for job in security_jobs.itertuples(index=False):
                records.append(
                    _quarantine_record(
                        pd.Timestamp(job.date).normalize(),
                        str(job.symbol),
                        security_id,
                        ValidationReason.UTILITY_ERROR,
                        f"{type(exc).__name__}: {exc}",
                    )
                )
            continue

        for job in security_jobs.itertuples(index=False):
            day = pd.Timestamp(job.date).normalize()
            symbol = str(job.symbol)
            compact_bhavcopy, archive_path, archive_hash = bhavcopy_by_day[day]
            try:
                minute = minute_by_day.get(day, minute_all.iloc[0:0])
                result = validate_minute_session(
                    minute,
                    compact_bhavcopy,
                    symbol=symbol,
                    session_date=day,
                    series="EQ",
                    tolerances=limits,
                )
                record = result.to_record()
                record.update(
                    {
                        "security_id": security_id,
                        "bhavcopy_archive": archive_path,
                        "bhavcopy_sha256": archive_hash,
                        "detail": "",
                    }
                )
                records.append(record)
            except Exception as exc:
                records.append(
                    _quarantine_record(
                        day,
                        symbol,
                        security_id,
                        ValidationReason.UTILITY_ERROR,
                        f"{type(exc).__name__}: {exc}",
                    )
                )
        print(
            f"security {number}/{len(security_groups)} "
            f"security_id={security_id} candidates={len(security_jobs)}",
            flush=True,
        )

    report = pd.DataFrame(records).sort_values(["date", "symbol"])
    quarantine = report.loc[
        report["status"].eq(ValidationStatus.QUARANTINE.value)
    ].copy()
    structure_quarantine = report.loc[
        ~report["intraday_structure_status"].eq(
            ValidationStatus.PASS.value
        )
    ].copy()
    _write_csv_exclusive(report, output_dir / "session_validation.csv")
    _write_csv_exclusive(quarantine, output_dir / "quarantine.csv")
    _write_csv_exclusive(
        structure_quarantine,
        output_dir / "intraday_structure_quarantine.csv",
    )
    reason_counts: dict[str, int] = {}
    for codes in quarantine["reason_codes"].fillna(""):
        for code in str(codes).split("|"):
            if code:
                reason_counts[code] = reason_counts.get(code, 0) + 1
    passed = int(report["status"].eq(ValidationStatus.PASS.value).sum())
    structure_passed = int(
        report["intraday_structure_status"]
        .eq(ValidationStatus.PASS.value)
        .sum()
    )
    summary = {
        "status": "complete",
        "generated_at": datetime.now().astimezone().isoformat(),
        "source": "official_nse_cash_bhavcopy",
        "official_reports_page": "https://www.nseindia.com/all-reports",
        "start": str(pd.Timestamp(start).date()),
        "end": str(pd.Timestamp(end).date()),
        "candidate_sessions": int(len(report)),
        "passed": passed,
        "quarantined": int(len(report) - passed),
        "pass_rate": float(passed / len(report)),
        "intraday_structure_passed": structure_passed,
        "intraday_structure_quarantined": int(
            len(report) - structure_passed
        ),
        "intraday_structure_pass_rate": float(
            structure_passed / len(report)
        ),
        "sessions_from_cache": sessions_from_cache,
        "sessions_downloaded": sessions_downloaded,
        "download_missing": bool(download_missing),
        "reason_counts": dict(sorted(reason_counts.items())),
        "tolerances": {
            "price_atol": limits.price_atol,
            "price_rtol": limits.price_rtol,
            "intraday_extreme_atol": limits.intraday_extreme_atol,
            "intraday_extreme_rtol": limits.intraday_extreme_rtol,
            "volume_atol": limits.volume_atol,
            "volume_rtol": limits.volume_rtol,
            "min_regular_bars": limits.min_regular_bars,
            "max_consecutive_missing": limits.max_consecutive_missing,
        },
        "live_or_order_endpoints_used": False,
    }
    _write_json_exclusive(summary, output_dir / "summary.json")
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--candidates", type=Path, default=DEFAULT_CANDIDATES)
    parser.add_argument("--mapping", type=Path, default=DEFAULT_MAPPING)
    parser.add_argument("--minute-root", type=Path, default=DEFAULT_MINUTE_ROOT)
    parser.add_argument(
        "--bhavcopy-cache",
        type=Path,
        default=DEFAULT_BHAVCOPY_CACHE,
    )
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--run-id")
    parser.add_argument("--max-jobs", type=int)
    parser.add_argument("--download-missing", action="store_true")
    args = parser.parse_args()
    run_id = args.run_id or datetime.now().strftime("%Y%m%d_%H%M%S")
    run(
        candidates_path=args.candidates,
        mapping_path=args.mapping,
        minute_root=args.minute_root,
        bhavcopy_cache=args.bhavcopy_cache,
        output_dir=args.output_root / run_id,
        start=args.start,
        end=args.end,
        download_missing=args.download_missing,
        max_jobs=args.max_jobs,
    )


if __name__ == "__main__":
    main()
