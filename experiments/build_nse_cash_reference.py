"""Build official NSE cash daily/previous-close reference data.

The observed five-minute session calendar drives requests, so special weekend
trading sessions are included.  Official cash bhavcopy archives are immutable
and reusable by the one-minute validation and mover-ranking pipelines.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from kronos_dhan.config import CACHE_DIR
from kronos_dhan.minute_csv import write_json_atomic
from kronos_dhan.nse_bhavcopy import (
    BhavcopyDownloadError,
    bhavcopy_cache_path,
    cached_archive_sha256,
    download_bhavcopy,
    read_bhavcopy_archive,
)

OBSERVED = (
    CACHE_DIR
    / "option_mover"
    / "true_watchlists"
    / "checkpoint_returns.parquet"
)
ARCHIVES = CACHE_DIR / "nse_cash_bhavcopy"
OUT = CACHE_DIR / "nse_cash_daily"


def extract_equity_reference(
    normalized: pd.DataFrame,
    *,
    session_date: pd.Timestamp | str,
    archive_path: Path,
) -> pd.DataFrame:
    """Return one strict EQ reference row per symbol for a session."""
    required = {
        "date",
        "symbol",
        "series",
        "open",
        "high",
        "low",
        "close",
        "prev_close",
        "volume",
        "schema",
    }
    missing = required.difference(normalized.columns)
    if missing:
        raise ValueError(f"normalized bhavcopy missing: {sorted(missing)}")
    day = pd.Timestamp(session_date).normalize()
    frame = normalized.copy()
    frame["date"] = pd.to_datetime(frame["date"]).dt.normalize()
    frame["symbol"] = frame["symbol"].astype(str).str.strip().str.upper()
    frame["series"] = frame["series"].astype(str).str.strip().str.upper()
    frame = frame[frame["date"].eq(day) & frame["series"].eq("EQ")].copy()
    for column in ("open", "high", "low", "close", "prev_close", "volume"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.dropna(
        subset=[
            "symbol",
            "open",
            "high",
            "low",
            "close",
            "prev_close",
            "volume",
        ]
    )
    frame = frame[
        frame["open"].gt(0)
        & frame["high"].gt(0)
        & frame["low"].gt(0)
        & frame["close"].gt(0)
        & frame["prev_close"].gt(0)
        & frame["volume"].ge(0)
    ]
    if frame["symbol"].duplicated().any():
        duplicates = frame.loc[
            frame["symbol"].duplicated(keep=False), "symbol"
        ].unique()
        raise ValueError(f"ambiguous EQ symbols: {sorted(duplicates)[:20]}")
    frame["archive_path"] = str(archive_path)
    frame["archive_sha256"] = cached_archive_sha256(archive_path)
    return frame.loc[
        :,
        [
            "date",
            "symbol",
            "open",
            "high",
            "low",
            "close",
            "prev_close",
            "volume",
            "schema",
            "archive_path",
            "archive_sha256",
        ],
    ].sort_values("symbol")


def _atomic_table(frame: pd.DataFrame, path: Path, *, csv: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    if csv:
        frame.to_csv(temporary, index=False, compression="gzip")
    else:
        frame.to_parquet(temporary, index=False)
    temporary.replace(path)


def run(
    *,
    start: str,
    end: str,
    max_sessions: int | None = None,
    request_gap_seconds: float = 0.20,
) -> dict:
    lower, upper = pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize()
    if lower > upper:
        raise ValueError("start must not exceed end")
    observed = pd.read_parquet(OBSERVED, columns=["date"])
    sessions = pd.DatetimeIndex(
        pd.to_datetime(observed["date"]).dropna().unique()
    ).normalize()
    sessions = sessions[(sessions >= lower) & (sessions <= upper)].sort_values()
    if max_sessions is not None:
        sessions = sessions[: int(max_sessions)]
    http = requests.Session()
    pieces: list[pd.DataFrame] = []
    audit: list[dict] = []
    for number, day in enumerate(sessions, 1):
        path = bhavcopy_cache_path(ARCHIVES, day)
        cached = path.exists()
        error = ""
        reference = pd.DataFrame()
        for attempt in range(3):
            try:
                path = download_bhavcopy(day, ARCHIVES, session=http)
                normalized = read_bhavcopy_archive(path, expected_date=day)
                reference = extract_equity_reference(
                    normalized,
                    session_date=day,
                    archive_path=path,
                )
                break
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"[:1000]
                if attempt < 2:
                    time.sleep(1.0 * (attempt + 1))
        if not reference.empty:
            pieces.append(reference)
        audit.append(
            {
                "date": day,
                "status": "complete" if not reference.empty else "failed",
                "eq_symbols": len(reference),
                "archive": str(path),
                "source": "cache" if cached else "official_nse_download",
                "error": error if reference.empty else "",
            }
        )
        print(
            f"{number}/{len(sessions)} date={day.date()} "
            f"status={audit[-1]['status']} eq={len(reference)}",
            flush=True,
        )
        if not cached and request_gap_seconds > 0:
            time.sleep(float(request_gap_seconds))
    daily = pd.concat(pieces, ignore_index=True) if pieces else pd.DataFrame()
    manifest = pd.DataFrame(audit)
    OUT.mkdir(parents=True, exist_ok=True)
    _atomic_table(daily, OUT / "cash_daily.parquet", csv=False)
    _atomic_table(daily, OUT / "cash_daily.csv.gz", csv=True)
    _atomic_table(manifest, OUT / "manifest.csv.gz", csv=True)
    summary = {
        "status": (
            "complete"
            if len(manifest) and manifest["status"].eq("complete").all()
            else "incomplete"
        ),
        "start": str(lower.date()),
        "end": str(upper.date()),
        "observed_sessions_requested": int(len(sessions)),
        "sessions_complete": int(manifest["status"].eq("complete").sum()),
        "sessions_failed": int(manifest["status"].eq("failed").sum()),
        "rows": int(len(daily)),
        "symbols": int(daily["symbol"].nunique()) if len(daily) else 0,
        "special_weekend_sessions": int(
            pd.DatetimeIndex(daily["date"].unique()).weekday.isin([5, 6]).sum()
        )
        if len(daily)
        else 0,
        "source": "official NSE cash bhavcopy archives",
        "live_or_order_endpoints_used": False,
    }
    write_json_atomic(OUT / "summary.json", summary)
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--max-sessions", type=int)
    parser.add_argument("--request-gap-seconds", type=float, default=0.20)
    args = parser.parse_args()
    run(
        start=args.start,
        end=args.end,
        max_sessions=args.max_sessions,
        request_gap_seconds=args.request_gap_seconds,
    )


if __name__ == "__main__":
    main()
