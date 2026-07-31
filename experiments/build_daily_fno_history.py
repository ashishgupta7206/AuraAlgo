"""Build exact daily NSE stock F&O membership and contract metadata."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from kronos_dhan.config import CACHE_DIR
from kronos_dhan.fno_history import build_daily_history

OUT = CACHE_DIR / "fno_history"
OBSERVED_SESSIONS = (
    CACHE_DIR
    / "option_mover"
    / "true_watchlists"
    / "checkpoint_returns.parquet"
)


def run(
    start: str,
    end: str,
    refresh: bool = False,
    *,
    use_observed_sessions: bool = True,
) -> dict:
    sessions = None
    session_source = "weekday_fallback"
    if use_observed_sessions and OBSERVED_SESSIONS.exists():
        session_frame = pd.read_parquet(OBSERVED_SESSIONS, columns=["date"])
        sessions = pd.DatetimeIndex(
            pd.to_datetime(session_frame["date"]).dropna().unique()
        )
        session_source = str(OBSERVED_SESSIONS)
    history, manifest = build_daily_history(
        start,
        end,
        refresh=refresh,
        sessions=sessions,
    )
    OUT.mkdir(parents=True, exist_ok=True)
    history_path = OUT / "daily_membership.parquet"
    history.to_parquet(history_path, index=False)
    manifest.to_csv(OUT / "daily_manifest.csv", index=False)
    errors = manifest[manifest["schema"].eq("error")]
    trading = manifest[manifest["symbols"].gt(0)]
    result = {
        "status": "complete" if not history.empty and errors.empty else "incomplete",
        "start": start,
        "end": end,
        "session_source": session_source,
        "sessions_requested": len(manifest),
        "weekdays_requested": len(manifest),
        "trading_days_loaded": len(trading),
        "non_trading_weekdays": int(
            manifest["schema"].eq("non_trading_day").sum()
        ),
        "errors": errors[["date", "error"]].to_dict("records"),
        "snapshots": int(history["date"].nunique()) if len(history) else 0,
        "unique_symbols": int(history["symbol"].nunique()) if len(history) else 0,
        "rows": len(history),
        "missing_lot_rows": int(history["lot_size"].isna().sum())
        if len(history)
        else 0,
        "missing_strike_interval_rows": int(
            history["strike_interval"].isna().sum()
        )
        if len(history)
        else 0,
        "sha256": (
            hashlib.sha256(history_path.read_bytes()).hexdigest()
            if history_path.exists()
            else None
        ),
    }
    (OUT / "daily_summary.json").write_text(
        json.dumps(result, indent=2, default=str),
        encoding="utf-8",
    )
    print(json.dumps(result, indent=2, default=str))
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2023-01-01")
    parser.add_argument(
        "--end",
        default=(pd.Timestamp.now().normalize() - pd.Timedelta(days=1))
        .date()
        .isoformat(),
    )
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument(
        "--weekday-fallback",
        action="store_true",
        help="ignore the observed exchange-session calendar",
    )
    args = parser.parse_args()
    run(
        args.start,
        args.end,
        args.refresh,
        use_observed_sessions=not args.weekday_fallback,
    )


if __name__ == "__main__":
    main()
