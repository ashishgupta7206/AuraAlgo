"""Build the next-session data-validation ledger for every mover episode.

The option policy may hold through one additional NSE F&O session.  Entry-day
validation alone is therefore insufficient: this utility maps each canonical
first-entry episode to the next observed F&O session and emits the exact
symbol-date pairs consumed by the existing NSE bhavcopy validator.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from kronos_dhan.config import CACHE_DIR
from kronos_dhan.minute_csv import write_json_atomic


EPISODES = CACHE_DIR / "option_mover" / "kronos_first" / "episodes.parquet"
MEMBERSHIP = CACHE_DIR / "fno_history" / "daily_membership.parquet"
OUT = (
    CACHE_DIR
    / "option_mover"
    / "nse_daily_validation"
    / "holding_requirements"
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def map_next_sessions(
    episodes: pd.DataFrame,
    membership: pd.DataFrame,
    *,
    terminal_session: str | pd.Timestamp | None = None,
) -> pd.DataFrame:
    required = {"episode_id", "date", "symbol", "security_id"}
    missing = required.difference(episodes.columns)
    if missing:
        raise ValueError(f"episodes missing columns: {sorted(missing)}")
    if "date" not in membership.columns:
        raise ValueError("membership is missing date")

    sessions = pd.DatetimeIndex(
        pd.to_datetime(membership["date"], errors="coerce")
        .dropna()
        .dt.normalize()
        .unique()
    ).sort_values()
    if terminal_session is not None:
        terminal = pd.Timestamp(terminal_session).normalize()
        sessions = sessions.union(pd.DatetimeIndex([terminal])).sort_values()
    if sessions.empty:
        raise ValueError("membership contains no sessions")

    output = episodes.loc[:, sorted(required)].copy()
    output["entry_date"] = pd.to_datetime(
        output.pop("date"), errors="coerce"
    ).dt.normalize()
    if output["entry_date"].isna().any():
        raise ValueError("episodes contain invalid dates")
    positions = np.searchsorted(
        sessions.to_numpy(dtype="datetime64[ns]"),
        output["entry_date"].to_numpy(dtype="datetime64[ns]"),
        side="right",
    )
    available = positions < len(sessions)
    output["date"] = pd.NaT
    output.loc[available, "date"] = sessions.to_numpy()[positions[available]]
    output["holding_session_available"] = available
    output["symbol"] = output["symbol"].astype("string").str.upper()
    output = output.sort_values(
        ["date", "symbol", "episode_id"], kind="stable", na_position="last"
    ).reset_index(drop=True)
    return output


def _write_parquet_atomic(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    frame.to_parquet(temporary, index=False)
    os.replace(temporary, path)


def run(*, terminal_session: str | None = None) -> dict:
    episodes = pd.read_parquet(EPISODES)
    membership = pd.read_parquet(MEMBERSHIP, columns=["date"])
    holding = map_next_sessions(
        episodes,
        membership,
        terminal_session=terminal_session,
    )
    available = holding.loc[holding["holding_session_available"]].copy()
    OUT.mkdir(parents=True, exist_ok=True)
    output_path = OUT / "holding_candidates.parquet"
    _write_parquet_atomic(available, output_path)
    summary = {
        "status": (
            "complete"
            if len(available) == len(episodes)
            else "incomplete_terminal_session"
        ),
        "episode_source": str(EPISODES),
        "episode_source_sha256": _sha256(EPISODES),
        "membership_source": str(MEMBERSHIP),
        "membership_source_sha256": _sha256(MEMBERSHIP),
        "terminal_session": terminal_session,
        "episodes": len(episodes),
        "holding_sessions_resolved": len(available),
        "unique_validation_jobs": int(
            available[["date", "symbol"]].drop_duplicates().shape[0]
        ),
        "first_holding_session": available["date"].min(),
        "last_holding_session": available["date"].max(),
        "output": str(output_path),
        "output_sha256": _sha256(output_path),
        "live_or_order_endpoints_used": False,
    }
    write_json_atomic(OUT / "summary.json", summary)
    print(json.dumps(summary, indent=2, default=str))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--terminal-session")
    args = parser.parse_args()
    run(terminal_session=args.terminal_session)


if __name__ == "__main__":
    main()
