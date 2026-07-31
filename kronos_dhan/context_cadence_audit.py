"""Post-hoc cadence audit for frozen Kronos mover contexts.

The original feature builder intentionally remains immutable while a long GPU
experiment is running.  This module reconstructs the exact contexts that the
builder used and independently asks a stricter question: did the 512 rows
correspond to the prior 512 *expected exchange bars*?

Session dates come from the frozen official F&O membership ledger.  A session
is assigned the standard 09:15-15:30 grid only when the frozen mover coverage
audit supports that interpretation:

* all five regular checkpoints were accepted; or
* it is a weekday session and at least four checkpoints were accepted.

Everything else is an unsupported special/partial session.  Contexts whose
512-bar lookback could include such a session are marked ``unverifiable``.
The module never infers a special-session clock from one instrument's observed
bars and never reruns Kronos.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Mapping

import numpy as np
import pandas as pd


CONTEXT_BARS = 512
REGULAR_OPEN_MINUTE = 9 * 60 + 15
REGULAR_CLOSE_MINUTE = 15 * 60 + 30
REVIEWED_CHECKPOINTS = ("09:45", "10:45", "11:45", "12:45", "13:45")
TIMEFRAME_MINUTES = {"1m": 1, "5m": 5}


def index_sha256(index: pd.Index) -> str:
    """Hash a datetime index independently of the installed pandas version."""

    values = pd.DatetimeIndex(pd.to_datetime(index, errors="raise"))
    # ``DatetimeIndex.asi8`` follows the index's native unit in newer pandas
    # releases (often microseconds), so normalize explicitly to nanoseconds.
    nanoseconds = np.asarray(
        values.to_numpy(dtype="datetime64[ns]").view("i8"),
        dtype=">i8",
    )
    return hashlib.sha256(nanoseconds.tobytes()).hexdigest()


def legacy_context_sha256(frame: pd.DataFrame) -> str:
    """Reproduce the feature builder's pandas-dependent context hash."""

    digest = hashlib.sha256()
    digest.update(
        pd.util.hash_pandas_object(frame, index=True).values.tobytes()
    )
    return digest.hexdigest()


def _as_bool(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series.dtype):
        return series.fillna(False).astype(bool)
    normalized = series.astype("string").str.strip().str.lower()
    valid = normalized.isin({"true", "false", "1", "0", "yes", "no"})
    if not bool(valid.all()):
        invalid = sorted(normalized.loc[~valid].dropna().unique().tolist())
        raise ValueError(f"coverage audit contains invalid accepted values: {invalid}")
    return normalized.isin({"true", "1", "yes"})


def _schedule_sha256(table: pd.DataFrame) -> str:
    columns = [
        "date",
        "schedule_status",
        "schedule_reason",
        "accepted_checkpoints",
        "checkpoint_rows",
    ]
    canonical = table.loc[:, columns].copy()
    canonical["date"] = pd.to_datetime(canonical["date"]).dt.strftime("%Y-%m-%d")
    payload = canonical.to_csv(
        index=False,
        lineterminator="\n",
        float_format="%.12g",
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True)
class ScheduleExpectation:
    """Expected prior-bar index or a fail-closed reason."""

    status: str
    index: pd.DatetimeIndex
    unsupported_sessions: tuple[pd.Timestamp, ...] = ()
    reason: str = ""


class ReviewedBarSchedule:
    """Frozen regular grids plus explicit unsupported session dates."""

    def __init__(self, session_table: pd.DataFrame):
        required = {
            "date",
            "schedule_status",
            "schedule_reason",
            "accepted_checkpoints",
            "checkpoint_rows",
        }
        missing = required.difference(session_table.columns)
        if missing:
            raise ValueError(
                f"session schedule missing columns: {sorted(missing)}"
            )
        table = session_table.copy()
        table["date"] = pd.to_datetime(
            table["date"], errors="coerce"
        ).dt.normalize()
        if table["date"].isna().any():
            raise ValueError("session schedule contains invalid dates")
        if table["date"].duplicated().any():
            raise ValueError("session schedule contains duplicate dates")
        table = table.sort_values("date", kind="stable").reset_index(drop=True)
        invalid_status = set(table["schedule_status"]).difference(
            {"supported_standard", "unsupported_special"}
        )
        if invalid_status:
            raise ValueError(
                f"session schedule contains invalid statuses: {sorted(invalid_status)}"
            )
        self.table = table
        self.fingerprint = _schedule_sha256(table)
        self.supported_sessions = pd.DatetimeIndex(
            table.loc[
                table["schedule_status"].eq("supported_standard"), "date"
            ]
        )
        self.unsupported_sessions = pd.DatetimeIndex(
            table.loc[
                table["schedule_status"].eq("unsupported_special"), "date"
            ]
        )
        self.official_sessions = pd.DatetimeIndex(table["date"])
        if self.supported_sessions.empty:
            raise ValueError("session schedule has no supported standard sessions")
        self._grids = {
            timeframe: self._build_grid(minutes)
            for timeframe, minutes in TIMEFRAME_MINUTES.items()
        }

    def _build_grid(self, step_minutes: int) -> pd.DatetimeIndex:
        indexes = []
        final_start = REGULAR_CLOSE_MINUTE - int(step_minutes)
        for day in self.supported_sessions:
            offsets = np.arange(
                REGULAR_OPEN_MINUTE,
                final_start + 1,
                int(step_minutes),
                dtype=np.int64,
            )
            indexes.append(
                pd.DatetimeIndex(
                    pd.Timestamp(day) + pd.to_timedelta(offsets, unit="m")
                )
            )
        if not indexes:
            return pd.DatetimeIndex([])
        values = np.concatenate(
            [
                index.to_numpy(dtype="datetime64[ns]")
                for index in indexes
            ]
        )
        return pd.DatetimeIndex(values)

    def expected_context(
        self,
        cutoff: pd.Timestamp,
        timeframe: str,
        *,
        bars: int = CONTEXT_BARS,
    ) -> ScheduleExpectation:
        """Return the expected prior exchange bars, or fail closed."""

        if timeframe not in TIMEFRAME_MINUTES:
            raise ValueError(f"unsupported timeframe: {timeframe}")
        if int(bars) < 1:
            raise ValueError("bars must be positive")
        cutoff = pd.Timestamp(cutoff)
        cutoff_day = cutoff.normalize()
        if cutoff_day not in self.official_sessions:
            return ScheduleExpectation(
                status="calendar_session_unavailable",
                index=pd.DatetimeIndex([]),
                reason=f"{cutoff_day.date().isoformat()} is not in the official ledger",
            )
        if cutoff_day in self.unsupported_sessions:
            return ScheduleExpectation(
                status="unsupported_special_session",
                index=pd.DatetimeIndex([]),
                unsupported_sessions=(cutoff_day,),
                reason="decision session has no reviewed standard clock",
            )
        grid = self._grids[timeframe]
        prior = grid[grid <= cutoff]
        if len(prior) < int(bars):
            return ScheduleExpectation(
                status="calendar_lookback_unavailable",
                index=pd.DatetimeIndex(prior),
                reason=(
                    f"only {len(prior)} reviewed {timeframe} bars precede cutoff"
                ),
            )
        expected = pd.DatetimeIndex(prior[-int(bars) :])
        start_day = expected[0].normalize()
        unsupported = self.unsupported_sessions[
            (self.unsupported_sessions >= start_day)
            & (self.unsupported_sessions <= cutoff_day)
        ]
        if len(unsupported):
            return ScheduleExpectation(
                status="unsupported_special_session_in_lookback",
                index=expected,
                unsupported_sessions=tuple(
                    pd.Timestamp(value) for value in unsupported
                ),
                reason=(
                    "the 512-bar lookback can include a session whose exact "
                    "intraday clock is not reviewed"
                ),
            )
        return ScheduleExpectation(status="pass", index=expected)


def build_reviewed_bar_schedule(
    membership: pd.DataFrame,
    coverage_audit: pd.DataFrame,
) -> ReviewedBarSchedule:
    """Classify official sessions without inventing special-session hours."""

    if "date" not in membership:
        raise ValueError("membership ledger is missing date")
    required_coverage = {"date", "checkpoint", "accepted"}
    missing = required_coverage.difference(coverage_audit.columns)
    if missing:
        raise ValueError(
            f"coverage audit missing columns: {sorted(missing)}"
        )
    official_dates = pd.Series(
        pd.to_datetime(membership["date"], errors="coerce").dt.normalize().unique()
    ).sort_values(ignore_index=True)
    if official_dates.isna().any() or official_dates.empty:
        raise ValueError("membership ledger contains no valid session dates")

    coverage = coverage_audit.loc[
        :, ["date", "checkpoint", "accepted"]
    ].copy()
    coverage["date"] = pd.to_datetime(
        coverage["date"], errors="coerce"
    ).dt.normalize()
    if coverage["date"].isna().any():
        raise ValueError("coverage audit contains invalid dates")
    coverage["checkpoint"] = coverage["checkpoint"].astype(str)
    invalid_checkpoints = set(coverage["checkpoint"]).difference(
        REVIEWED_CHECKPOINTS
    )
    if invalid_checkpoints:
        raise ValueError(
            f"coverage audit has unexpected checkpoints: {sorted(invalid_checkpoints)}"
        )
    if coverage.duplicated(["date", "checkpoint"]).any():
        raise ValueError("coverage audit duplicates a date/checkpoint")
    coverage["accepted"] = _as_bool(coverage["accepted"])
    grouped = coverage.groupby("date", sort=True).agg(
        checkpoint_rows=("checkpoint", "size"),
        accepted_checkpoints=("accepted", "sum"),
    )
    official_index = pd.DatetimeIndex(official_dates)
    coverage_index = pd.DatetimeIndex(grouped.index)
    if not official_index.equals(coverage_index):
        missing_coverage = official_index.difference(coverage_index)
        extra_coverage = coverage_index.difference(official_index)
        raise ValueError(
            "official membership and coverage session sets differ: "
            f"missing_coverage={len(missing_coverage)}, "
            f"extra_coverage={len(extra_coverage)}"
        )
    if not grouped["checkpoint_rows"].eq(len(REVIEWED_CHECKPOINTS)).all():
        bad = grouped.loc[
            ~grouped["checkpoint_rows"].eq(len(REVIEWED_CHECKPOINTS))
        ].index.strftime("%Y-%m-%d").tolist()
        raise ValueError(
            f"coverage audit lacks five checkpoint rows for sessions: {bad[:5]}"
        )

    table = grouped.reset_index()
    weekday = table["date"].dt.weekday.lt(5)
    full_support = table["accepted_checkpoints"].eq(
        len(REVIEWED_CHECKPOINTS)
    )
    # A weekday with one isolated rejected checkpoint (the frozen corpus has
    # the 2024-06-04 coverage event) retains the standard official clock.  A
    # weekday with fewer than four accepted checkpoints remains unsupported.
    weekday_standard = weekday & table["accepted_checkpoints"].ge(4)
    supported = full_support | weekday_standard
    table["schedule_status"] = np.where(
        supported, "supported_standard", "unsupported_special"
    )
    table["schedule_reason"] = np.select(
        [
            full_support,
            weekday_standard,
            ~weekday & ~full_support,
            weekday & table["accepted_checkpoints"].eq(0),
        ],
        [
            "all_regular_checkpoints_accepted",
            "weekday_standard_isolated_checkpoint_coverage_failure",
            "weekend_partial_session_clock_unreviewed",
            "weekday_session_without_regular_checkpoint_support",
        ],
        default="incomplete_session_clock_unreviewed",
    )
    return ReviewedBarSchedule(table)


def _sample_timestamps(index: pd.DatetimeIndex, limit: int = 5) -> str:
    return "|".join(pd.Timestamp(value).isoformat() for value in index[:limit])


def audit_timeframe_context(
    actual_context: pd.DataFrame,
    *,
    decision_time: pd.Timestamp,
    timeframe: str,
    schedule: ReviewedBarSchedule,
    recorded_context_hash: object,
    recorded_context_status: object,
    required_bars: int = CONTEXT_BARS,
    require_recorded_hash_match: bool = True,
) -> dict[str, object]:
    """Audit one reconstructed context against hash and calendar cadence."""

    if timeframe not in TIMEFRAME_MINUTES:
        raise ValueError(f"unsupported timeframe: {timeframe}")
    frame = actual_context.copy()
    frame.index = pd.DatetimeIndex(pd.to_datetime(frame.index), name="time")
    cutoff = pd.Timestamp(decision_time) - pd.Timedelta(
        minutes=TIMEFRAME_MINUTES[timeframe]
    )
    expectation = schedule.expected_context(
        cutoff, timeframe, bars=required_bars
    )
    actual_index = pd.DatetimeIndex(frame.index)
    expected_index = expectation.index
    recorded_hash = (
        str(recorded_context_hash).strip()
        if recorded_context_hash is not None
        and not pd.isna(recorded_context_hash)
        else ""
    )
    recomputed_hash = legacy_context_sha256(frame) if len(frame) else ""
    hash_available = len(recorded_hash) == 64
    hash_matches = bool(
        hash_available and recorded_hash == recomputed_hash
    )
    missing = expected_index.difference(actual_index)
    unexpected = actual_index.difference(expected_index)
    cadence_matches = bool(
        expectation.status == "pass"
        and actual_index.equals(expected_index)
    )
    recorded_ready = str(recorded_context_status) == "ready"

    reasons: list[str] = []
    severity = "pass"
    if not recorded_ready:
        reasons.append("SOURCE_CONTEXT_NOT_READY")
        severity = "quarantine"
    if not hash_available:
        reasons.append("RECORDED_CONTEXT_HASH_UNAVAILABLE")
        severity = "quarantine"
    elif require_recorded_hash_match and not hash_matches:
        reasons.append("RECORDED_CONTEXT_HASH_MISMATCH")
        severity = "quarantine"
    if expectation.status != "pass":
        reasons.append(expectation.status.upper())
        if severity == "pass":
            severity = "unverifiable"
    elif not cadence_matches:
        reasons.append("EXPECTED_BAR_INDEX_MISMATCH")
        severity = "quarantine"
    if len(frame) != int(required_bars):
        reasons.append("CONTEXT_ROW_COUNT_MISMATCH")
        severity = "quarantine"
    if len(frame) and actual_index[-1] != cutoff:
        reasons.append("CONTEXT_CUTOFF_MISMATCH")
        severity = "quarantine"

    return {
        "cadence_status": severity,
        "reason_codes": "|".join(dict.fromkeys(reasons)) or "PASS",
        "recorded_context_status": str(recorded_context_status),
        "recorded_context_sha256": recorded_hash,
        "recomputed_context_sha256": recomputed_hash,
        "recorded_hash_available": hash_available,
        "recorded_hash_matches": hash_matches if hash_available else None,
        "required_rows": int(required_bars),
        "actual_rows": int(len(actual_index)),
        "expected_rows": int(len(expected_index)),
        "expected_cutoff": cutoff,
        "actual_first": actual_index[0] if len(actual_index) else pd.NaT,
        "actual_last": actual_index[-1] if len(actual_index) else pd.NaT,
        "expected_first": expected_index[0] if len(expected_index) else pd.NaT,
        "expected_last": expected_index[-1] if len(expected_index) else pd.NaT,
        "actual_index_sha256": index_sha256(actual_index),
        "expected_index_sha256": index_sha256(expected_index),
        "missing_expected_bars": int(len(missing)),
        "unexpected_bars": int(len(unexpected)),
        "missing_expected_sample": _sample_timestamps(missing),
        "unexpected_sample": _sample_timestamps(unexpected),
        "calendar_expectation_status": expectation.status,
        "unsupported_sessions": "|".join(
            value.date().isoformat()
            for value in expectation.unsupported_sessions
        ),
        "cadence_matches": cadence_matches,
    }


def audit_episode_contexts(
    contexts: Mapping[str, pd.DataFrame],
    *,
    episode_id: str,
    security_id: int,
    decision_time: pd.Timestamp,
    schedule: ReviewedBarSchedule,
    feature_metadata: Mapping[str, object],
    required_bars: int = CONTEXT_BARS,
    require_recorded_hash_match: bool = True,
) -> dict[str, object]:
    """Return one evaluator-joinable context audit row."""

    output: dict[str, object] = {
        "episode_id": str(episode_id),
        "security_id": int(security_id),
        "decision_time": pd.Timestamp(decision_time),
        "source_feature_status": str(
            feature_metadata.get("feature_status", "")
        ),
        "reviewed_schedule_sha256": schedule.fingerprint,
    }
    severities = []
    reasons = []
    for timeframe in ("1m", "5m"):
        frame = contexts.get(timeframe, pd.DataFrame())
        audit = audit_timeframe_context(
            frame,
            decision_time=decision_time,
            timeframe=timeframe,
            schedule=schedule,
            recorded_context_hash=feature_metadata.get(
                f"context_{timeframe}_sha256"
            ),
            recorded_context_status=feature_metadata.get(
                f"context_{timeframe}_status"
            ),
            required_bars=required_bars,
            require_recorded_hash_match=require_recorded_hash_match,
        )
        severities.append(str(audit["cadence_status"]))
        if audit["reason_codes"] != "PASS":
            reasons.extend(
                f"{timeframe.upper()}_{reason}"
                for reason in str(audit["reason_codes"]).split("|")
            )
        output.update(
            {
                f"context_{timeframe}_{key}": value
                for key, value in audit.items()
            }
        )
    if "quarantine" in severities:
        overall = "quarantine"
    elif "unverifiable" in severities:
        overall = "unverifiable"
    else:
        overall = "pass"
    output["context_audit_status"] = overall
    output["context_audit_reason_codes"] = (
        "|".join(dict.fromkeys(reasons)) or "PASS"
    )
    output["policy_context_eligible"] = overall == "pass"
    return output
