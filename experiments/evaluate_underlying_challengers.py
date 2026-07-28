"""Preregistered second-stage underlying challengers.

This file intentionally fixes every candidate, filter, horizon, and gate before
the locked 2026 sample is evaluated.  Candidate selection uses 2023-2024 for
design and 2025 for validation.  The 2026 sample is opened only for candidates
that pass both earlier periods.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys
from typing import Callable

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from kronos_dhan.config import CACHE_DIR

INPUT = CACHE_DIR / "option_mover" / "underlying_study" / "events.parquet"
OUT = CACHE_DIR / "option_mover" / "underlying_study"
DESIGN_END = pd.Timestamp("2024-12-31 23:59:59")
VALIDATION_END = pd.Timestamp("2025-12-31 23:59:59")
DESIGN_MIN_EVENTS = 150
DESIGN_MIN_SESSIONS = 75
DESIGN_MIN_HAC_T = 2.5
VALIDATION_MIN_EVENTS = 50
VALIDATION_MIN_SESSIONS = 30
VALIDATION_MIN_HAC_T = 1.5
HOLDOUT_MIN_EVENTS = 50
HOLDOUT_MIN_SESSIONS = 30
HOLDOUT_MIN_HAC_T = 1.5
BOOTSTRAP_SAMPLES = 2_000
SEED = 20260728


@dataclass(frozen=True)
class Candidate:
    name: str
    setups: tuple[str, ...]
    horizon: int
    predicate: Callable[[pd.DataFrame], pd.Series]
    reverse: bool = False
    rationale: str = ""


def _signed_vwap(frame: pd.DataFrame) -> pd.Series:
    sign = np.where(frame["direction"].eq("call"), 1.0, -1.0)
    return pd.Series(sign, index=frame.index) * frame["distance_vwap_atr"]


def _initial_extreme(frame: pd.DataFrame) -> pd.Series:
    return (
        frame["selection_checkpoint_minute"].eq(30)
        & frame["selection_return_pct"].abs().ge(1.5)
        & frame["volume_ratio"].ge(1.25)
    )


def _high_volume(frame: pd.DataFrame) -> pd.Series:
    return (
        frame["selection_return_pct"].abs().ge(2.0)
        & frame["volume_ratio"].ge(1.5)
        & frame["bar_range_atr"].between(0.25, 2.5)
    )


def _confirmed_pullback(frame: pd.DataFrame) -> pd.Series:
    signed_vwap = _signed_vwap(frame)
    return (
        frame["selection_return_pct"].abs().ge(1.5)
        & frame["volume_ratio"].ge(1.25)
        & signed_vwap.between(0.0, 1.5)
        & frame["atr_pct"].between(0.25, 5.0)
    )


def _delayed_pullback(frame: pd.DataFrame) -> pd.Series:
    signed_vwap = _signed_vwap(frame)
    return (
        frame["selection_return_pct"].abs().ge(2.0)
        & frame["volume_ratio"].ge(1.0)
        & frame["minutes_from_open"].between(60, 240)
        & signed_vwap.between(0.0, 2.0)
    )


def _vwap_hold(frame: pd.DataFrame) -> pd.Series:
    signed_vwap = _signed_vwap(frame)
    return (
        frame["selection_return_pct"].abs().ge(1.5)
        & frame["volume_ratio"].ge(1.25)
        & signed_vwap.between(0.0, 1.0)
    )


def _opening_drive(frame: pd.DataFrame) -> pd.Series:
    return (
        frame["selection_return_pct"].abs().ge(1.5)
        & frame["volume_ratio"].ge(1.5)
        & frame["bar_range_atr"].between(0.5, 2.5)
    )


def _exhaustion(frame: pd.DataFrame) -> pd.Series:
    return (
        frame["selection_return_pct"].abs().ge(2.5)
        & frame["volume_ratio"].ge(1.25)
        & frame["bar_range_atr"].between(0.5, 3.0)
    )


CANDIDATES = (
    Candidate(
        "initial_mover_continuation_60m",
        ("mover_baseline",),
        12,
        _initial_extreme,
        rationale="First 09:45 watchlist, extreme return and abnormal volume.",
    ),
    Candidate(
        "initial_mover_reversal_30m",
        ("mover_baseline",),
        6,
        _initial_extreme,
        reverse=True,
        rationale="Short-horizon reversal after an extreme opening move.",
    ),
    Candidate(
        "high_volume_continuation_30m",
        ("mover_baseline",),
        6,
        _high_volume,
        rationale="Continuation only when return and participation are jointly large.",
    ),
    Candidate(
        "confirmed_pullback_60m",
        ("higher_low", "lower_high"),
        12,
        _confirmed_pullback,
        rationale="Trend-side higher-low/lower-high near VWAP with volume confirmation.",
    ),
    Candidate(
        "delayed_pullback_60m",
        ("higher_low", "lower_high"),
        12,
        _delayed_pullback,
        rationale="Avoid the noisy open and require a stronger established mover.",
    ),
    Candidate(
        "vwap_hold_30m",
        ("vwap_continuation",),
        6,
        _vwap_hold,
        rationale="Directional resumption from VWAP with abnormal volume.",
    ),
    Candidate(
        "opening_drive_30m",
        ("opening_drive",),
        6,
        _opening_drive,
        rationale="Opening momentum conditioned on volume and non-climactic bar range.",
    ),
    Candidate(
        "exhaustion_reversal_30m",
        ("exhaustion_reversal",),
        6,
        _exhaustion,
        rationale="Contrarian break only after an extreme, high-participation move.",
    ),
    Candidate(
        "initial_mover_continuation_1d",
        ("mover_baseline",),
        75,
        _initial_extreme,
        rationale="Test whether the first watchlist retains cross-sectional momentum.",
    ),
    Candidate(
        "initial_mover_reversal_1d",
        ("mover_baseline",),
        75,
        _initial_extreme,
        reverse=True,
        rationale="Test one-session reversal of the first extreme-mover watchlist.",
    ),
)


def hac_t_stat(values: pd.Series, lags: int = 12) -> float:
    array = pd.to_numeric(values, errors="coerce").dropna().to_numpy(dtype=float)
    if len(array) < 3:
        return float("nan")
    residuals = array - array.mean()
    n = len(array)
    variance = float(residuals @ residuals) / n
    for lag in range(1, min(lags, n - 1) + 1):
        covariance = float(residuals[lag:] @ residuals[:-lag]) / n
        variance += 2.0 * (1.0 - lag / (lags + 1.0)) * covariance
    if variance <= 0 or not np.isfinite(variance):
        return float("nan")
    return float(array.mean() / math.sqrt(variance / n))


def weekly_lcb(differences: pd.DataFrame) -> float:
    weekly = differences.assign(
        week=pd.to_datetime(differences["source_signal_time"]).dt.to_period("W")
    ).groupby("week")["paired_delta_pct"].mean().dropna()
    if len(weekly) < 10:
        return float("nan")
    values = weekly.to_numpy(dtype=float)
    rng = np.random.default_rng(SEED)
    means = np.empty(BOOTSTRAP_SAMPLES)
    for index in range(BOOTSTRAP_SAMPLES):
        means[index] = rng.choice(values, len(values), replace=True).mean()
    return float(np.quantile(means, 0.025))


def _candidate_samples(
    frame: pd.DataFrame,
    candidate: Candidate,
    direction: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, str]:
    column = f"return_{candidate.horizon}bar_pct"
    source = frame[
        frame["sample"].eq("setup")
        & frame["source_setup"].isin(candidate.setups)
        & frame["direction"].eq(direction)
    ].copy()
    source = source[candidate.predicate(source)]
    ids = source["source_event_id"]

    if candidate.reverse:
        actual = frame[
            frame["sample"].eq("direction_placebo")
            & frame["source_event_id"].isin(ids)
        ].copy()
        time_control = frame[
            frame["sample"].eq("time_placebo")
            & frame["source_event_id"].isin(ids)
        ].copy()
        time_control[column] = -time_control[column]
        direction_control = source.copy()
    else:
        actual = source
        time_control = frame[
            frame["sample"].eq("time_placebo")
            & frame["source_event_id"].isin(ids)
        ].copy()
        direction_control = frame[
            frame["sample"].eq("direction_placebo")
            & frame["source_event_id"].isin(ids)
        ].copy()
    return actual, time_control, direction_control, column


def evaluate(
    actual: pd.DataFrame,
    time_control: pd.DataFrame,
    direction_control: pd.DataFrame,
    column: str,
) -> dict:
    actual_values = actual[["source_event_id", "source_signal_time", column]].dropna()
    time_values = time_control[["source_event_id", column]].dropna()
    paired = actual_values.merge(
        time_values,
        on="source_event_id",
        how="inner",
        suffixes=("_actual", "_time"),
        validate="one_to_one",
    )
    paired["paired_delta_pct"] = paired[f"{column}_actual"] - paired[f"{column}_time"]
    direction_values = pd.to_numeric(direction_control[column], errors="coerce").dropna()
    daily = actual_values.assign(
        session=pd.to_datetime(actual_values["source_signal_time"]).dt.normalize()
    ).groupby("session")[column].mean().sort_index()
    return {
        "events": int(len(actual_values)),
        "sessions": int(len(daily)),
        "paired_events": int(len(paired)),
        "mean_return_pct": float(actual_values[column].mean()),
        "positive_rate": float((actual_values[column] > 0).mean()),
        "time_placebo_mean_pct": float(time_values[column].mean()),
        "paired_delta_vs_time_pct": float(paired["paired_delta_pct"].mean()),
        "paired_weekly_delta_lcb_95_pct": weekly_lcb(paired),
        "direction_placebo_mean_pct": float(direction_values.mean()),
        "delta_vs_direction_placebo_pct": float(
            actual_values[column].mean() - direction_values.mean()
        ),
        "daily_hac_t": hac_t_stat(daily),
    }


def passes(metrics: dict, period: str) -> bool:
    if period == "design_2023_2024":
        minimum_events = DESIGN_MIN_EVENTS
        minimum_sessions = DESIGN_MIN_SESSIONS
        minimum_hac = DESIGN_MIN_HAC_T
    elif period == "validation_2025":
        minimum_events = VALIDATION_MIN_EVENTS
        minimum_sessions = VALIDATION_MIN_SESSIONS
        minimum_hac = VALIDATION_MIN_HAC_T
    else:
        minimum_events = HOLDOUT_MIN_EVENTS
        minimum_sessions = HOLDOUT_MIN_SESSIONS
        minimum_hac = HOLDOUT_MIN_HAC_T
    return bool(
        metrics["events"] >= minimum_events
        and metrics["sessions"] >= minimum_sessions
        and metrics["paired_events"] >= minimum_events
        and metrics["mean_return_pct"] > 0
        and metrics["paired_delta_vs_time_pct"] > 0
        and metrics["paired_weekly_delta_lcb_95_pct"] > 0
        and metrics["delta_vs_direction_placebo_pct"] > 0
        and metrics["daily_hac_t"] >= minimum_hac
    )


def run() -> dict:
    study_summary = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))
    if study_summary.get("status") != "complete" or study_summary.get("failure_count"):
        raise RuntimeError("underlying study is incomplete; refusing challenger evaluation")

    frame = pd.read_parquet(INPUT)
    frame["timestamp"] = pd.to_datetime(frame["timestamp"])
    design = frame[frame["timestamp"] <= DESIGN_END]
    validation = frame[
        frame["timestamp"].gt(DESIGN_END)
        & frame["timestamp"].le(VALIDATION_END)
    ]
    holdout = frame[frame["timestamp"].gt(VALIDATION_END)]

    rows: list[dict] = []
    validated: list[tuple[Candidate, str]] = []
    for candidate in CANDIDATES:
        for direction in ("call", "put"):
            actual, time_control, direction_control, column = _candidate_samples(
                design, candidate, direction
            )
            design_metrics = evaluate(actual, time_control, direction_control, column)
            design_passed = passes(design_metrics, "design_2023_2024")
            rows.append(
                {
                    "candidate": candidate.name,
                    "direction": direction,
                    "horizon_bars": candidate.horizon,
                    "period": "design_2023_2024",
                    "passed": design_passed,
                    **design_metrics,
                }
            )
            if not design_passed:
                continue
            actual, time_control, direction_control, column = _candidate_samples(
                validation, candidate, direction
            )
            validation_metrics = evaluate(
                actual, time_control, direction_control, column
            )
            validation_passed = passes(validation_metrics, "validation_2025")
            rows.append(
                {
                    "candidate": candidate.name,
                    "direction": direction,
                    "horizon_bars": candidate.horizon,
                    "period": "validation_2025",
                    "passed": validation_passed,
                    **validation_metrics,
                }
            )
            if validation_passed:
                validated.append((candidate, direction))

    confirmed: list[tuple[Candidate, str]] = []
    for candidate, direction in validated:
        actual, time_control, direction_control, column = _candidate_samples(
            holdout, candidate, direction
        )
        metrics = evaluate(actual, time_control, direction_control, column)
        holdout_passed = passes(metrics, "locked_2026")
        rows.append(
            {
                "candidate": candidate.name,
                "direction": direction,
                "horizon_bars": candidate.horizon,
                "period": "locked_2026",
                "passed": holdout_passed,
                **metrics,
            }
        )
        if holdout_passed:
            confirmed.append((candidate, direction))

    report = pd.DataFrame(rows)
    report.to_csv(OUT / "challenger_evaluation.csv", index=False)
    protocol = {
        "status": "complete",
        "design_end": str(DESIGN_END),
        "validation_end": str(VALIDATION_END),
        "candidates": [
            {
                "name": item.name,
                "setups": list(item.setups),
                "horizon_bars": item.horizon,
                "reverse": item.reverse,
                "rationale": item.rationale,
            }
            for item in CANDIDATES
        ],
        "gates": {
            "design": {
                "minimum_events": DESIGN_MIN_EVENTS,
                "minimum_sessions": DESIGN_MIN_SESSIONS,
                "minimum_hac_t": DESIGN_MIN_HAC_T,
            },
            "validation": {
                "minimum_events": VALIDATION_MIN_EVENTS,
                "minimum_sessions": VALIDATION_MIN_SESSIONS,
                "minimum_hac_t": VALIDATION_MIN_HAC_T,
            },
            "holdout": {
                "minimum_events": HOLDOUT_MIN_EVENTS,
                "minimum_sessions": HOLDOUT_MIN_SESSIONS,
                "minimum_hac_t": HOLDOUT_MIN_HAC_T,
            },
            "all_periods_also_require": [
                "positive mean directional return",
                "positive paired delta versus time placebo",
                "positive 95% weekly bootstrap lower bound versus time placebo",
                "positive delta versus opposite-direction placebo",
            ],
        },
        "validated_candidates": [
            {"candidate": item.name, "direction": direction}
            for item, direction in validated
        ],
        "confirmed_candidates": [
            {"candidate": item.name, "direction": direction}
            for item, direction in confirmed
        ],
        "option_history_fetch_authorized": bool(confirmed),
    }
    (OUT / "challenger_summary.json").write_text(
        json.dumps(protocol, indent=2), encoding="utf-8"
    )
    print(report.to_string(index=False))
    print(json.dumps(protocol, indent=2))
    return protocol


if __name__ == "__main__":
    run()
