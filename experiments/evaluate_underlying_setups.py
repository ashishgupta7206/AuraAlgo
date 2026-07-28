"""Locked development/holdout evaluation for underlying setup candidates."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from kronos_dhan.config import CACHE_DIR

INPUT = CACHE_DIR / "option_mover" / "underlying_study" / "events.parquet"
OUT = CACHE_DIR / "option_mover" / "underlying_study"
PRIMARY = "return_12bar_pct"
DEVELOPMENT_END = pd.Timestamp("2025-12-31 23:59:59")
MIN_EVENTS = 200
MIN_SESSIONS = 100
MIN_HAC_T = 2.0
HOLDOUT_MIN_EVENTS = 50
HOLDOUT_MIN_HAC_T = 1.5
BOOTSTRAP_SAMPLES = 2_000
SEED = 20260728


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
    return (
        float(array.mean() / math.sqrt(variance / n))
        if variance > 0 and np.isfinite(variance)
        else float("nan")
    )


def daily_hac_t_stat(
    frame: pd.DataFrame,
    column: str = PRIMARY,
) -> tuple[float, int]:
    time_column = (
        "source_signal_time"
        if "source_signal_time" in frame.columns
        else "timestamp"
    )
    daily = (
        frame.assign(
            session=pd.to_datetime(frame[time_column]).dt.normalize()
        )
        .groupby("session")[column]
        .mean()
        .sort_index()
    )
    return hac_t_stat(daily), len(daily)


def weekly_block_lcb(
    setup: pd.DataFrame,
    placebo: pd.DataFrame,
    *,
    samples: int = BOOTSTRAP_SAMPLES,
) -> float:
    time_column = (
        "source_signal_time"
        if "source_signal_time" in setup.columns
        and "source_signal_time" in placebo.columns
        else "timestamp"
    )
    setup_weekly = setup.assign(
        week=pd.to_datetime(setup[time_column]).dt.to_period("W")
    ).groupby("week")[PRIMARY].mean()
    placebo_weekly = placebo.assign(
        week=pd.to_datetime(placebo[time_column]).dt.to_period("W")
    ).groupby("week")[PRIMARY].mean()
    joined = pd.concat(
        [setup_weekly.rename("setup"), placebo_weekly.rename("placebo")], axis=1
    ).dropna()
    if len(joined) < 10:
        return float("nan")
    differences = (joined["setup"] - joined["placebo"]).to_numpy(dtype=float)
    rng = np.random.default_rng(SEED)
    means = np.empty(samples)
    for index in range(samples):
        means[index] = rng.choice(differences, len(differences), replace=True).mean()
    return float(np.quantile(means, 0.025))


def evaluate_group(
    setup: pd.DataFrame,
    placebo: pd.DataFrame,
    direction_placebo: pd.DataFrame | None = None,
) -> dict:
    values = setup[PRIMARY].dropna()
    placebo_values = placebo[PRIMARY].dropna()
    direction_values = (
        direction_placebo[PRIMARY].dropna()
        if direction_placebo is not None
        else pd.Series(dtype=float)
    )
    yearly = setup.assign(
        year=pd.to_datetime(setup["timestamp"]).dt.year
    ).groupby("year")[PRIMARY].mean()
    daily_hac_t, sessions = daily_hac_t_stat(setup)
    return {
        "events": len(values),
        "sessions": sessions,
        "placebo_events": len(placebo_values),
        "mean_return_pct": float(values.mean()) if len(values) else np.nan,
        "median_return_pct": float(values.median()) if len(values) else np.nan,
        "positive_rate": float((values > 0).mean()) if len(values) else np.nan,
        "placebo_mean_pct": float(placebo_values.mean()) if len(placebo_values) else np.nan,
        "delta_vs_placebo_pct": (
            float(values.mean() - placebo_values.mean())
            if len(values) and len(placebo_values)
            else np.nan
        ),
        "daily_hac_t": daily_hac_t,
        "weekly_delta_lcb_95_pct": weekly_block_lcb(setup, placebo),
        "direction_placebo_mean_pct": (
            float(direction_values.mean()) if len(direction_values) else np.nan
        ),
        "delta_vs_direction_placebo_pct": (
            float(values.mean() - direction_values.mean())
            if len(values) and len(direction_values)
            else np.nan
        ),
        "weekly_direction_delta_lcb_95_pct": (
            weekly_block_lcb(setup, direction_placebo)
            if direction_placebo is not None
            else np.nan
        ),
        "positive_year_fraction": float((yearly > 0).mean()) if len(yearly) else np.nan,
        "year_means": {str(year): float(value) for year, value in yearly.items()},
    }


def run() -> dict:
    study_summary = json.loads(
        (OUT / "summary.json").read_text(encoding="utf-8")
    )
    if study_summary.get("status") != "complete":
        raise RuntimeError(
            "underlying study is incomplete; refusing statistical evaluation"
        )
    frame = pd.read_parquet(INPUT)
    frame["timestamp"] = pd.to_datetime(frame["timestamp"])
    development = frame[frame["timestamp"] <= DEVELOPMENT_END]
    holdout = frame[frame["timestamp"] > DEVELOPMENT_END]
    rows, selected = [], []
    setup_dev = development[development["sample"].eq("setup")]
    placebo_dev = development[development["sample"].eq("time_placebo")]
    direction_dev = development[development["sample"].eq("direction_placebo")]
    keys = setup_dev[["source_setup", "direction"]].drop_duplicates()
    for item in keys.itertuples(index=False):
        setup = setup_dev[
            setup_dev["source_setup"].eq(item.source_setup)
            & setup_dev["direction"].eq(item.direction)
        ]
        placebo = placebo_dev[
            placebo_dev["source_setup"].eq(item.source_setup)
            & placebo_dev["direction"].eq(item.direction)
        ]
        direction_control = direction_dev[
            direction_dev["source_setup"].eq(item.source_setup)
            & direction_dev["direction"].ne(item.direction)
        ]
        metrics = evaluate_group(setup, placebo, direction_control)
        passed = (
            metrics["events"] >= MIN_EVENTS
            and metrics["sessions"] >= MIN_SESSIONS
            and metrics["mean_return_pct"] > 0
            and metrics["delta_vs_placebo_pct"] > 0
            and metrics["daily_hac_t"] >= MIN_HAC_T
            and metrics["weekly_delta_lcb_95_pct"] > 0
            and metrics["delta_vs_direction_placebo_pct"] > 0
            and metrics["weekly_direction_delta_lcb_95_pct"] > 0
            and metrics["positive_year_fraction"] >= 2 / 3
        )
        row = {
            "setup": item.source_setup,
            "direction": item.direction,
            "period": "development",
            "passed": passed,
            **metrics,
        }
        rows.append(row)
        if passed:
            selected.append((item.source_setup, item.direction))

    confirmed = []
    for setup_name, direction in selected:
        actual = holdout[
            holdout["sample"].eq("setup")
            & holdout["source_setup"].eq(setup_name)
            & holdout["direction"].eq(direction)
        ]
        placebo = holdout[
            holdout["sample"].eq("time_placebo")
            & holdout["source_setup"].eq(setup_name)
            & holdout["direction"].eq(direction)
        ]
        direction_control = holdout[
            holdout["sample"].eq("direction_placebo")
            & holdout["source_setup"].eq(setup_name)
            & holdout["direction"].ne(direction)
        ]
        metrics = evaluate_group(actual, placebo, direction_control)
        passed = (
            metrics["events"] >= HOLDOUT_MIN_EVENTS
            and metrics["mean_return_pct"] > 0
            and metrics["delta_vs_placebo_pct"] > 0
            and metrics["daily_hac_t"] >= HOLDOUT_MIN_HAC_T
            and metrics["weekly_delta_lcb_95_pct"] > 0
            and metrics["delta_vs_direction_placebo_pct"] > 0
            and metrics["weekly_direction_delta_lcb_95_pct"] > 0
        )
        rows.append(
            {
                "setup": setup_name,
                "direction": direction,
                "period": "locked_2026",
                "passed": passed,
                **metrics,
            }
        )
        if passed:
            confirmed.append((setup_name, direction))
    report = pd.DataFrame(rows)
    report.to_csv(OUT / "locked_setup_evaluation.csv", index=False)
    result = {
        "status": "complete",
        "primary_metric": PRIMARY,
        "development_end": str(DEVELOPMENT_END),
        "minimum_events_per_setup_direction": MIN_EVENTS,
        "minimum_sessions_per_setup_direction": MIN_SESSIONS,
        "minimum_hac_t": MIN_HAC_T,
        "development_setup_directions": len(keys),
        "development_selected_setup_directions": [
            {"setup": setup, "direction": direction} for setup, direction in selected
        ],
        "selected_setup_directions": [
            {"setup": setup, "direction": direction}
            for setup, direction in confirmed
        ],
        "holdout_minimum_events": HOLDOUT_MIN_EVENTS,
        "holdout_minimum_hac_t": HOLDOUT_MIN_HAC_T,
        "option_history_fetch_authorized": bool(confirmed),
    }
    (OUT / "locked_setup_summary.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    print(report.to_string(index=False))
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    run()
