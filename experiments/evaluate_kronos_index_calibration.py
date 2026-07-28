"""Calibration and baseline comparison for cached NIFTY Kronos forecasts."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
INDEX = ROOT / "data_cache" / "index_option_research" / "NIFTY_5m.parquet"
INDEX_RESEARCH = ROOT / "data_cache" / "index_option_research"
OPTION_FEATURES = ROOT / "data_cache" / "options_long_premium" / "features.parquet"
TRADING_MINUTES_YEAR = 252 * 375
HORIZON_MINUTES = 60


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


def build_outcomes(paths: int) -> pd.DataFrame:
    forecasts = pd.read_parquet(
        INDEX_RESEARCH / f"kronos_5m_12_p{paths}.parquet"
    ).copy()
    forecasts["date"] = pd.to_datetime(forecasts["date"]).dt.normalize()
    option = pd.read_parquet(OPTION_FEATURES)[
        ["date", "har_rv_ann", "previous_rv_ann"]
    ].copy()
    option["date"] = pd.to_datetime(option["date"]).dt.normalize()
    bars = pd.read_parquet(INDEX).sort_index()
    bars.index = pd.DatetimeIndex(pd.to_datetime(bars.index), name="time")
    rows = []
    for forecast in forecasts.itertuples(index=False):
        day = pd.Timestamp(forecast.date).normalize()
        session = bars[bars.index.normalize() == day]
        context = session[session.index.strftime("%H:%M") == "10:10"]
        future = session[
            (session.index >= day + pd.Timedelta(hours=10, minutes=15))
            & (session.index <= day + pd.Timedelta(hours=11, minutes=10))
        ]
        if context.empty or len(future) != 12:
            continue
        start = float(context.iloc[-1]["close"])
        closes = np.r_[start, future["close"].to_numpy(dtype=float)]
        actual_return = (closes[-1] / start - 1.0) * 100.0
        actual_rv = np.sqrt(np.sum(np.diff(np.log(closes)) ** 2)) * 100.0
        actual_range = (
            float(future["high"].max()) - float(future["low"].min())
        ) / start * 100.0
        rows.append(
            {
                "date": day,
                "actual_terminal_pct": actual_return,
                "actual_rv_pct": actual_rv,
                "actual_range_pct": actual_range,
                "kronos_terminal_pct": float(forecast.terminal_q50_pct),
                "kronos_rv_pct": float(forecast.rv_q50_pct),
                "kronos_range_pct": float(forecast.range_q50_pct),
            }
        )
    outcomes = pd.DataFrame(rows)
    outcomes = outcomes.merge(option, on="date", how="left", validate="one_to_one")
    scale = math.sqrt(HORIZON_MINUTES / TRADING_MINUTES_YEAR)
    outcomes["har_rv_pct"] = outcomes["har_rv_ann"] * scale
    outcomes["previous_rv_pct"] = outcomes["previous_rv_ann"] * scale
    return outcomes.sort_values("date").reset_index(drop=True)


def metrics(frame: pd.DataFrame) -> dict:
    work = frame.dropna(
        subset=[
            "actual_terminal_pct",
            "actual_rv_pct",
            "kronos_terminal_pct",
            "kronos_rv_pct",
            "har_rv_pct",
            "previous_rv_pct",
        ]
    )
    kronos_rv_error = work["kronos_rv_pct"] - work["actual_rv_pct"]
    har_rv_error = work["har_rv_pct"] - work["actual_rv_pct"]
    previous_rv_error = work["previous_rv_pct"] - work["actual_rv_pct"]
    kronos_squared = kronos_rv_error**2
    har_squared = har_rv_error**2
    previous_squared = previous_rv_error**2
    return {
        "sessions": int(len(work)),
        "direction_accuracy": float(
            (
                np.sign(work["kronos_terminal_pct"])
                == np.sign(work["actual_terminal_pct"])
            ).mean()
        ),
        "terminal_correlation": float(
            work["kronos_terminal_pct"].corr(work["actual_terminal_pct"])
        ),
        "terminal_mae_pct": float(
            (work["kronos_terminal_pct"] - work["actual_terminal_pct"]).abs().mean()
        ),
        "zero_forecast_terminal_mae_pct": float(
            work["actual_terminal_pct"].abs().mean()
        ),
        "kronos_rv_mae_pct": float(kronos_rv_error.abs().mean()),
        "har_rv_mae_pct": float(har_rv_error.abs().mean()),
        "previous_rv_mae_pct": float(previous_rv_error.abs().mean()),
        "kronos_rv_correlation": float(
            work["kronos_rv_pct"].corr(work["actual_rv_pct"])
        ),
        "har_rv_correlation": float(
            work["har_rv_pct"].corr(work["actual_rv_pct"])
        ),
        "kronos_minus_har_squared_error_mean": float(
            (kronos_squared - har_squared).mean()
        ),
        "kronos_minus_har_squared_error_hac_t": hac_t_stat(
            kronos_squared - har_squared
        ),
        "kronos_minus_previous_squared_error_mean": float(
            (kronos_squared - previous_squared).mean()
        ),
        "kronos_minus_previous_squared_error_hac_t": hac_t_stat(
            kronos_squared - previous_squared
        ),
        "kronos_range_mae_pct": float(
            (work["kronos_range_pct"] - work["actual_range_pct"]).abs().mean()
        ),
        "kronos_range_correlation": float(
            work["kronos_range_pct"].corr(work["actual_range_pct"])
        ),
    }


def run(paths: int) -> dict:
    outcomes = build_outcomes(paths)
    rows = []
    periods = {"all": outcomes}
    periods.update(
        {
            str(year): outcomes[outcomes["date"].dt.year.eq(year)]
            for year in sorted(outcomes["date"].dt.year.unique())
        }
    )
    for period, frame in periods.items():
        rows.append({"period": period, **metrics(frame)})
    report = pd.DataFrame(rows)
    report.to_csv(
        INDEX_RESEARCH / f"kronos_5m_12_p{paths}_calibration.csv",
        index=False,
    )
    result = {
        "status": "complete",
        "paths": paths,
        "horizon_minutes": HORIZON_MINUTES,
        "sessions": int(len(outcomes)),
        "metrics": report.to_dict(orient="records"),
        "interpretation": (
            "Negative squared-error differences favor Kronos; positive values "
            "favor the causal baseline."
        ),
    }
    (
        INDEX_RESEARCH / f"kronos_5m_12_p{paths}_calibration.json"
    ).write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(report.to_string(index=False))
    print(json.dumps(result, indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--paths", type=int, default=2)
    args = parser.parse_args()
    run(args.paths)


if __name__ == "__main__":
    main()
