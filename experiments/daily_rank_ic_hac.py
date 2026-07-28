"""Re-evaluate the cached Kronos ranking study with overlap-aware t-statistics.

The weekly forecasts in ``daily_rank_ic_results.csv`` have forward returns up
to 60 trading days.  Ordinary IID t-statistics therefore overstate precision.
This script applies a Bartlett/Newey-West correction with ``horizon / 5 - 1``
lags, matching the overlap induced by weekly decision dates.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
INPUT = ROOT / "data_cache" / "daily_rank_ic_results.csv"
OUTPUT = ROOT / "data_cache" / "daily_rank_ic_hac.csv"
HORIZONS = (5, 10, 20, 40, 60)
TOP_K = 5
CNC_ROUND_TRIP_PCT = 0.30


def newey_west_t_stat(values, max_lags: int) -> float:
    """Return a t-statistic for the mean using Bartlett HAC weights."""
    array = np.asarray(values, dtype=float)
    array = array[np.isfinite(array)]
    if len(array) < 3:
        return float("nan")
    residuals = array - array.mean()
    sample_size = len(array)
    long_run_variance = float(residuals @ residuals) / sample_size
    for lag in range(1, min(int(max_lags), sample_size - 1) + 1):
        covariance = float(residuals[lag:] @ residuals[:-lag]) / sample_size
        weight = 1.0 - lag / (max_lags + 1.0)
        long_run_variance += 2.0 * weight * covariance
    if long_run_variance <= 0 or not math.isfinite(long_run_variance):
        return float("nan")
    return float(array.mean() / math.sqrt(long_run_variance / sample_size))


def evaluate(frame: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    for horizon in HORIZONS:
        outcome = f"real_{horizon}d"
        rank_ics: list[float] = []
        spreads: list[float] = []
        excess_returns: list[float] = []
        for _, group in frame.groupby("date", sort=True):
            group = group.dropna(subset=["pred_pct", outcome])
            if len(group) < 10:
                continue
            rank_ic = group["pred_pct"].corr(group[outcome], method="spearman")
            if pd.notna(rank_ic):
                rank_ics.append(float(rank_ic))
            ranked = group.sort_values("pred_pct")
            top = float(ranked.tail(TOP_K)[outcome].mean())
            bottom = float(ranked.head(TOP_K)[outcome].mean())
            spreads.append(top - bottom)
            excess_returns.append(top - float(group[outcome].mean()))

        overlap_lags = max(horizon // 5 - 1, 0)
        mean_excess = float(np.mean(excess_returns))
        net_period = mean_excess - CNC_ROUND_TRIP_PCT
        rows.append(
            {
                "horizon_days": horizon,
                "decisions": len(rank_ics),
                "overlap_lags": overlap_lags,
                "mean_rank_ic": float(np.mean(rank_ics)),
                "rank_ic_hac_t": newey_west_t_stat(rank_ics, overlap_lags),
                "mean_top_bottom_pct": float(np.mean(spreads)),
                "top_bottom_hac_t": newey_west_t_stat(spreads, overlap_lags),
                "mean_top_excess_pct": mean_excess,
                "top_excess_hac_t": newey_west_t_stat(
                    excess_returns, overlap_lags
                ),
                "net_per_period_pct": net_period,
                "simple_net_per_year_pct": net_period * 250.0 / horizon,
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    frame = pd.read_csv(INPUT)
    required = {"date", "symbol", "pred_pct"} | {
        f"real_{horizon}d" for horizon in HORIZONS
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"missing required columns: {missing}")
    result = evaluate(frame)
    result.to_csv(OUTPUT, index=False)
    print(result.to_string(index=False))
    print(f"\nsaved overlap-aware statistics -> {OUTPUT}")


if __name__ == "__main__":
    main()
