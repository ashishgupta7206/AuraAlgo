"""Cached Kronos scenario features for the option-mover strategy."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import CACHE_DIR
from .kronos_model import KronosForecaster

TRADING_MINUTES_PER_YEAR = 252 * 375


def implied_horizon_move_pct(iv_annual_pct: float, horizon_minutes: int) -> float:
    if iv_annual_pct <= 0 or horizon_minutes <= 0:
        return float("nan")
    return float(
        iv_annual_pct
        * np.sqrt(float(horizon_minutes) / TRADING_MINUTES_PER_YEAR)
    )


def volatility_edge_pct(
    predicted_rv_pct: float,
    iv_annual_pct: float,
    horizon_minutes: int,
) -> float:
    implied = implied_horizon_move_pct(iv_annual_pct, horizon_minutes)
    return float(predicted_rv_pct - implied)


def _context(frame: pd.DataFrame, cutoff: pd.Timestamp, bars: int) -> pd.DataFrame:
    out = frame.loc[frame.index <= cutoff].tail(bars).copy()
    if "amount" not in out and not out.empty:
        out["amount"] = out["close"] * out["volume"]
    return out


def _fingerprint(
    symbol: str,
    timestamp: pd.Timestamp,
    frames: dict[str, pd.DataFrame],
    horizons: dict[str, tuple[int, ...]],
    paths: int,
    model_name: str,
) -> str:
    digest = hashlib.sha256()
    digest.update(
        json.dumps(
            {
                "feature_schema": 3,
                "symbol": symbol,
                "timestamp": pd.Timestamp(timestamp).isoformat(),
                "horizons": horizons,
                "paths": paths,
                "model": model_name,
            },
            sort_keys=True,
            default=list,
        ).encode()
    )
    for timeframe in sorted(frames):
        frame = frames[timeframe]
        digest.update(pd.util.hash_pandas_object(frame, index=True).values.tobytes())
    return digest.hexdigest()


def kronos_scenario_features(
    forecaster: KronosForecaster,
    *,
    symbol: str,
    timestamp: pd.Timestamp,
    five_minute: pd.DataFrame,
    one_minute: pd.DataFrame,
    context_bars: int = 512,
    path_count: int = 10,
    horizons_5m: tuple[int, ...] = (3, 12, 75),
    horizons_1m: tuple[int, ...] = (5, 15, 30),
    cache_root: Path | None = None,
) -> dict[str, float]:
    """Forecast the longest horizon once per timeframe and retain path features.

    Five-minute ``timestamp`` is the bar start, so its information becomes
    available five minutes later. One-minute context is therefore capped at the
    1m candle starting four minutes after it.
    """
    if path_count < 2:
        raise ValueError("path_count must be at least two")
    decision = pd.Timestamp(timestamp) + pd.Timedelta(minutes=5)
    frames = {
        "5m": _context(five_minute, pd.Timestamp(timestamp), context_bars),
        "1m": _context(one_minute, decision - pd.Timedelta(minutes=1), context_bars),
    }
    horizons = {"5m": tuple(horizons_5m), "1m": tuple(horizons_1m)}
    if any(len(frame) < 60 for frame in frames.values()):
        return {}
    root = cache_root or (CACHE_DIR / "option_mover" / "kronos")
    key = _fingerprint(
        symbol,
        timestamp,
        frames,
        horizons,
        path_count,
        json.dumps(forecaster.cfg, sort_keys=True, default=str),
    )
    path = root / f"{key}.json"
    if path.exists():
        return {key: float(value) for key, value in json.loads(path.read_text()).items()}

    features: dict[str, float] = {}
    for timeframe, frame in frames.items():
        max_horizon = max(horizons[timeframe])
        distribution = forecaster.forecast_distribution(
            frame,
            timeframe,
            max_horizon,
            path_count=path_count,
        )
        if distribution is None:
            continue
        last = float(frame["close"].iloc[-1])
        for horizon in horizons[timeframe]:
            terminal = np.array(
                [
                    (float(path_forecast.pred["close"].iloc[horizon - 1]) / last - 1.0)
                    * 100.0
                    for path_forecast in distribution.paths
                ]
            )
            realized = []
            ranges = []
            for path_forecast in distribution.paths:
                prefix_frame = path_forecast.pred.iloc[:horizon]
                closes = np.r_[
                    last, prefix_frame["close"].to_numpy(dtype=float)
                ]
                realized.append(
                    np.sqrt(np.sum(np.diff(np.log(closes)) ** 2)) * 100.0
                    if np.all(closes > 0)
                    else np.nan
                )
                ranges.append(
                    (
                        float(prefix_frame["high"].max())
                        - float(prefix_frame["low"].min())
                    )
                    / last
                    * 100.0
                )
            realized = np.asarray(realized, dtype=float)
            ranges = np.asarray(ranges, dtype=float)
            prefix = f"kronos_{timeframe}_{horizon}"
            features[f"{prefix}_p_up_raw"] = float(np.mean(terminal > 0))
            features[f"{prefix}_q10_pct"] = float(np.quantile(terminal, 0.10))
            features[f"{prefix}_q50_pct"] = float(np.quantile(terminal, 0.50))
            features[f"{prefix}_q90_pct"] = float(np.quantile(terminal, 0.90))
            features[f"{prefix}_dispersion_pct"] = float(np.std(terminal, ddof=1))
            features[f"{prefix}_rv_q10_pct"] = float(np.nanquantile(realized, 0.10))
            features[f"{prefix}_rv_q50_pct"] = float(np.nanquantile(realized, 0.50))
            features[f"{prefix}_rv_q90_pct"] = float(np.nanquantile(realized, 0.90))
            features[f"{prefix}_range_q50_pct"] = float(np.nanquantile(ranges, 0.50))
    root.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(features, sort_keys=True), encoding="utf-8")
    return features
