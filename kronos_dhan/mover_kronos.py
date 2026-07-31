"""Causal candidate construction and diagnostics for Kronos-first movers.

This module contains no broker or option-order capability.  It turns the exact
point-in-time top/bottom mover selections into the *accumulated* candidate pool
that existed at every hourly checkpoint, builds strictly completed-candle
contexts, and provides common feature/attribution helpers for selected and
non-selected candidates.
"""

from __future__ import annotations

from datetime import time
import math
from typing import Iterable, Mapping

import numpy as np
import pandas as pd

from .option_mover import CHECKPOINTS

REGULAR_OPEN = time(9, 15)
REGULAR_CLOSE = time(15, 30)
CHECKPOINT_LABELS = tuple(value.strftime("%H:%M") for value in CHECKPOINTS)
MODEL_CONTEXT_BARS = 512
LONG_CONTEXT_1M_BARS = 6_000


def _checkpoint_timestamp(day: pd.Timestamp, checkpoint: str) -> pd.Timestamp:
    hour, minute = (int(value) for value in checkpoint.split(":"))
    return pd.Timestamp(day).normalize() + pd.Timedelta(hours=hour, minutes=minute)


def accumulated_candidate_checkpoints(selected: pd.DataFrame) -> pd.DataFrame:
    """One row for every name eligible at every checkpoint.

    A name's direction is frozen when it first enters that session's mover
    universe: gainers are bullish/call candidates and losers are bearish/put
    candidates.  Later checkpoints add names but never remove earlier names.
    The current-checkpoint rank/return are retained separately when the name is
    again in the contemporaneous top/bottom ten.
    """
    required = {"date", "checkpoint", "symbol", "side", "rank", "return_pct"}
    missing = required.difference(selected.columns)
    if missing:
        raise ValueError(f"selected mover table missing columns: {sorted(missing)}")
    if selected.empty:
        return pd.DataFrame()

    work = selected.copy()
    work["date"] = pd.to_datetime(work["date"]).dt.normalize()
    work["checkpoint"] = work["checkpoint"].astype(str)
    # NSE symbols are case-insensitive identifiers.  Normalizing them here
    # prevents a harmless input ordering/casing change from creating a second
    # candidate episode or a different cache key.
    work["symbol"] = work["symbol"].astype(str).str.strip().str.upper()
    if work["symbol"].eq("").any():
        raise ValueError("mover symbols must be non-empty")
    invalid_checkpoints = sorted(set(work["checkpoint"]).difference(CHECKPOINT_LABELS))
    if invalid_checkpoints:
        raise ValueError(f"unexpected checkpoints: {invalid_checkpoints}")
    invalid_sides = sorted(set(work["side"]).difference({"gainer", "loser"}))
    if invalid_sides:
        raise ValueError(f"unexpected mover sides: {invalid_sides}")
    duplicates = work.duplicated(["date", "checkpoint", "symbol"], keep=False)
    if duplicates.any():
        raise ValueError("a symbol appears more than once at one checkpoint")

    rows: list[dict] = []
    for day, session in work.groupby("date", sort=True):
        accumulated: dict[str, dict] = {}
        for checkpoint in CHECKPOINT_LABELS:
            current = session[session["checkpoint"].eq(checkpoint)].copy()
            if current.empty:
                continue
            current = current.sort_values(["side", "rank", "symbol"])
            current_by_symbol = {
                str(row.symbol): row for row in current.itertuples(index=False)
            }
            for row in current.itertuples(index=False):
                symbol = str(row.symbol)
                if symbol not in accumulated:
                    side = str(row.side)
                    accumulated[symbol] = {
                        "first_checkpoint": checkpoint,
                        "first_side": side,
                        "first_rank": int(row.rank),
                        "first_return_pct": float(row.return_pct),
                    }
            # This value must describe the completed candidate pool after every
            # name in the exact checkpoint cohort has been incorporated.  Do
            # not calculate it while rows are being added: that would give
            # different counts to candidates from the same decision.
            accumulated_count = len(accumulated)
            exact_current_count = len(current_by_symbol)
            decision_time = _checkpoint_timestamp(pd.Timestamp(day), checkpoint)
            day_label = pd.Timestamp(day).strftime("%Y-%m-%d")
            for symbol in sorted(accumulated):
                first = accumulated[symbol]
                current_row = current_by_symbol.get(symbol)
                desired_sign = 1 if first["first_side"] == "gainer" else -1
                episode_id = (
                    f"{day_label}|{symbol}|{first['first_checkpoint']}"
                )
                checkpoint_candidate_id = f"{day_label}|{checkpoint}|{symbol}"
                in_exact_current_ten = current_row is not None
                rows.append(
                    {
                        "date": pd.Timestamp(day),
                        "checkpoint": checkpoint,
                        "decision_time": decision_time,
                        # episode_id is stable for the name from first entry to
                        # the final checkpoint.  checkpoint_candidate_id is the
                        # unique decision/cache key.  candidate_key remains as
                        # a backwards-compatible alias for the latter.
                        "episode_id": episode_id,
                        "checkpoint_candidate_id": checkpoint_candidate_id,
                        "candidate_key": checkpoint_candidate_id,
                        "symbol": symbol,
                        **first,
                        "desired_direction": "call" if desired_sign > 0 else "put",
                        "desired_sign": desired_sign,
                        "in_accumulated_pool": True,
                        "in_exact_current_ten": in_exact_current_ten,
                        "candidate_cohort": (
                            "exact_current_ten"
                            if in_exact_current_ten
                            else "accumulated_carryforward"
                        ),
                        "new_this_checkpoint": (
                            first["first_checkpoint"] == checkpoint
                        ),
                        # Backwards-compatible name.  This means selected by
                        # the mechanical top/bottom screen, not selected by the
                        # downstream probability model.
                        "selected_this_checkpoint": in_exact_current_ten,
                        "current_side": (
                            str(current_row.side) if current_row is not None else None
                        ),
                        "current_rank": (
                            int(current_row.rank) if current_row is not None else np.nan
                        ),
                        "current_return_pct": (
                            float(current_row.return_pct)
                            if current_row is not None
                            else np.nan
                        ),
                        "exact_current_count": exact_current_count,
                        "accumulated_count": accumulated_count,
                    }
                )
    output = pd.DataFrame(rows)
    if output.empty:
        return output
    output = output.sort_values(
        ["decision_time", "symbol"], kind="stable"
    ).reset_index(drop=True)
    count_variation = output.groupby(
        ["date", "checkpoint"], sort=False
    )["accumulated_count"].nunique()
    if not count_variation.eq(1).all():
        raise AssertionError("accumulated_count varies within one checkpoint")
    if output["checkpoint_candidate_id"].duplicated().any():
        raise AssertionError("checkpoint candidate identifiers are not unique")
    return output


def clean_regular_bars(frame: pd.DataFrame) -> pd.DataFrame:
    """Normalize and validate regular-session OHLCV without resampling."""
    required = {"open", "high", "low", "close", "volume"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"bar frame missing columns: {sorted(missing)}")
    out = frame.copy()
    out.index = pd.DatetimeIndex(pd.to_datetime(out.index), name="time")
    out = out[~out.index.duplicated(keep="last")].sort_index()
    minutes = out.index.hour * 60 + out.index.minute
    lower = REGULAR_OPEN.hour * 60 + REGULAR_OPEN.minute
    upper = REGULAR_CLOSE.hour * 60 + REGULAR_CLOSE.minute
    out = out[(minutes >= lower) & (minutes < upper)]
    for column in required:
        out[column] = pd.to_numeric(out[column], errors="coerce")
    out = out.dropna(subset=["open", "high", "low", "close", "volume"])
    out = out[
        (out["open"] > 0)
        & (out["close"] > 0)
        & (out["low"] > 0)
        & (out["high"] >= out[["open", "close"]].max(axis=1))
        & (out["low"] <= out[["open", "close"]].min(axis=1))
        & (out["volume"] >= 0)
    ]
    return out


def completed_context(
    frame: pd.DataFrame,
    *,
    cutoff: pd.Timestamp,
    bars: int = MODEL_CONTEXT_BARS,
) -> pd.DataFrame:
    """Return at most ``bars`` observations known at ``cutoff``."""
    if bars < 1:
        raise ValueError("bars must be positive")
    out = clean_regular_bars(frame)
    out = out.loc[out.index <= pd.Timestamp(cutoff)].tail(int(bars)).copy()
    if "amount" not in out:
        out["amount"] = out["close"] * out["volume"]
    return out


def contexts_for_decision(
    one_minute: pd.DataFrame,
    five_minute: pd.DataFrame,
    decision_time: pd.Timestamp,
    *,
    bars: int = MODEL_CONTEXT_BARS,
    strict: bool = False,
) -> dict[str, pd.DataFrame]:
    """Build completed 1m and 5m contexts for one checkpoint decision.

    ``strict=True`` is the production/backtest gate: both timeframes must have
    exactly ``bars`` observations and end on their exact last completed candle.
    The default remains non-strict so callers can inspect warm-up failures and
    preserve the previous at-most-``bars`` behavior.
    """
    decision = pd.Timestamp(decision_time)
    contexts = {
        "1m": completed_context(
            one_minute,
            cutoff=decision - pd.Timedelta(minutes=1),
            bars=bars,
        ),
        "5m": completed_context(
            five_minute,
            cutoff=decision - pd.Timedelta(minutes=5),
            bars=bars,
        ),
    }
    if strict:
        diagnostics = context_diagnostics(
            contexts,
            decision_time=decision,
            required_bars=bars,
        )
        if not diagnostics["context_ready"]:
            failures = ", ".join(diagnostics["failure_reasons"])
            raise ValueError(f"incomplete Kronos context: {failures}")
    return contexts


def context_diagnostics(
    contexts: Mapping[str, pd.DataFrame],
    *,
    decision_time: pd.Timestamp,
    required_bars: int = MODEL_CONTEXT_BARS,
) -> dict[str, object]:
    """Audit the exact raw context gate without consulting future rows.

    A context is ready only when it contains exactly the model's requested
    number of rows and its final timestamp is the precise final completed bar:
    ``decision-1m`` for the 1-minute input and ``decision-5m`` for the 5-minute
    input.  The flat fields are suitable for persisting in a feature manifest.
    """
    if required_bars < 1:
        raise ValueError("required_bars must be positive")
    decision = pd.Timestamp(decision_time)
    specifications = {
        "1m": decision - pd.Timedelta(minutes=1),
        "5m": decision - pd.Timedelta(minutes=5),
    }
    result: dict[str, object] = {
        "required_bars": int(required_bars),
        "decision_time": decision,
    }
    failures: list[str] = []
    for timeframe, expected_cutoff in specifications.items():
        frame = contexts.get(timeframe)
        if frame is None:
            rows = 0
            actual_cutoff = pd.NaT
            unique_monotonic = False
        else:
            index = pd.DatetimeIndex(pd.to_datetime(frame.index))
            rows = len(index)
            actual_cutoff = index.max() if rows else pd.NaT
            unique_monotonic = bool(
                index.is_monotonic_increasing and not index.has_duplicates
            )
        exact_rows = rows == int(required_bars)
        exact_cutoff = bool(
            rows
            and pd.Timestamp(actual_cutoff) == pd.Timestamp(expected_cutoff)
        )
        ready = bool(exact_rows and exact_cutoff and unique_monotonic)
        result[f"context_{timeframe}_rows"] = int(rows)
        result[f"context_{timeframe}_expected_cutoff"] = expected_cutoff
        result[f"context_{timeframe}_actual_cutoff"] = actual_cutoff
        result[f"context_{timeframe}_exact_rows"] = exact_rows
        result[f"context_{timeframe}_exact_cutoff"] = exact_cutoff
        result[f"context_{timeframe}_unique_monotonic"] = unique_monotonic
        result[f"context_{timeframe}_ready"] = ready
        if not exact_rows:
            failures.append(
                f"{timeframe}_rows={rows},expected={int(required_bars)}"
            )
        if not exact_cutoff:
            cutoff_label = (
                "missing"
                if pd.isna(actual_cutoff)
                else pd.Timestamp(actual_cutoff).isoformat()
            )
            failures.append(
                f"{timeframe}_cutoff={cutoff_label},"
                f"expected={expected_cutoff.isoformat()}"
            )
        if not unique_monotonic:
            failures.append(f"{timeframe}_index_not_unique_monotonic")
    result["failure_reasons"] = tuple(failures)
    result["context_ready"] = not failures
    return result


def _return_pct(close: pd.Series, bars: int) -> float:
    if bars < 1 or len(close) <= bars:
        return float("nan")
    return float((close.iloc[-1] / close.iloc[-bars - 1] - 1.0) * 100.0)


def _rv_pct(close: pd.Series, bars: int) -> float:
    if bars < 2 or len(close) < bars:
        return float("nan")
    values = close.iloc[-bars:].to_numpy(dtype=float)
    if np.any(values <= 0):
        return float("nan")
    return float(np.sqrt(np.sum(np.diff(np.log(values)) ** 2)) * 100.0)


def _range_pct(frame: pd.DataFrame, bars: int) -> float:
    if bars < 1 or len(frame) < bars:
        return float("nan")
    window = frame.iloc[-bars:]
    reference = float(window["close"].iloc[-1])
    if reference <= 0:
        return float("nan")
    return float(
        (float(window["high"].max()) - float(window["low"].min()))
        / reference
        * 100.0
    )


def _efficiency(close: pd.Series, bars: int) -> float:
    if bars < 2 or len(close) < bars:
        return float("nan")
    values = close.iloc[-bars:].to_numpy(dtype=float)
    path = float(np.abs(np.diff(values)).sum())
    return float(abs(values[-1] - values[0]) / path) if path > 0 else 0.0


def _timeframe_history_features(
    frame: pd.DataFrame,
    *,
    prefix: str,
    windows: Iterable[int],
) -> dict[str, float]:
    result: dict[str, float] = {f"{prefix}_history_rows": float(len(frame))}
    if frame.empty:
        return result
    close = frame["close"].astype(float)
    for bars in windows:
        result[f"{prefix}_return_{bars}_pct"] = _return_pct(close, int(bars))
        result[f"{prefix}_rv_{bars}_pct"] = _rv_pct(close, int(bars))
        result[f"{prefix}_range_{bars}_pct"] = _range_pct(frame, int(bars))
        result[f"{prefix}_efficiency_{bars}"] = _efficiency(close, int(bars))
    prior_volume = frame["volume"].astype(float).iloc[:-1]
    current_volume = float(frame["volume"].iloc[-1])
    for bars in (20, 100, 375):
        history = prior_volume.tail(bars)
        mean = float(history.mean()) if len(history) else float("nan")
        std = float(history.std(ddof=1)) if len(history) > 1 else float("nan")
        result[f"{prefix}_volume_ratio_{bars}"] = (
            current_volume / mean if np.isfinite(mean) and mean > 0 else np.nan
        )
        result[f"{prefix}_volume_z_{bars}"] = (
            (current_volume - mean) / std
            if np.isfinite(std) and std > 0
            else np.nan
        )
    return result


def long_history_features(
    one_minute: pd.DataFrame,
    five_minute: pd.DataFrame,
    decision_time: pd.Timestamp,
) -> dict[str, float]:
    """Causal summaries extending beyond Kronos' 512-token raw context.

    The model receives its supported maximum of 512 raw bars per timeframe.
    These separate numeric features summarize up to 6,000 completed one-minute
    bars and 1,200 completed five-minute bars for the downstream calibrator.
    """
    decision = pd.Timestamp(decision_time)
    one = clean_regular_bars(one_minute)
    five = clean_regular_bars(five_minute)
    one = one.loc[one.index <= decision - pd.Timedelta(minutes=1)].tail(
        LONG_CONTEXT_1M_BARS
    )
    five = five.loc[five.index <= decision - pd.Timedelta(minutes=5)].tail(1_200)
    result = {
        **_timeframe_history_features(
            one,
            prefix="history_1m",
            windows=(5, 15, 30, 60, 375, 750, 1_500, 3_000, 6_000),
        ),
        **_timeframe_history_features(
            five,
            prefix="history_5m",
            windows=(3, 6, 12, 75, 150, 300, 512, 1_200),
        ),
    }
    session = one[one.index.normalize() == decision.normalize()]
    if len(session):
        typical = (
            session["high"].astype(float)
            + session["low"].astype(float)
            + session["close"].astype(float)
        ) / 3.0
        volume = session["volume"].astype(float)
        denominator = float(volume.sum())
        vwap = float((typical * volume).sum() / denominator) if denominator > 0 else np.nan
        last = float(session["close"].iloc[-1])
        result["history_session_vwap_distance_pct"] = (
            (last / vwap - 1.0) * 100.0 if np.isfinite(vwap) and vwap > 0 else np.nan
        )
        result["history_minutes_from_open"] = float(
            decision.hour * 60 + decision.minute - (9 * 60 + 15)
        )
    else:
        result["history_session_vwap_distance_pct"] = np.nan
        result["history_minutes_from_open"] = np.nan
    sessions = pd.DatetimeIndex(one.index.normalize().unique()).sort_values()
    if len(sessions) >= 2 and len(session):
        previous = one[one.index.normalize() == sessions[-2]]
        result["history_gap_pct"] = float(
            (float(session["open"].iloc[0]) / float(previous["close"].iloc[-1]) - 1.0)
            * 100.0
        )
    else:
        result["history_gap_pct"] = np.nan
    return result


def distribution_horizon_features(
    distribution,
    *,
    last_close: float,
    horizons: Iterable[int],
    prefix: str,
) -> dict[str, float]:
    """Summarize retained Kronos paths at several nested horizons."""
    if distribution is None or not distribution.paths or last_close <= 0:
        return {}
    features: dict[str, float] = {}
    for horizon in sorted(set(int(value) for value in horizons)):
        terminal, realized, ranges = [], [], []
        for forecast in distribution.paths:
            if len(forecast.pred) < horizon:
                continue
            predicted = forecast.pred.iloc[:horizon]
            terminal.append(
                (float(predicted["close"].iloc[-1]) / last_close - 1.0) * 100.0
            )
            closes = np.r_[last_close, predicted["close"].to_numpy(dtype=float)]
            realized.append(
                np.sqrt(np.sum(np.diff(np.log(closes)) ** 2)) * 100.0
                if np.all(closes > 0)
                else np.nan
            )
            ranges.append(
                (
                    float(predicted["high"].max())
                    - float(predicted["low"].min())
                )
                / last_close
                * 100.0
            )
        if not terminal:
            continue
        terminal_array = np.asarray(terminal, dtype=float)
        rv_array = np.asarray(realized, dtype=float)
        range_array = np.asarray(ranges, dtype=float)
        key = f"kronos_{prefix}_{horizon}"
        features[f"{key}_p_up_raw"] = float(np.mean(terminal_array > 0))
        features[f"{key}_q10_pct"] = float(np.nanquantile(terminal_array, 0.10))
        features[f"{key}_q50_pct"] = float(np.nanquantile(terminal_array, 0.50))
        features[f"{key}_q90_pct"] = float(np.nanquantile(terminal_array, 0.90))
        features[f"{key}_dispersion_pct"] = (
            float(np.nanstd(terminal_array, ddof=1))
            if len(terminal_array) > 1
            else 0.0
        )
        features[f"{key}_rv_q50_pct"] = float(np.nanquantile(rv_array, 0.50))
        features[f"{key}_range_q50_pct"] = float(
            np.nanquantile(range_array, 0.50)
        )
    return features


def directionalize_kronos_features(
    features: Mapping[str, float],
    desired_sign: int,
) -> dict[str, float]:
    """Express call/put forecasts in the candidate's desired direction."""
    if desired_sign not in (-1, 1):
        raise ValueError("desired_sign must be +1 for calls or -1 for puts")
    output = {str(key): float(value) for key, value in features.items()}
    p_keys = [key for key in output if key.endswith("_p_up_raw")]
    for p_key in p_keys:
        stem = p_key[: -len("_p_up_raw")]
        p_up = output[p_key]
        output[f"{stem}_p_desired_raw"] = (
            p_up if desired_sign > 0 else 1.0 - p_up
        )
        q10 = output.get(f"{stem}_q10_pct", np.nan)
        q50 = output.get(f"{stem}_q50_pct", np.nan)
        q90 = output.get(f"{stem}_q90_pct", np.nan)
        if desired_sign > 0:
            directional = (q10, q50, q90)
        else:
            directional = (-q90, -q50, -q10)
        output[f"{stem}_direction_q10_pct"] = float(directional[0])
        output[f"{stem}_direction_q50_pct"] = float(directional[1])
        output[f"{stem}_direction_q90_pct"] = float(directional[2])
    output["desired_sign"] = float(desired_sign)
    return output


def selection_attribution(
    candidates: pd.DataFrame,
    *,
    selected_column: str = "model_selected",
    realized_column: str = "realized_net_r",
    underlying_realized_column: str | None = None,
    raw_direction_column: str = "raw_direction_ok",
    probability_column: str = "p_direction",
    probability_floor_column: str = "p_direction_floor",
    ev_column: str = "conservative_ev_r",
    setup_column: str = "setup_available",
    option_data_column: str = "option_data_available",
) -> pd.DataFrame:
    """Explain selection, setup, and option-translation misses causally.

    The legacy ``winner_*`` fields still describe the best executable
    option/setup outcome.  When a direction-adjusted underlying outcome is
    supplied, separate ``underlying_winner_*`` fields show whether the stock
    selection was correct before setup timing and option translation.

    ``underlying_realized_column`` may be supplied explicitly.  Otherwise the
    first recognized canonical column is used, if present:
    ``realized_underlying_direction_pct``,
    ``underlying_directional_return_pct``, or
    ``realized_directional_return_pct``.
    """
    required = {
        "date",
        "checkpoint",
        "symbol",
        selected_column,
        realized_column,
        raw_direction_column,
        probability_column,
        probability_floor_column,
        ev_column,
        setup_column,
        option_data_column,
    }
    missing = required.difference(candidates.columns)
    if missing:
        raise ValueError(f"attribution frame missing columns: {sorted(missing)}")
    if underlying_realized_column is not None:
        if underlying_realized_column not in candidates.columns:
            raise ValueError(
                "attribution frame missing explicitly requested underlying "
                f"column: {underlying_realized_column}"
            )
    else:
        underlying_realized_column = next(
            (
                column
                for column in (
                    "realized_underlying_direction_pct",
                    "underlying_directional_return_pct",
                    "realized_directional_return_pct",
                )
                if column in candidates.columns
            ),
            None,
        )

    def as_bool(value) -> bool:
        if pd.isna(value):
            return False
        if isinstance(value, str):
            return value.strip().lower() in {"1", "true", "yes", "y"}
        return bool(value)

    def as_float(value) -> float:
        try:
            result = float(value)
        except (TypeError, ValueError):
            return float("nan")
        return result if np.isfinite(result) else float("nan")

    def miss_reason(winner: pd.Series | None) -> str:
        if winner is None:
            return "outcome_unavailable"
        if as_bool(winner[selected_column]):
            return "winner_selected"
        if not as_bool(winner[raw_direction_column]):
            return "raw_kronos_direction_gate"
        probability = as_float(winner[probability_column])
        floor = as_float(winner[probability_floor_column])
        if not np.isfinite(probability) or not np.isfinite(floor):
            return "calibrated_probability_unavailable"
        if probability < floor:
            return "calibrated_probability_gate"
        ev = as_float(winner[ev_column])
        if not np.isfinite(ev) or ev <= 0:
            return "conservative_ev_gate"
        if not as_bool(winner[setup_column]):
            return "setup_timing_gate"
        if not as_bool(winner[option_data_column]):
            return "option_data_or_liquidity_gate"
        return "cross_sectional_rank_cutoff"

    def best_row(
        group: pd.DataFrame,
        column: str,
        *,
        eligibility: pd.Series | None = None,
    ) -> pd.Series | None:
        values = pd.to_numeric(group[column], errors="coerce")
        mask = values.notna()
        if eligibility is not None:
            mask &= eligibility.reindex(group.index, fill_value=False)
        eligible = group.loc[mask].copy()
        if eligible.empty:
            return None
        eligible["_attribution_value"] = values.loc[eligible.index]
        return eligible.sort_values(
            ["_attribution_value", "symbol"],
            ascending=[False, True],
            kind="stable",
        ).iloc[0]

    rows: list[dict] = []
    for (day, checkpoint), group in candidates.groupby(
        ["date", "checkpoint"], sort=True
    ):
        group = group.copy()
        selected_mask = group[selected_column].map(as_bool)
        setup_mask = group[setup_column].map(as_bool)
        option_data_mask = group[option_data_column].map(as_bool)
        executable_mask = setup_mask & option_data_mask

        option_winner = best_row(
            group,
            realized_column,
            eligibility=executable_mask,
        )
        underlying_winner = (
            best_row(group, underlying_realized_column)
            if underlying_realized_column is not None
            else None
        )
        if option_winner is None and underlying_winner is None:
            continue

        option_winner_selected = (
            as_bool(option_winner[selected_column])
            if option_winner is not None
            else False
        )
        option_winner_r = (
            as_float(option_winner[realized_column])
            if option_winner is not None
            else np.nan
        )
        selected_executable = group.loc[
            selected_mask & executable_mask
        ].copy()
        selected_option_values = pd.to_numeric(
            selected_executable[realized_column], errors="coerce"
        ).dropna()
        best_selected = (
            float(selected_option_values.max())
            if len(selected_option_values)
            else np.nan
        )
        if not selected_mask.any():
            underperformance = "no_candidate_selected"
        elif option_winner is None:
            underperformance = "option_setup_outcome_unavailable"
        elif option_winner_selected:
            underperformance = "none_option_setup_winner_selected"
        elif not np.isfinite(best_selected):
            underperformance = "selected_option_outcome_unavailable"
        elif best_selected <= 0 < option_winner_r:
            underperformance = "selected_losses_missed_option_winner"
        else:
            underperformance = "selected_below_option_setup_winner"

        underlying_winner_selected = (
            as_bool(underlying_winner[selected_column])
            if underlying_winner is not None
            else False
        )
        underlying_winner_value = (
            as_float(underlying_winner[underlying_realized_column])
            if underlying_winner is not None
            and underlying_realized_column is not None
            else np.nan
        )
        selected_underlying_values = (
            pd.to_numeric(
                group.loc[selected_mask, underlying_realized_column],
                errors="coerce",
            ).dropna()
            if underlying_realized_column is not None
            else pd.Series(dtype=float)
        )
        best_selected_underlying = (
            float(selected_underlying_values.max())
            if len(selected_underlying_values)
            else np.nan
        )

        if underlying_winner is None:
            translation = "underlying_outcome_unavailable"
        elif not underlying_winner_selected:
            translation = "underlying_winner_not_selected"
        elif not as_bool(underlying_winner[setup_column]):
            translation = "setup_translation_failure"
        elif not as_bool(underlying_winner[option_data_column]):
            translation = "option_data_or_liquidity_translation_failure"
        else:
            translated_r = as_float(underlying_winner[realized_column])
            if not np.isfinite(translated_r):
                translation = "option_outcome_unavailable"
            elif underlying_winner_value > 0 and translated_r <= 0:
                translation = "underlying_to_option_payoff_failure"
            elif underlying_winner_value > 0 and translated_r > 0:
                translation = "underlying_and_option_aligned"
            else:
                translation = "no_positive_underlying_edge"

        option_symbol = (
            str(option_winner["symbol"]) if option_winner is not None else None
        )
        option_reason = miss_reason(option_winner)
        underlying_symbol = (
            str(underlying_winner["symbol"])
            if underlying_winner is not None
            else None
        )
        rows.append(
            {
                "date": pd.Timestamp(day).normalize(),
                "checkpoint": str(checkpoint),
                # Legacy aliases retain their meaning for existing reports.
                "winner_symbol": option_symbol,
                "winner_net_r": option_winner_r,
                "winner_selected": option_winner_selected,
                "miss_reason": option_reason,
                "selected_count": int(selected_mask.sum()),
                "best_selected_net_r": best_selected,
                "selection_regret_r": (
                    option_winner_r - best_selected
                    if np.isfinite(option_winner_r)
                    and np.isfinite(best_selected)
                    else option_winner_r
                ),
                "option_setup_winner_symbol": option_symbol,
                "option_setup_winner_net_r": option_winner_r,
                "option_setup_winner_selected": option_winner_selected,
                "option_setup_miss_reason": option_reason,
                "underlying_winner_symbol": underlying_symbol,
                "underlying_winner_directional_return": underlying_winner_value,
                "underlying_winner_selected": underlying_winner_selected,
                "underlying_miss_reason": miss_reason(underlying_winner),
                "best_selected_underlying_directional_return": (
                    best_selected_underlying
                ),
                "underlying_selection_regret": (
                    underlying_winner_value - best_selected_underlying
                    if np.isfinite(underlying_winner_value)
                    and np.isfinite(best_selected_underlying)
                    else underlying_winner_value
                ),
                "selected_underperformance_category": underperformance,
                "selected_translation_category": translation,
            }
        )
    return pd.DataFrame(rows)
