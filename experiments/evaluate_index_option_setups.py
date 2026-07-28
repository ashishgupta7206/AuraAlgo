"""Preregistered short-horizon NIFTY/BANKNIFTY underlying screen.

This is a no-order precursor to index option research.  Candidate rules and
gates are fixed before evaluation.  Design uses 2023-2024, validation uses
2025, and 2026 is evaluated only for candidates passing both earlier periods.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data_cache" / "index_option_research"
DESIGN_END = pd.Timestamp("2024-12-31 23:59:59")
VALIDATION_END = pd.Timestamp("2025-12-31 23:59:59")
BOOTSTRAP_SAMPLES = 2_000
SEED = 20260728


@dataclass(frozen=True)
class Rule:
    name: str
    entry_clock: str
    horizon_bars: int
    signal: str
    minimum_z: float = 0.0
    high_volatility_only: bool = False
    trend_alignment: bool = False


RULES = (
    Rule(
        "opening_momentum_high_rv_60m",
        "09:45",
        12,
        "opening_momentum",
        minimum_z=1.0,
        high_volatility_only=True,
    ),
    Rule(
        "opening_reversal_extreme_30m",
        "09:45",
        6,
        "opening_reversal",
        minimum_z=1.75,
    ),
    Rule(
        "gap_reversal_extreme_30m",
        "09:45",
        6,
        "gap_reversal",
        minimum_z=1.5,
    ),
    Rule(
        "gap_continuation_trend_60m",
        "09:45",
        12,
        "gap_continuation",
        minimum_z=1.0,
        trend_alignment=True,
    ),
    Rule(
        "first_hour_momentum_high_rv_60m",
        "10:15",
        12,
        "first_hour_momentum",
        minimum_z=1.0,
        high_volatility_only=True,
    ),
    Rule(
        "first_hour_reversal_extreme_30m",
        "10:15",
        6,
        "first_hour_reversal",
        minimum_z=1.75,
    ),
    Rule("ema_pullback_resume_60m", "hourly", 12, "ema_pullback"),
    Rule("ema_trend_resume_60m", "hourly", 12, "ema_trend"),
)


def _load(symbol: str) -> pd.DataFrame:
    frame = pd.read_parquet(DATA / f"{symbol}_5m.parquet").copy()
    frame.index = pd.DatetimeIndex(pd.to_datetime(frame.index), name="time")
    frame = frame[~frame.index.duplicated(keep="last")].sort_index()
    return frame


def _session_features(frame: pd.DataFrame) -> pd.DataFrame:
    groups = frame.groupby(frame.index.normalize())
    daily = groups.agg(
        day_open=("open", "first"),
        day_close=("close", "last"),
        day_high=("high", "max"),
        day_low=("low", "min"),
        bars=("close", "size"),
    )
    daily["prior_close"] = daily["day_close"].shift(1)
    daily["gap_pct"] = (daily["day_open"] / daily["prior_close"] - 1.0) * 100.0
    close_0940 = frame[frame.index.strftime("%H:%M") == "09:40"]["close"]
    close_1010 = frame[frame.index.strftime("%H:%M") == "10:10"]["close"]
    close_0940.index = close_0940.index.normalize()
    close_1010.index = close_1010.index.normalize()
    daily["opening_30m_pct"] = (
        close_0940.reindex(daily.index) / daily["day_open"] - 1.0
    ) * 100.0
    daily["first_hour_pct"] = (
        close_1010.reindex(daily.index) / daily["day_open"] - 1.0
    ) * 100.0
    daily["prior_5d_pct"] = (
        daily["day_close"].shift(1) / daily["day_close"].shift(6) - 1.0
    ) * 100.0
    daily_return = daily["day_close"].pct_change(fill_method=None)
    daily["rv20"] = daily_return.rolling(20, min_periods=20).std().shift(1)
    daily["rv60_median"] = daily["rv20"].rolling(60, min_periods=40).median().shift(1)
    for column in ("gap_pct", "opening_30m_pct", "first_hour_pct"):
        scale = daily[column].rolling(40, min_periods=30).std().shift(1)
        daily[f"{column}_z"] = daily[column] / scale.replace(0.0, np.nan)
    return daily


def _outcome(
    session: pd.DataFrame,
    entry_clock: str,
    horizon: int,
) -> tuple[pd.Timestamp, float, float] | None:
    entry_rows = session[session.index.strftime("%H:%M") == entry_clock]
    if entry_rows.empty:
        return None
    entry_time = entry_rows.index[0]
    position = session.index.get_loc(entry_time)
    exit_position = position + horizon - 1
    if exit_position >= len(session):
        return None
    entry_price = float(session.iloc[position]["open"])
    exit_price = float(session.iloc[exit_position]["close"])
    return entry_time, entry_price, (exit_price / entry_price - 1.0) * 100.0


def _fixed_time_events(
    symbol: str,
    frame: pd.DataFrame,
    daily: pd.DataFrame,
    rule: Rule,
) -> list[dict]:
    events: list[dict] = []
    for date, values in daily.iterrows():
        if values["bars"] < 70:
            continue
        if rule.signal.startswith("opening"):
            signal_value = float(values["opening_30m_pct"])
            z = float(values["opening_30m_pct_z"])
        elif rule.signal.startswith("first_hour"):
            signal_value = float(values["first_hour_pct"])
            z = float(values["first_hour_pct_z"])
        else:
            signal_value = float(values["gap_pct"])
            z = float(values["gap_pct_z"])
        if not np.isfinite(z) or abs(z) < rule.minimum_z or signal_value == 0:
            continue
        if (
            rule.high_volatility_only
            and not (
                np.isfinite(values["rv20"])
                and np.isfinite(values["rv60_median"])
                and values["rv20"] > values["rv60_median"]
            )
        ):
            continue
        if (
            rule.trend_alignment
            and (
                not np.isfinite(values["prior_5d_pct"])
                or np.sign(signal_value) != np.sign(values["prior_5d_pct"])
            )
        ):
            continue
        direction = int(np.sign(signal_value))
        if "reversal" in rule.signal:
            direction *= -1
        session = frame[frame.index.normalize() == date]
        result = _outcome(session, rule.entry_clock, rule.horizon_bars)
        if result is None:
            continue
        entry_time, entry_price, asset_return = result
        events.append(
            {
                "candidate": rule.name,
                "symbol": symbol,
                "signal_time": entry_time - pd.Timedelta(minutes=5),
                "entry_time": entry_time,
                "entry_price": entry_price,
                "direction": direction,
                "strength": abs(z),
                "asset_return_pct": asset_return,
                "return_pct": direction * asset_return,
            }
        )
    return events


def _hourly_ema_events(
    symbol: str,
    frame: pd.DataFrame,
    rule: Rule,
) -> list[dict]:
    events: list[dict] = []
    checkpoints = {"10:40", "11:40", "12:40", "13:40", "14:40"}
    for date, session in frame.groupby(frame.index.normalize()):
        if len(session) < 70:
            continue
        close = session["close"]
        ema = close.ewm(span=20, adjust=False).mean()
        prior_close = close.shift(1)
        true_range = pd.concat(
            [
                session["high"] - session["low"],
                (session["high"] - prior_close).abs(),
                (session["low"] - prior_close).abs(),
            ],
            axis=1,
        ).max(axis=1)
        atr = true_range.rolling(14, min_periods=14).mean()
        for index in range(20, len(session) - rule.horizon_bars):
            time = session.index[index]
            if time.strftime("%H:%M") not in checkpoints:
                continue
            current = session.iloc[index]
            prior = session.iloc[index - 1]
            slope = float(ema.iloc[index] - ema.iloc[index - 6])
            atr_value = float(atr.iloc[index])
            if not np.isfinite(atr_value) or atr_value <= 0 or slope == 0:
                continue
            direction = int(np.sign(slope))
            signed_distance = (
                direction * (float(current["close"]) - float(ema.iloc[index]))
                / atr_value
            )
            if rule.signal == "ema_pullback":
                touched = (
                    float(prior["low"]) <= float(ema.iloc[index - 1]) + 0.15 * atr_value
                    if direction > 0
                    else float(prior["high"]) >= float(ema.iloc[index - 1]) - 0.15 * atr_value
                )
                resumed = (
                    float(current["close"]) > float(prior["high"])
                    if direction > 0
                    else float(current["close"]) < float(prior["low"])
                )
                valid = touched and resumed and 0.0 <= signed_distance <= 1.0
            else:
                momentum = direction * (
                    float(current["close"]) - float(session.iloc[index - 3]["close"])
                )
                valid = 0.0 <= signed_distance <= 0.75 and momentum > 0
            if not valid:
                continue
            entry_position = index + 1
            exit_position = entry_position + rule.horizon_bars - 1
            if exit_position >= len(session):
                continue
            entry_price = float(session.iloc[entry_position]["open"])
            asset_return = (
                float(session.iloc[exit_position]["close"]) / entry_price - 1.0
            ) * 100.0
            events.append(
                {
                    "candidate": rule.name,
                    "symbol": symbol,
                    "signal_time": time,
                    "entry_time": session.index[entry_position],
                    "entry_price": entry_price,
                    "direction": direction,
                    "strength": abs(slope) / atr_value,
                    "asset_return_pct": asset_return,
                    "return_pct": direction * asset_return,
                }
            )
    return events


def build_events() -> pd.DataFrame:
    rows: list[dict] = []
    for symbol in ("NIFTY", "BANKNIFTY"):
        frame = _load(symbol)
        daily = _session_features(frame)
        for rule in RULES:
            if rule.entry_clock == "hourly":
                rows.extend(_hourly_ema_events(symbol, frame, rule))
            else:
                rows.extend(_fixed_time_events(symbol, frame, daily, rule))
    events = pd.DataFrame(rows)
    if events.empty:
        raise RuntimeError("no index candidate events were generated")
    events["entry_time"] = pd.to_datetime(events["entry_time"])
    events["signal_time"] = pd.to_datetime(events["signal_time"])
    # NIFTY and BANKNIFTY are highly correlated.  At simultaneous signals, keep
    # only the stronger standardized signal so the test does not double risk.
    events = (
        events.sort_values(
            ["candidate", "entry_time", "strength", "symbol"],
            ascending=[True, True, False, True],
        )
        .drop_duplicates(["candidate", "entry_time"], keep="first")
        .sort_values(["candidate", "entry_time"])
        .reset_index(drop=True)
    )
    # A deterministic five-event lag preserves the rule's direction frequency
    # and persistence while breaking its alignment with the current return.
    events["placebo_direction"] = events.groupby(
        ["candidate", "symbol"]
    )["direction"].shift(5)
    events["placebo_return_pct"] = (
        events["placebo_direction"] * events["asset_return_pct"]
    )
    events["paired_delta_pct"] = (
        events["return_pct"] - events["placebo_return_pct"]
    )
    return events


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


def weekly_lcb(frame: pd.DataFrame, column: str) -> float:
    weekly = frame.assign(
        week=frame["entry_time"].dt.to_period("W")
    ).groupby("week")[column].mean().dropna()
    if len(weekly) < 10:
        return float("nan")
    values = weekly.to_numpy(dtype=float)
    rng = np.random.default_rng(SEED)
    means = np.empty(BOOTSTRAP_SAMPLES)
    for index in range(BOOTSTRAP_SAMPLES):
        means[index] = rng.choice(values, len(values), replace=True).mean()
    return float(np.quantile(means, 0.025))


def evaluate(frame: pd.DataFrame) -> dict:
    valid = frame.dropna(subset=["return_pct", "paired_delta_pct"])
    daily = valid.assign(
        session=valid["entry_time"].dt.normalize()
    ).groupby("session")["return_pct"].mean().sort_index()
    return {
        "events": int(len(valid)),
        "sessions": int(len(daily)),
        "mean_return_pct": float(valid["return_pct"].mean()),
        "positive_rate": float(valid["return_pct"].gt(0).mean()),
        "return_weekly_lcb_95_pct": weekly_lcb(valid, "return_pct"),
        "mean_paired_delta_pct": float(valid["paired_delta_pct"].mean()),
        "paired_weekly_delta_lcb_95_pct": weekly_lcb(valid, "paired_delta_pct"),
        "daily_hac_t": hac_t_stat(daily),
        "nifty_events": int(valid["symbol"].eq("NIFTY").sum()),
        "banknifty_events": int(valid["symbol"].eq("BANKNIFTY").sum()),
    }


def passes(metrics: dict, period: str) -> bool:
    if period == "design_2023_2024":
        minimum_events, minimum_sessions, minimum_hac = 100, 75, 2.0
    elif period == "validation_2025":
        minimum_events, minimum_sessions, minimum_hac = 30, 30, 1.5
    else:
        minimum_events, minimum_sessions, minimum_hac = 30, 30, 1.5
    return bool(
        metrics["events"] >= minimum_events
        and metrics["sessions"] >= minimum_sessions
        and metrics["mean_return_pct"] > 0
        and metrics["return_weekly_lcb_95_pct"] > 0
        and metrics["mean_paired_delta_pct"] > 0
        and metrics["paired_weekly_delta_lcb_95_pct"] > 0
        and metrics["daily_hac_t"] >= minimum_hac
        and metrics["nifty_events"] > 0
        and metrics["banknifty_events"] > 0
    )


def run() -> dict:
    events = build_events()
    events.to_parquet(DATA / "index_setup_events.parquet", index=False)
    rows: list[dict] = []
    validated: list[str] = []
    for rule in RULES:
        candidate = events[events["candidate"].eq(rule.name)]
        design = candidate[candidate["entry_time"].le(DESIGN_END)]
        design_metrics = evaluate(design)
        design_passed = passes(design_metrics, "design_2023_2024")
        rows.append(
            {
                "candidate": rule.name,
                "period": "design_2023_2024",
                "passed": design_passed,
                **design_metrics,
            }
        )
        if not design_passed:
            continue
        validation = candidate[
            candidate["entry_time"].gt(DESIGN_END)
            & candidate["entry_time"].le(VALIDATION_END)
        ]
        validation_metrics = evaluate(validation)
        validation_passed = passes(validation_metrics, "validation_2025")
        rows.append(
            {
                "candidate": rule.name,
                "period": "validation_2025",
                "passed": validation_passed,
                **validation_metrics,
            }
        )
        if validation_passed:
            validated.append(rule.name)

    confirmed: list[str] = []
    for name in validated:
        holdout = events[
            events["candidate"].eq(name)
            & events["entry_time"].gt(VALIDATION_END)
        ]
        holdout_metrics = evaluate(holdout)
        holdout_passed = passes(holdout_metrics, "locked_2026")
        rows.append(
            {
                "candidate": name,
                "period": "locked_2026",
                "passed": holdout_passed,
                **holdout_metrics,
            }
        )
        if holdout_passed:
            confirmed.append(name)
    report = pd.DataFrame(rows)
    report.to_csv(DATA / "index_setup_evaluation.csv", index=False)
    summary = {
        "status": "complete",
        "rules": [
            {
                "name": rule.name,
                "entry_clock": rule.entry_clock,
                "horizon_bars": rule.horizon_bars,
                "signal": rule.signal,
                "minimum_z": rule.minimum_z,
                "high_volatility_only": rule.high_volatility_only,
                "trend_alignment": rule.trend_alignment,
            }
            for rule in RULES
        ],
        "validated_candidates": validated,
        "confirmed_candidates": confirmed,
        "option_history_fetch_authorized": bool(confirmed),
    }
    (DATA / "index_setup_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(report.to_string(index=False))
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    run()
