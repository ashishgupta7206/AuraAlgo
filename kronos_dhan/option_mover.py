"""Causal core for the intraday F&O mover option-buyer research strategy.

This module deliberately contains no broker/order methods.  It turns completed
underlying candles into candidates and simulates a *fixed* option contract from
the next one-minute open.  Keeping the core pure makes look-ahead and accidental
live execution easier to test.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import time
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from .option_history import HistoricalOptionBar

CHECKPOINTS = (time(9, 45), time(10, 45), time(11, 45), time(12, 45), time(13, 45))


@dataclass(frozen=True)
class SetupEvent:
    symbol: str
    timestamp: pd.Timestamp
    direction: str
    setup: str
    reference_price: float
    structure_stop: float
    rank_return_pct: float
    features: dict[str, float]
    eligible_from: pd.Timestamp | None = None


@dataclass(frozen=True)
class TargetDecision:
    target_r: int
    probability: float
    lower_probability: float
    conservative_ev_r: float


@dataclass(frozen=True)
class OptionTradeResult:
    entry_time: pd.Timestamp
    exit_time: pd.Timestamp
    strike: float
    option_type: str
    entry_price: float
    exit_price: float
    target_r: int
    net_r: float
    reason: str
    bars_held: int


def _validate_bars(
    frame: pd.DataFrame,
    *,
    copy: bool = True,
) -> pd.DataFrame:
    required = {"open", "high", "low", "close", "volume"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"missing OHLCV columns: {sorted(missing)}")
    if frame.index.is_monotonic_increasing:
        out = frame.copy() if copy else frame
    else:
        out = frame.sort_index()
    if out.index.has_duplicates:
        raise ValueError("candle timestamps must be unique")
    return out


def accumulated_mover_watchlists(
    bars_by_symbol: Mapping[str, pd.DataFrame],
    *,
    top_n: int = 5,
    checkpoints: Sequence[time] = CHECKPOINTS,
) -> dict[pd.Timestamp, tuple[str, ...]]:
    """Return the accumulated top/bottom mover universe at each checkpoint.

    Ranking is close-to-previous-session-close and only uses bars whose start
    time is strictly before the checkpoint (a 09:40 five-minute bar is the last
    completed candle at 09:45).  Earlier names are never removed.
    """
    if top_n < 1:
        raise ValueError("top_n must be positive")
    sessions: set[pd.Timestamp] = set()
    clean: dict[str, pd.DataFrame] = {}
    for symbol, frame in bars_by_symbol.items():
        clean[symbol] = _validate_bars(frame)
        sessions.update(pd.DatetimeIndex(frame.index).normalize())

    result: dict[pd.Timestamp, tuple[str, ...]] = {}
    accumulated: dict[pd.Timestamp, set[str]] = {}
    for session in sorted(sessions):
        previous_closes: dict[str, float] = {}
        for symbol, frame in clean.items():
            earlier = frame[frame.index.normalize() < session]
            if not earlier.empty:
                previous_closes[symbol] = float(earlier["close"].iloc[-1])
        if not previous_closes:
            continue
        day_acc = accumulated.setdefault(session, set())
        for checkpoint in checkpoints:
            decision_time = session + pd.Timedelta(
                hours=checkpoint.hour, minutes=checkpoint.minute
            )
            returns: list[tuple[str, float]] = []
            for symbol, frame in clean.items():
                prev = previous_closes.get(symbol)
                if not prev or prev <= 0:
                    continue
                eligible = frame[
                    (frame.index.normalize() == session) & (frame.index < decision_time)
                ]
                if eligible.empty:
                    continue
                ret = (float(eligible["close"].iloc[-1]) / prev - 1.0) * 100.0
                returns.append((symbol, ret))
            returns.sort(key=lambda item: (item[1], item[0]))
            selected = returns[:top_n] + returns[-top_n:]
            day_acc.update(symbol for symbol, _ in selected)
            result[decision_time] = tuple(sorted(day_acc))
    return result


def _atr(frame: pd.DataFrame, length: int = 14) -> float:
    prev = frame["close"].shift(1)
    tr = pd.concat(
        [
            frame["high"] - frame["low"],
            (frame["high"] - prev).abs(),
            (frame["low"] - prev).abs(),
        ],
        axis=1,
    ).max(axis=1)
    value = tr.rolling(length, min_periods=max(3, length // 3)).mean().iloc[-1]
    return float(value)


def detect_setup(
    symbol: str,
    history: pd.DataFrame,
    *,
    previous_close: float,
    rank_return_pct: float,
    pivot_wing: int = 2,
) -> SetupEvent | None:
    """Detect one setup using completed five-minute bars only."""
    frame = _validate_bars(history)
    if len(frame) < max(8, pivot_wing * 2 + 3) or previous_close <= 0:
        return None
    current = frame.iloc[-1]
    earlier = frame.iloc[:-1]
    typical = (frame["high"] + frame["low"] + frame["close"]) / 3.0
    cumulative_volume = frame["volume"].replace(0, np.nan).cumsum()
    vwap = float((typical * frame["volume"]).cumsum().iloc[-1] / cumulative_volume.iloc[-1])
    prior_vwap = float(
        (typical * frame["volume"]).cumsum().iloc[-2]
        / cumulative_volume.iloc[-2]
    )
    atr = _atr(frame)
    if not np.isfinite(atr) or atr <= 0:
        return None
    volume_mean = float(earlier["volume"].tail(20).mean())
    volume_ratio = (
        float(current["volume"]) / volume_mean if volume_mean > 0 else np.nan
    )

    # Confirmed pivots: with wing=2, only a pivot at least two completed bars
    # behind the current bar is eligible.
    lows, highs = [], []
    for i in range(pivot_wing, len(frame) - pivot_wing):
        window = frame.iloc[i - pivot_wing : i + pivot_wing + 1]
        if frame["low"].iloc[i] == window["low"].min():
            lows.append(float(frame["low"].iloc[i]))
        if frame["high"].iloc[i] == window["high"].max():
            highs.append(float(frame["high"].iloc[i]))

    direction = setup = None
    structure_stop = float("nan")
    if (
        len(lows) >= 2
        and lows[-1] > lows[-2]
        and float(current["close"]) > float(earlier["high"].iloc[-1])
        and float(current["close"]) >= vwap
    ):
        direction, setup, structure_stop = "call", "higher_low", lows[-1]
    elif (
        len(highs) >= 2
        and highs[-1] < highs[-2]
        and float(current["close"]) < float(earlier["low"].iloc[-1])
        and float(current["close"]) <= vwap
    ):
        direction, setup, structure_stop = "put", "lower_high", highs[-1]
    else:
        first_three = frame.iloc[:3]
        opening_high, opening_low = float(first_three["high"].max()), float(first_three["low"].min())
        prior = frame.iloc[-2]
        prior_breakout_history = frame.iloc[3:-2]
        had_up_breakout = bool(
            (prior_breakout_history["close"] > opening_high).any()
        )
        had_down_breakout = bool(
            (prior_breakout_history["close"] < opening_low).any()
        )
        minutes_from_open = (
            frame.index[-1].hour * 60
            + frame.index[-1].minute
            - (9 * 60 + 15)
        )
        if (
            had_up_breakout
            and opening_high - 0.50 * atr
            <= float(prior["low"])
            <= opening_high + 0.10 * atr
            and float(prior["close"]) >= opening_high
            and float(current["close"]) > max(opening_high, float(prior["high"]))
            and float(current["close"]) >= vwap
        ):
            direction, setup, structure_stop = "call", "opening_retest", float(prior["low"])
        elif (
            had_down_breakout
            and opening_low - 0.10 * atr
            <= float(prior["high"])
            <= opening_low + 0.50 * atr
            and float(prior["close"]) <= opening_low
            and float(current["close"]) < min(opening_low, float(prior["low"]))
            and float(current["close"]) <= vwap
        ):
            direction, setup, structure_stop = "put", "opening_retest", float(prior["high"])
        elif (
            rank_return_pct > 0
            and minutes_from_open <= 90
            and float(current["close"]) > opening_high + 0.10 * atr
            and float(current["close"]) > float(prior["high"])
            and float(current["close"]) > vwap
            and volume_ratio >= 1.20
        ):
            direction, setup, structure_stop = "call", "opening_drive", float(current["low"])
        elif (
            rank_return_pct < 0
            and minutes_from_open <= 90
            and float(current["close"]) < opening_low - 0.10 * atr
            and float(current["close"]) < float(prior["low"])
            and float(current["close"]) < vwap
            and volume_ratio >= 1.20
        ):
            direction, setup, structure_stop = "put", "opening_drive", float(current["high"])
        elif (
            rank_return_pct > 0
            and prior_vwap - 0.50 * atr
            <= float(prior["low"])
            <= prior_vwap + 0.25 * atr
            and float(prior["close"]) >= prior_vwap
            and float(current["close"]) > float(prior["high"])
            and float(current["close"]) > vwap
        ):
            direction, setup, structure_stop = "call", "vwap_continuation", float(prior["low"])
        elif (
            rank_return_pct < 0
            and prior_vwap - 0.25 * atr
            <= float(prior["high"])
            <= prior_vwap + 0.50 * atr
            and float(prior["close"]) <= prior_vwap
            and float(current["close"]) < float(prior["low"])
            and float(current["close"]) < vwap
        ):
            direction, setup, structure_stop = "put", "vwap_continuation", float(prior["high"])
        elif (
            float(prior["close"]) <= prior_vwap
            and float(current["close"]) > vwap
            and float(current["close"]) > float(prior["high"])
        ):
            direction, setup, structure_stop = "call", "vwap_reclaim", float(prior["low"])
        elif (
            float(prior["close"]) >= prior_vwap
            and float(current["close"]) < vwap
            and float(current["close"]) < float(prior["low"])
        ):
            direction, setup, structure_stop = "put", "vwap_reject", float(prior["high"])
        elif rank_return_pct > 0 and float(current["close"]) < vwap and float(current["close"]) < float(prior["low"]):
            direction, setup, structure_stop = "put", "exhaustion_reversal", float(prior["high"])
        elif rank_return_pct < 0 and float(current["close"]) > vwap and float(current["close"]) > float(prior["high"]):
            direction, setup, structure_stop = "call", "exhaustion_reversal", float(prior["low"])
    if direction is None:
        return None

    features = {
        "rank_return_pct": float(rank_return_pct),
        "distance_vwap_atr": (float(current["close"]) - vwap) / atr,
        "bar_range_atr": (float(current["high"]) - float(current["low"])) / atr,
        "volume_ratio": volume_ratio,
        "atr_pct": atr / float(current["close"]) * 100.0,
        "minutes_from_open": float(
            (frame.index[-1].hour * 60 + frame.index[-1].minute) - (9 * 60 + 15)
        ),
    }
    return SetupEvent(
        symbol=symbol,
        timestamp=pd.Timestamp(frame.index[-1]),
        direction=direction,
        setup=setup,
        reference_price=float(current["close"]),
        structure_stop=structure_stop,
        rank_return_pct=float(rank_return_pct),
        features=features,
    )


def detect_setups_session(
    symbol: str,
    session_frame: pd.DataFrame,
    *,
    previous_close: float,
    earliest_timestamp: pd.Timestamp,
    pivot_wing: int = 2,
    cooldown: pd.Timedelta = pd.Timedelta(hours=1),
) -> list[SetupEvent]:
    """Single-pass equivalent of repeatedly calling ``detect_setup``."""
    frame = _validate_bars(session_frame, copy=False)
    if len(frame) < 8 or previous_close <= 0:
        return []
    typical = (frame["high"] + frame["low"] + frame["close"]) / 3.0
    cumulative_volume = frame["volume"].replace(0, np.nan).cumsum()
    vwap = (typical * frame["volume"]).cumsum() / cumulative_volume
    previous = frame["close"].shift(1)
    true_range = pd.concat(
        [
            frame["high"] - frame["low"],
            (frame["high"] - previous).abs(),
            (frame["low"] - previous).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = true_range.rolling(
        14, min_periods=max(3, 14 // 3)
    ).mean()
    volume_mean = frame["volume"].shift(1).rolling(20, min_periods=1).mean()
    opening_high = float(frame["high"].iloc[:3].max())
    opening_low = float(frame["low"].iloc[:3].min())
    confirmed_lows: list[float] = []
    confirmed_highs: list[float] = []
    last_signal: pd.Timestamp | None = None
    events: list[SetupEvent] = []
    for i in range(len(frame)):
        center = i - pivot_wing
        if center >= pivot_wing:
            window = frame.iloc[
                center - pivot_wing : center + pivot_wing + 1
            ]
            if frame["low"].iloc[center] == window["low"].min():
                confirmed_lows.append(float(frame["low"].iloc[center]))
            if frame["high"].iloc[center] == window["high"].max():
                confirmed_highs.append(float(frame["high"].iloc[center]))
        timestamp = pd.Timestamp(frame.index[i])
        if i < 7 or timestamp < pd.Timestamp(earliest_timestamp):
            continue
        atr_value = float(atr.iloc[i])
        vwap_value = float(vwap.iloc[i])
        prior_vwap_value = float(vwap.iloc[i - 1])
        if not np.isfinite(atr_value) or atr_value <= 0 or not np.isfinite(vwap_value):
            continue
        current = frame.iloc[i]
        prior = frame.iloc[i - 1]
        rank_return = (
            float(current["close"]) / previous_close - 1.0
        ) * 100.0
        mean_volume = float(volume_mean.iloc[i])
        volume_ratio = (
            float(current["volume"]) / mean_volume
            if mean_volume > 0
            else np.nan
        )
        prior_breakout_history = frame.iloc[3 : i - 1]
        had_up_breakout = bool(
            (prior_breakout_history["close"] > opening_high).any()
        )
        had_down_breakout = bool(
            (prior_breakout_history["close"] < opening_low).any()
        )
        minutes_from_open = (
            timestamp.hour * 60
            + timestamp.minute
            - (9 * 60 + 15)
        )
        direction = setup = None
        structure_stop = float("nan")
        if (
            len(confirmed_lows) >= 2
            and confirmed_lows[-1] > confirmed_lows[-2]
            and float(current["close"]) > float(prior["high"])
            and float(current["close"]) >= vwap_value
        ):
            direction, setup, structure_stop = (
                "call", "higher_low", confirmed_lows[-1]
            )
        elif (
            len(confirmed_highs) >= 2
            and confirmed_highs[-1] < confirmed_highs[-2]
            and float(current["close"]) < float(prior["low"])
            and float(current["close"]) <= vwap_value
        ):
            direction, setup, structure_stop = (
                "put", "lower_high", confirmed_highs[-1]
            )
        elif (
            had_up_breakout
            and opening_high - 0.50 * atr_value
            <= float(prior["low"])
            <= opening_high + 0.10 * atr_value
            and float(prior["close"]) >= opening_high
            and float(current["close"])
            > max(opening_high, float(prior["high"]))
            and float(current["close"]) >= vwap_value
        ):
            direction, setup, structure_stop = (
                "call", "opening_retest", float(prior["low"])
            )
        elif (
            had_down_breakout
            and opening_low - 0.10 * atr_value
            <= float(prior["high"])
            <= opening_low + 0.50 * atr_value
            and float(prior["close"]) <= opening_low
            and float(current["close"])
            < min(opening_low, float(prior["low"]))
            and float(current["close"]) <= vwap_value
        ):
            direction, setup, structure_stop = (
                "put", "opening_retest", float(prior["high"])
            )
        elif (
            rank_return > 0
            and minutes_from_open <= 90
            and float(current["close"]) > opening_high + 0.10 * atr_value
            and float(current["close"]) > float(prior["high"])
            and float(current["close"]) > vwap_value
            and volume_ratio >= 1.20
        ):
            direction, setup, structure_stop = (
                "call", "opening_drive", float(current["low"])
            )
        elif (
            rank_return < 0
            and minutes_from_open <= 90
            and float(current["close"]) < opening_low - 0.10 * atr_value
            and float(current["close"]) < float(prior["low"])
            and float(current["close"]) < vwap_value
            and volume_ratio >= 1.20
        ):
            direction, setup, structure_stop = (
                "put", "opening_drive", float(current["high"])
            )
        elif (
            rank_return > 0
            and prior_vwap_value - 0.50 * atr_value
            <= float(prior["low"])
            <= prior_vwap_value + 0.25 * atr_value
            and float(prior["close"]) >= prior_vwap_value
            and float(current["close"]) > float(prior["high"])
            and float(current["close"]) > vwap_value
        ):
            direction, setup, structure_stop = (
                "call", "vwap_continuation", float(prior["low"])
            )
        elif (
            rank_return < 0
            and prior_vwap_value - 0.25 * atr_value
            <= float(prior["high"])
            <= prior_vwap_value + 0.50 * atr_value
            and float(prior["close"]) <= prior_vwap_value
            and float(current["close"]) < float(prior["low"])
            and float(current["close"]) < vwap_value
        ):
            direction, setup, structure_stop = (
                "put", "vwap_continuation", float(prior["high"])
            )
        elif (
            float(prior["close"]) <= prior_vwap_value
            and float(current["close"]) > vwap_value
            and float(current["close"]) > float(prior["high"])
        ):
            direction, setup, structure_stop = (
                "call", "vwap_reclaim", float(prior["low"])
            )
        elif (
            float(prior["close"]) >= prior_vwap_value
            and float(current["close"]) < vwap_value
            and float(current["close"]) < float(prior["low"])
        ):
            direction, setup, structure_stop = (
                "put", "vwap_reject", float(prior["high"])
            )
        elif (
            rank_return > 0
            and float(current["close"]) < vwap_value
            and float(current["close"]) < float(prior["low"])
        ):
            direction, setup, structure_stop = (
                "put", "exhaustion_reversal", float(prior["high"])
            )
        elif (
            rank_return < 0
            and float(current["close"]) > vwap_value
            and float(current["close"]) > float(prior["high"])
        ):
            direction, setup, structure_stop = (
                "call", "exhaustion_reversal", float(prior["low"])
            )
        if direction is None:
            continue
        if last_signal is not None and timestamp - last_signal < cooldown:
            continue
        event = SetupEvent(
            symbol=symbol,
            timestamp=timestamp,
            direction=direction,
            setup=setup,
            reference_price=float(current["close"]),
            structure_stop=structure_stop,
            rank_return_pct=rank_return,
            features={
                "rank_return_pct": rank_return,
                "distance_vwap_atr": (
                    float(current["close"]) - vwap_value
                ) / atr_value,
                "bar_range_atr": (
                    float(current["high"]) - float(current["low"])
                ) / atr_value,
                "volume_ratio": volume_ratio,
                "atr_pct": atr_value / float(current["close"]) * 100.0,
                "minutes_from_open": float(
                    minutes_from_open
                ),
            },
            eligible_from=pd.Timestamp(earliest_timestamp),
        )
        events.append(event)
        last_signal = timestamp
    return events


def build_setup_events(
    bars_by_symbol: Mapping[str, pd.DataFrame],
    *,
    top_n: int = 5,
) -> list[SetupEvent]:
    """Scan every completed five-minute decision after 09:45.

    A watchlist snapshot becomes effective at its checkpoint and remains in
    force until the end of that session. Only the history ending at the
    candidate timestamp is supplied to ``detect_setup``.
    """
    watchlists = accumulated_mover_watchlists(bars_by_symbol, top_n=top_n)
    checkpoint_items = sorted(watchlists.items())
    clean = {symbol: _validate_bars(frame) for symbol, frame in bars_by_symbol.items()}
    events: list[SetupEvent] = []
    seen: set[tuple[str, pd.Timestamp, str]] = set()
    last_signal: dict[tuple[str, pd.Timestamp], pd.Timestamp] = {}
    for symbol, frame in clean.items():
        for session, day in frame.groupby(frame.index.normalize()):
            prior = frame[frame.index.normalize() < session]
            if prior.empty:
                continue
            previous_close = float(prior["close"].iloc[-1])
            day = day[day.index.time >= time(9, 45)]
            for timestamp in day.index:
                applicable = [
                    names
                    for checkpoint, names in checkpoint_items
                    if checkpoint.normalize() == session and checkpoint <= timestamp
                ]
                if not applicable or symbol not in applicable[-1]:
                    continue
                history = frame[
                    (frame.index.normalize() == session) & (frame.index <= timestamp)
                ]
                rank_return = (float(history["close"].iloc[-1]) / previous_close - 1.0) * 100.0
                event = detect_setup(
                    symbol,
                    history,
                    previous_close=previous_close,
                    rank_return_pct=rank_return,
                )
                if event is None:
                    continue
                cooldown_key = (symbol, session)
                prior_signal = last_signal.get(cooldown_key)
                if prior_signal is not None and event.timestamp - prior_signal < pd.Timedelta(hours=1):
                    continue
                key = (symbol, event.timestamp, event.setup)
                if key not in seen:
                    events.append(event)
                    seen.add(key)
                    last_signal[cooldown_key] = event.timestamp
    return sorted(events, key=lambda event: (event.timestamp, event.symbol, event.setup))


def enforce_monotone_probabilities(probabilities: Mapping[int, float]) -> dict[int, float]:
    """Clip and enforce P(hit 1R) >= ... >= P(hit 4R)."""
    out: dict[int, float] = {}
    ceiling = 1.0
    for target in (1, 2, 3, 4):
        value = float(np.clip(probabilities.get(target, np.nan), 0.0, 1.0))
        if not np.isfinite(value):
            value = 0.0
        ceiling = min(ceiling, value)
        out[target] = ceiling
    return out


def select_adaptive_target(
    probabilities: Mapping[int, float],
    *,
    probability_lowers: Mapping[int, float] | None = None,
    costs_r: float,
    non_hit_r_lowers: Mapping[int, float] | None = None,
    min_ev_r: float = 0.10,
    min_probabilities: Mapping[int, float] | None = None,
) -> TargetDecision | None:
    """Select the target with maximum conservative EV after stressed costs."""
    if non_hit_r_lowers is None:
        return None
    floors = dict(min_probabilities or {1: 0.62, 2: 0.48, 3: 0.40, 4: 0.35})
    p = enforce_monotone_probabilities(probabilities)
    lower = enforce_monotone_probabilities(probability_lowers or probabilities)
    eligible: list[TargetDecision] = []
    for target in (1, 2, 3, 4):
        if p[target] < floors[target] or lower[target] < floors[target]:
            continue
        non_hit_r = float(non_hit_r_lowers.get(target, np.nan))
        if not np.isfinite(non_hit_r) or non_hit_r > 0:
            continue
        ev = (
            lower[target] * target
            + (1.0 - lower[target]) * non_hit_r
            - 1.5 * float(costs_r)
        )
        if ev >= min_ev_r:
            eligible.append(TargetDecision(target, p[target], lower[target], ev))
    if not eligible:
        return None
    best_ev = max(item.conservative_ev_r for item in eligible)
    close = [item for item in eligible if best_ev - item.conservative_ev_r <= 0.05]
    return min(close, key=lambda item: item.target_r)


def simulate_long_option(
    bars: Sequence[HistoricalOptionBar],
    *,
    target_r: int,
    underlying_bars: pd.DataFrame | None = None,
    structure_stop: float | None = None,
    direction: str,
    cost_rupees_per_unit: float = 0.0,
) -> OptionTradeResult | None:
    """Conservative long-option simulation on a fixed strike.

    Entry is the first bar's open. If stop and target coexist in a candle the
    stop wins. A 30-second result is intentionally impossible from one-minute
    OHLC data.
    """
    if target_r not in (1, 2, 3, 4) or direction not in ("call", "put"):
        raise ValueError("invalid target or direction")
    if not bars:
        return None
    ordered = sorted(bars, key=lambda bar: bar.timestamp)
    sessions = list(
        dict.fromkeys(
            pd.Timestamp(bar.timestamp).normalize()
            for bar in ordered
        )
    )
    allowed_sessions = set(sessions[:2])
    ordered = [
        bar
        for bar in ordered
        if pd.Timestamp(bar.timestamp).normalize() in allowed_sessions
    ]
    first = ordered[0]
    entry = float(first.open)
    if entry <= 0:
        return None
    initial_risk = entry * 0.30
    hard_stop = entry - initial_risk
    target = entry + target_r * initial_risk
    trailing_stop = hard_stop
    peak = entry
    exit_price, exit_time, reason = float(ordered[-1].close), ordered[-1].timestamp, "data_end"

    underlying = underlying_bars.sort_index() if underlying_bars is not None else None
    breach_times = pd.DatetimeIndex([])
    if structure_stop is not None and underlying is not None:
        breach_mask = (
            underlying["low"].astype(float).le(structure_stop)
            if direction == "call"
            else underlying["high"].astype(float).ge(structure_stop)
        )
        breach_times = pd.DatetimeIndex(
            underlying.index[breach_mask.to_numpy()]
        )
    previous_option_time: pd.Timestamp | None = None
    for i, bar in enumerate(ordered):
        invalid_time = None
        if len(breach_times):
            bar_time = pd.Timestamp(bar.timestamp)
            if previous_option_time is None:
                left = int(breach_times.searchsorted(bar_time, side="left"))
            else:
                left = int(
                    breach_times.searchsorted(
                        previous_option_time,
                        side="right",
                    )
                )
            right = int(
                breach_times.searchsorted(bar_time, side="right")
            )
            if left < right:
                invalid_time = pd.Timestamp(breach_times[left])

        # Conservative intrabar order: an already-active stop is checked before
        # a target. Gap fills use the worse open.
        if float(bar.low) <= trailing_stop:
            exit_price = min(float(bar.open), trailing_stop)
            exit_time, reason = bar.timestamp, "stop"
            break
        if invalid_time is not None:
            # A same-minute invalidation is only known at candle completion.
            # If it happened during a missing option minute, use the next
            # available option open after the breach.
            exit_price = (
                float(bar.close)
                if invalid_time == pd.Timestamp(bar.timestamp)
                else float(bar.open)
            )
            exit_time, reason = bar.timestamp, "structure_stop"
            break
        if float(bar.high) >= target:
            exit_price, exit_time, reason = target, bar.timestamp, "target"
            break

        peak = max(peak, float(bar.high))
        open_r = (peak - entry) / initial_risk
        if target_r == 1:
            if open_r >= 0.75:
                trailing_stop = max(trailing_stop, entry)
            if open_r >= 0.50:
                trailing_stop = max(trailing_stop, peak - 0.50 * initial_risk)
        else:
            if open_r >= 1.0:
                trailing_stop = max(trailing_stop, entry)
            if open_r >= 1.5:
                trailing_stop = max(trailing_stop, peak - 0.75 * initial_risk)

        is_second_session = (
            len(sessions) >= 2
            and pd.Timestamp(bar.timestamp).normalize() == sessions[1]
        )
        if is_second_session and pd.Timestamp(bar.timestamp).time() >= time(15, 15):
            exit_price, exit_time, reason = float(bar.close), bar.timestamp, "time_exit"
            break
        previous_option_time = pd.Timestamp(bar.timestamp)

    net_r = (exit_price - entry - float(cost_rupees_per_unit)) / initial_risk
    return OptionTradeResult(
        entry_time=first.timestamp,
        exit_time=exit_time,
        strike=float(first.strike),
        option_type=first.option_type,
        entry_price=entry,
        exit_price=float(exit_price),
        target_r=target_r,
        net_r=float(net_r),
        reason=reason,
        bars_held=ordered.index(next(bar for bar in ordered if bar.timestamp == exit_time)) + 1,
    )
