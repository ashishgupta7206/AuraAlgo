"""Causal underlying-only screening before expensive option-history requests."""

from __future__ import annotations

from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd

from .option_mover import SetupEvent, detect_setups_session
from .mover_universe import causal_open_scale


def _session_slice(frame: pd.DataFrame, session: pd.Timestamp) -> pd.DataFrame:
    start = int(frame.index.searchsorted(session, side="left"))
    end = int(
        frame.index.searchsorted(session + pd.Timedelta(days=1), side="left")
    )
    return frame.iloc[start:end]


def _two_session_future(
    frame: pd.DataFrame,
    start_position: int,
    *,
    max_bars: int,
) -> pd.DataFrame:
    """Cap a trade to its entry session and the immediately following session."""
    eligible = frame.iloc[start_position:]
    if eligible.empty:
        return eligible
    sessions = pd.DatetimeIndex(eligible.index.normalize().unique()).sort_values()
    allowed = sessions[:2]
    return eligible[eligible.index.normalize().isin(allowed)].head(max_bars)


def align_official_cash_reference(
    frame: pd.DataFrame,
    cash_reference: pd.DataFrame,
) -> pd.DataFrame:
    """Put official previous closes onto an adjusted intraday price scale.

    Dhan's historical intraday series can be retrospectively adjusted for
    corporate actions while the NSE bhavcopy is contemporaneous.  The session
    open is already known by every screening checkpoint, so the causal scale is
    the first intraday open divided by the official session open.
    """
    required = {"date", "open", "prev_close"}
    missing = required.difference(cash_reference.columns)
    if missing:
        raise ValueError(
            f"cash reference missing columns: {sorted(missing)}"
        )
    data = frame if frame.index.is_monotonic_increasing else frame.sort_index()
    session = pd.DatetimeIndex(pd.to_datetime(data.index)).normalize()
    intraday_open = (
        pd.Series(
            pd.to_numeric(data["open"], errors="coerce").to_numpy(),
            index=session,
        )
        .groupby(level=0)
        .first()
    )
    cash = cash_reference.loc[:, ["date", "open", "prev_close"]].copy()
    cash["date"] = pd.to_datetime(cash["date"]).dt.normalize()
    if cash["date"].duplicated().any():
        raise ValueError("cash-reference sessions must be unique")
    cash = cash.set_index("date").reindex(intraday_open.index)
    official_open = pd.to_numeric(cash["open"], errors="coerce")
    previous_close = pd.to_numeric(cash["prev_close"], errors="coerce")
    raw_scale, scale = causal_open_scale(
        intraday_open,
        official_open,
    )
    scale = scale.where(previous_close.gt(0))
    aligned = pd.DataFrame(
        {
            "official_previous_close": previous_close,
            "official_open": official_open,
            "intraday_open": intraday_open,
            "raw_open_scale": raw_scale,
            "corporate_action_scale": scale,
            "previous_close": previous_close * scale,
        },
        index=intraday_open.index,
    )
    aligned.index.name = "date"
    aligned["previous_close_source"] = (
        "official_previous_close_scaled_by_known_open"
    )
    return aligned


def selected_symbol_sessions(selected: pd.DataFrame) -> pd.DataFrame:
    """One earliest-selection record for each accumulated symbol-session."""
    ordered = selected.copy()
    ordered["date"] = pd.to_datetime(ordered["date"]).dt.normalize()
    ordered = ordered.sort_values(["date", "symbol", "checkpoint"])
    first = ordered.groupby(["date", "symbol"], as_index=False).first()
    return first.rename(
        columns={
            "side": "first_side",
            "rank": "first_rank",
        }
    )


def generate_setup_events_for_frame(
    symbol: str,
    frame: pd.DataFrame,
    selections: pd.DataFrame,
    *,
    cooldown: pd.Timedelta = pd.Timedelta(hours=1),
    previous_close_by_session: pd.Series | None = None,
) -> list[SetupEvent]:
    data = frame if frame.index.is_monotonic_increasing else frame.sort_index()
    events: list[SetupEvent] = []
    if previous_close_by_session is None:
        daily_last = data.groupby(data.index.normalize())["close"].last()
        previous = daily_last.shift(1)
    else:
        previous = pd.to_numeric(
            pd.Series(previous_close_by_session), errors="coerce"
        )
        previous.index = pd.DatetimeIndex(
            pd.to_datetime(previous.index)
        ).normalize()
        if previous.index.has_duplicates:
            raise ValueError("previous-close sessions must be unique")
    for selection in selections.itertuples(index=False):
        session = pd.Timestamp(selection.date).normalize()
        if session not in previous.index or not np.isfinite(previous.loc[session]):
            continue
        checkpoint = pd.Timestamp(f"{session.date()} {selection.first_checkpoint}")
        session_frame = _session_slice(data, session)
        detected = detect_setups_session(
            symbol,
            session_frame,
            previous_close=float(previous.loc[session]),
            earliest_timestamp=checkpoint,
            cooldown=cooldown,
        )
        selection_features = {
            "selection_side": (
                1.0 if selection.first_side == "gainer" else -1.0
            ),
            "selection_rank": float(selection.first_rank),
            "selection_return_pct": float(selection.return_pct),
            "selection_checkpoint_minute": float(
                checkpoint.hour * 60
                + checkpoint.minute
                - (9 * 60 + 15)
            ),
            "selection_accumulated_count": float(
                getattr(selection, "accumulated_count", np.nan)
            ),
        }
        events.extend(
            replace(
                event,
                features={**event.features, **selection_features},
            )
            for event in detected
        )
    return events


def mover_baseline_event(
    symbol: str,
    frame: pd.DataFrame,
    selection,
) -> SetupEvent | None:
    """Direct cross-sectional continuation at the first eligible checkpoint."""
    session = pd.Timestamp(selection.date).normalize()
    checkpoint = pd.Timestamp(f"{session.date()} {selection.first_checkpoint}")
    signal_time = checkpoint - pd.Timedelta(minutes=5)
    if signal_time not in frame.index:
        return None
    day = _session_slice(frame, session)
    day = day[day.index <= signal_time]
    if len(day) < 3:
        return None
    row = day.loc[signal_time]
    ranges = (day["high"] - day["low"]).tail(14)
    atr = float(ranges.mean())
    direction = "call" if selection.first_side == "gainer" else "put"
    structure = float(row["low"]) if direction == "call" else float(row["high"])
    return SetupEvent(
        symbol=symbol,
        timestamp=signal_time,
        direction=direction,
        setup="mover_baseline",
        reference_price=float(row["close"]),
        structure_stop=structure,
        rank_return_pct=float(selection.return_pct),
        features={
            "rank_return_pct": float(selection.return_pct),
            "distance_vwap_atr": np.nan,
            "bar_range_atr": (
                (float(row["high"]) - float(row["low"])) / atr if atr > 0 else np.nan
            ),
            "volume_ratio": (
                float(row["volume"]) / float(day["volume"].iloc[:-1].tail(20).mean())
                if len(day) > 1 and float(day["volume"].iloc[:-1].tail(20).mean()) > 0
                else np.nan
            ),
            "atr_pct": atr / float(row["close"]) * 100.0 if atr > 0 else np.nan,
            "minutes_from_open": float(
                signal_time.hour * 60 + signal_time.minute - (9 * 60 + 15)
            ),
            "selection_side": (
                1.0 if selection.first_side == "gainer" else -1.0
            ),
            "selection_rank": float(selection.first_rank),
            "selection_return_pct": float(selection.return_pct),
            "selection_checkpoint_minute": float(
                checkpoint.hour * 60
                + checkpoint.minute
                - (9 * 60 + 15)
            ),
            "selection_accumulated_count": float(
                getattr(selection, "accumulated_count", np.nan)
            ),
        },
        eligible_from=checkpoint,
    )


def event_outcome(
    event: SetupEvent,
    frame: pd.DataFrame,
    *,
    horizons: tuple[int, ...] = (1, 3, 6, 12, 75, 150),
    include_trade_variants: bool = True,
) -> dict | None:
    """Next-five-minute-open outcome with no partial signal candle."""
    data = (
        frame
        if frame.index.is_monotonic_increasing
        else frame.sort_index()
    )
    entry_at = event.timestamp + pd.Timedelta(minutes=5)
    position = int(data.index.searchsorted(entry_at, side="left"))
    future = _two_session_future(
        data,
        position,
        max_bars=max(horizons),
    )
    if future.empty:
        return None
    entry = float(future["open"].iloc[0])
    sign = 1.0 if event.direction == "call" else -1.0
    future_close = future["close"].to_numpy(dtype=float, copy=False)
    future_high = future["high"].to_numpy(dtype=float, copy=False)
    future_low = future["low"].to_numpy(dtype=float, copy=False)
    row = {
        **asdict(event),
        "entry_time": future.index[0],
        "entry_price": entry,
    }
    row.pop("features", None)
    row.update(event.features)
    for horizon in horizons:
        if len(future) < horizon:
            row[f"return_{horizon}bar_pct"] = np.nan
            row[f"mfe_{horizon}bar_pct"] = np.nan
            row[f"mae_{horizon}bar_pct"] = np.nan
            continue
        row[f"return_{horizon}bar_pct"] = (
            sign * (float(future_close[horizon - 1]) / entry - 1.0) * 100.0
        )
        if event.direction == "call":
            favorable = (
                float(np.max(future_high[:horizon])) / entry - 1.0
            ) * 100.0
            adverse = (
                float(np.min(future_low[:horizon])) / entry - 1.0
            ) * 100.0
        else:
            favorable = (
                1.0 - float(np.min(future_low[:horizon])) / entry
            ) * 100.0
            adverse = (
                1.0 - float(np.max(future_high[:horizon])) / entry
            ) * 100.0
        row[f"mfe_{horizon}bar_pct"] = favorable
        row[f"mae_{horizon}bar_pct"] = adverse
    atr = event.features.get("atr_pct", np.nan) * event.reference_price / 100.0
    structure_risk = (
        entry - event.structure_stop
        if event.direction == "call"
        else event.structure_stop - entry
    )
    row["structure_risk_pct"] = structure_risk / entry * 100.0
    row["atr_risk_pct"] = atr / entry * 100.0 if np.isfinite(atr) else np.nan
    if include_trade_variants:
        for stop_kind in ("structure", "structure_buffer", "atr"):
            for target_r in (1, 2, 3, 4):
                result = simulate_underlying_trade(
                    event,
                    frame,
                    stop_kind=stop_kind,
                    target_r=target_r,
                    max_bars=max(horizons),
                    future_frame=future,
                )
                prefix = f"{stop_kind}_{target_r}r"
                row[f"{prefix}_net_r"] = result["net_r"] if result else np.nan
                row[f"{prefix}_reason"] = result["reason"] if result else "invalid"
    return row


def simulate_underlying_trade(
    event: SetupEvent,
    frame: pd.DataFrame,
    *,
    stop_kind: str,
    target_r: int,
    max_bars: int = 150,
    future_frame: pd.DataFrame | None = None,
) -> dict | None:
    if stop_kind not in ("structure", "structure_buffer", "atr"):
        raise ValueError(f"unsupported stop kind {stop_kind}")
    if target_r not in (1, 2, 3, 4):
        raise ValueError("target_r must be 1..4")
    if future_frame is None:
        data = frame if frame.index.is_monotonic_increasing else frame.sort_index()
        position = int(
            data.index.searchsorted(
                event.timestamp + pd.Timedelta(minutes=5), side="left"
            )
        )
        future = _two_session_future(
            data,
            position,
            max_bars=max_bars,
        )
    else:
        future = future_frame.head(max_bars)
    if future.empty:
        return None
    entry = float(future["open"].iloc[0])
    atr = event.features.get("atr_pct", np.nan) * event.reference_price / 100.0
    if not np.isfinite(atr) or atr <= 0:
        return None
    if event.direction == "call":
        stop = (
            entry - atr
            if stop_kind == "atr"
            else event.structure_stop - (0.25 * atr if stop_kind == "structure_buffer" else 0)
        )
        risk = entry - stop
        target = entry + target_r * risk
    else:
        stop = (
            entry + atr
            if stop_kind == "atr"
            else event.structure_stop + (0.25 * atr if stop_kind == "structure_buffer" else 0)
        )
        risk = stop - entry
        target = entry - target_r * risk
    if risk <= 0 or risk / entry > 0.10:
        return None
    trailing = stop
    best = entry
    exit_price = float(future["close"].iloc[-1])
    reason = "time_exit"
    for bar in future.itertuples():
        if event.direction == "call":
            if float(bar.low) <= trailing:
                exit_price, reason = min(float(bar.open), trailing), "stop"
                break
            if float(bar.high) >= target:
                exit_price, reason = target, "target"
                break
            best = max(best, float(bar.high))
            open_r = (best - entry) / risk
            if target_r == 1:
                if open_r >= 0.75:
                    trailing = max(trailing, entry)
                if open_r >= 0.50:
                    trailing = max(trailing, best - 0.50 * risk)
            else:
                if open_r >= 1.0:
                    trailing = max(trailing, entry)
                if open_r >= 1.5:
                    trailing = max(trailing, best - 0.75 * risk)
        else:
            if float(bar.high) >= trailing:
                exit_price, reason = max(float(bar.open), trailing), "stop"
                break
            if float(bar.low) <= target:
                exit_price, reason = target, "target"
                break
            best = min(best, float(bar.low))
            open_r = (entry - best) / risk
            if target_r == 1:
                if open_r >= 0.75:
                    trailing = min(trailing, entry)
                if open_r >= 0.50:
                    trailing = min(trailing, best + 0.50 * risk)
            else:
                if open_r >= 1.0:
                    trailing = min(trailing, entry)
                if open_r >= 1.5:
                    trailing = min(trailing, best + 0.75 * risk)
    sign = 1.0 if event.direction == "call" else -1.0
    return {
        "net_r": sign * (exit_price - entry) / risk,
        "reason": reason,
        "entry": entry,
        "stop": stop,
        "target": target,
    }


def placebo_event(
    event: SetupEvent,
    frame: pd.DataFrame,
    *,
    seed: int,
) -> SetupEvent | None:
    """Time-randomized same-symbol/session/direction negative control."""
    rng = np.random.default_rng(seed)
    session = event.timestamp.normalize()
    day = _session_slice(frame, session)
    eligible_from = (
        pd.Timestamp(event.eligible_from)
        if event.eligible_from is not None
        else session + pd.Timedelta(hours=9, minutes=45)
    )
    candidates = day[
        (day.index >= eligible_from)
        & (day.index.time <= pd.Timestamp("14:30").time())
        & (day.index != event.timestamp)
    ].index
    if len(candidates) == 0:
        return None
    timestamp = pd.Timestamp(rng.choice(candidates.to_numpy()))
    price = float(frame.loc[timestamp, "close"])
    return SetupEvent(
        symbol=event.symbol,
        timestamp=timestamp,
        direction=event.direction,
        setup="time_placebo",
        reference_price=price,
        structure_stop=event.structure_stop,
        rank_return_pct=event.rank_return_pct,
        features=dict(event.features),
        eligible_from=event.eligible_from,
    )


def direction_placebo_event(event: SetupEvent) -> SetupEvent:
    """Same timestamp with the directional thesis reversed."""
    distance = abs(event.reference_price - event.structure_stop)
    direction = "put" if event.direction == "call" else "call"
    structure_stop = (
        event.reference_price + distance
        if direction == "put"
        else event.reference_price - distance
    )
    return SetupEvent(
        symbol=event.symbol,
        timestamp=event.timestamp,
        direction=direction,
        setup="direction_placebo",
        reference_price=event.reference_price,
        structure_stop=structure_stop,
        rank_return_pct=event.rank_return_pct,
        features=dict(event.features),
        eligible_from=event.eligible_from,
    )
