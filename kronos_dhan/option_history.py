"""Cached Dhan rolling-option panels with fixed-contract reconstruction.

Dhan's ``ATM``/``ATM+N`` history is a relative-moneyness series.  A backtest
must therefore select an actual strike at entry and locate that same strike at
exit.  Treating the relative series itself as a position would silently switch
contracts as spot moves.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
import time

import pandas as pd
import requests

from .config import CACHE_DIR
from .dhan_client import DhanClient, DhanError


def offset_label(offset: int) -> str:
    if offset == 0:
        return "ATM"
    return f"ATM{'+' if offset > 0 else '-'}{abs(offset)}"


@dataclass(frozen=True)
class HistoricalOptionBar:
    timestamp: pd.Timestamp
    option_type: str
    requested_offset: int
    strike: float
    open: float
    high: float
    low: float
    close: float
    iv: float
    volume: float
    oi: float
    spot: float

    def price(self, field: str) -> float:
        if field not in ("open", "high", "low", "close"):
            raise ValueError(f"unsupported option price field {field}")
        return float(getattr(self, field))


class RollingOptionPanel:
    def __init__(self, frames: dict[tuple[str, int], pd.DataFrame]):
        self.frames = {
            (side.upper(), int(offset)): frame.sort_index()
            for (side, offset), frame in frames.items()
        }
        self._relative_cache: dict[
            tuple[str, int, pd.Timestamp], HistoricalOptionBar | None
        ] = {}
        self._fixed_cache: dict[
            tuple[str, float, pd.Timestamp], HistoricalOptionBar | None
        ] = {}

    @property
    def timestamps(self) -> pd.DatetimeIndex:
        indices = [frame.index for frame in self.frames.values() if not frame.empty]
        if not indices:
            return pd.DatetimeIndex([], name="time")
        out = indices[0]
        for index in indices[1:]:
            out = out.union(index)
        return out.sort_values()

    def relative_bar(
        self, option_type: str, offset: int, timestamp: pd.Timestamp | str
    ) -> HistoricalOptionBar | None:
        frame = self.frames.get((option_type.upper(), int(offset)))
        ts = pd.Timestamp(timestamp)
        cache_key = (option_type.upper(), int(offset), ts)
        if cache_key in self._relative_cache:
            return self._relative_cache[cache_key]
        if frame is None or ts not in frame.index:
            self._relative_cache[cache_key] = None
            return None
        row = frame.loc[ts]
        if isinstance(row, pd.DataFrame):
            row = row.iloc[-1]
        bar = self._bar(option_type, int(offset), ts, row)
        self._relative_cache[cache_key] = bar
        return bar

    def fixed_strike_bar(
        self,
        option_type: str,
        strike: float,
        timestamp: pd.Timestamp | str,
        *,
        tolerance: float = 1e-6,
    ) -> HistoricalOptionBar | None:
        """Find the same actual contract strike across relative buckets."""
        option_type = option_type.upper()
        ts = pd.Timestamp(timestamp)
        cache_key = (option_type, float(strike), ts)
        if cache_key in self._fixed_cache:
            return self._fixed_cache[cache_key]
        matches: list[HistoricalOptionBar] = []
        for (side, offset), frame in self.frames.items():
            if side != option_type or ts not in frame.index:
                continue
            rows = frame.loc[[ts]]
            rows = rows[(rows["strike"].astype(float) - float(strike)).abs() <= tolerance]
            for _, row in rows.iterrows():
                matches.append(self._bar(option_type, offset, ts, row))
        if not matches:
            self._fixed_cache[cache_key] = None
            return None
        result = self._resolve_fixed_matches(matches)
        self._fixed_cache[cache_key] = result
        return result

    def fixed_strike_bars(
        self,
        option_type: str,
        strike: float,
        timestamps: pd.DatetimeIndex,
        *,
        tolerance: float = 1e-6,
    ) -> list[HistoricalOptionBar | None]:
        """Vectorized fixed-contract lookup for a complete path."""

        option_type = option_type.upper()
        requested = pd.DatetimeIndex(pd.to_datetime(timestamps))
        unique_requested = requested.unique()
        requested_set = set(unique_requested)
        grouped: dict[pd.Timestamp, list[HistoricalOptionBar]] = {}
        for (side, offset), frame in self.frames.items():
            if side != option_type or frame.empty:
                continue
            selected = frame.loc[frame.index.isin(requested_set)]
            if selected.empty:
                continue
            numeric_strike = pd.to_numeric(
                selected["strike"],
                errors="coerce",
            )
            selected = selected.loc[
                (numeric_strike - float(strike)).abs() <= tolerance
            ]
            for timestamp, row in selected.iterrows():
                ts = pd.Timestamp(timestamp)
                grouped.setdefault(ts, []).append(
                    self._bar(option_type, offset, ts, row)
                )
        resolved: dict[pd.Timestamp, HistoricalOptionBar | None] = {}
        for timestamp in unique_requested:
            ts = pd.Timestamp(timestamp)
            cache_key = (option_type, float(strike), ts)
            if cache_key in self._fixed_cache:
                resolved[ts] = self._fixed_cache[cache_key]
                continue
            matches = grouped.get(ts, [])
            result = (
                self._resolve_fixed_matches(matches)
                if matches
                else None
            )
            self._fixed_cache[cache_key] = result
            resolved[ts] = result
        return [resolved[pd.Timestamp(timestamp)] for timestamp in requested]

    @staticmethod
    def _resolve_fixed_matches(
        matches: list[HistoricalOptionBar],
    ) -> HistoricalOptionBar | None:
        # Adjacent relative buckets can occasionally duplicate a strike during
        # an ATM transition.  Their candles should agree; choose the most
        # liquid observation and reject materially inconsistent duplicates.
        opens = [bar.open for bar in matches]
        closes = [bar.close for bar in matches]
        if (
            max(opens) - min(opens) > 0.051
            or max(closes) - min(closes) > 0.051
        ):
            return None
        return max(matches, key=lambda bar: (bar.volume, bar.oi))

    @staticmethod
    def _bar(
        option_type: str, offset: int, timestamp: pd.Timestamp, row: pd.Series
    ) -> HistoricalOptionBar:
        return HistoricalOptionBar(
            timestamp=timestamp,
            option_type=option_type.upper(),
            requested_offset=offset,
            strike=float(row["strike"]),
            open=float(row["open"]),
            high=float(row["high"]),
            low=float(row["low"]),
            close=float(row["close"]),
            iv=float(row["iv"]),
            volume=float(row["volume"]),
            oi=float(row["oi"]),
            spot=float(row["spot"]),
        )

    def spot_series(self) -> pd.Series:
        """Best-effort spot observations, preferring the ATM call series."""
        ordered = sorted(
            self.frames,
            key=lambda key: (
                key != ("CALL", 0),
                key != ("PUT", 0),
                abs(key[1]),
                key[0],
            ),
        )
        out = pd.Series(dtype=float, name="spot")
        for key in ordered:
            frame = self.frames[key]
            if frame.empty:
                continue
            series = pd.to_numeric(frame["spot"], errors="coerce").dropna()
            out = out.combine_first(series)
        return out.sort_index()


def fetch_rolling_option_panel(
    client: DhanClient,
    underlying_security_id: int | str,
    start_date: date | str,
    end_date: date | str,
    *,
    offsets: tuple[int, ...] = (-3, -2, -1, 0, 1, 2, 3),
    option_types: tuple[str, ...] = ("CALL", "PUT"),
    instrument: str = "OPTIDX",
    expiry_flag: str = "WEEK",
    expiry_code: int = 1,
    interval: int = 15,
    exchange_segment: str = "NSE_FNO",
    cache_root: Path | None = None,
    refresh: bool = False,
    max_retries: int = 5,
) -> RollingOptionPanel:
    """Fetch/cache an inclusive date range of relative option buckets."""
    start = pd.Timestamp(start_date).date()
    end = pd.Timestamp(end_date).date()
    if end < start:
        raise ValueError("end_date must be on or after start_date")
    instrument = instrument.upper()
    max_offset = 10 if instrument == "OPTIDX" else 3
    if not offsets or any(abs(int(offset)) > max_offset for offset in offsets):
        raise ValueError(f"{instrument} offsets must stay within ATM +/- {max_offset}")

    cache_root = cache_root or (CACHE_DIR / "rolling_options")
    dataset = (
        cache_root
        / f"{underlying_security_id}_{instrument}_{expiry_flag.upper()}"
        / f"expiry{int(expiry_code)}_{int(interval)}m"
    )
    dataset.mkdir(parents=True, exist_ok=True)

    # Dhan documents ``toDate`` as exclusive, while observed rolling-option
    # responses have sometimes included that date.  Overlap each boundary so
    # neither server interpretation can create a missing day; duplicates are
    # removed after concatenation.  A 29-day span also stays within a 30-day
    # inclusive server limit.
    chunks: list[tuple[date, date]] = []
    cursor = start
    final_exclusive = end + timedelta(days=1)
    while cursor < final_exclusive:
        request_end = min(cursor + timedelta(days=29), final_exclusive)
        chunks.append((cursor, request_end))
        cursor = request_end

    frames: dict[tuple[str, int], list[pd.DataFrame]] = {}
    for option_type in (side.upper() for side in option_types):
        if option_type not in ("CALL", "PUT"):
            raise ValueError(f"unsupported option type {option_type}")
        for offset in sorted(set(int(value) for value in offsets)):
            key = (option_type, offset)
            frames[key] = []
            for chunk_start, chunk_end in chunks:
                safe_side = "ce" if option_type == "CALL" else "pe"
                safe_offset = f"p{offset}" if offset >= 0 else f"m{abs(offset)}"
                cache_file = dataset / (
                    f"{safe_side}_{safe_offset}_{chunk_start.isoformat()}_"
                    f"{chunk_end.isoformat()}.parquet"
                )
                if cache_file.exists() and not refresh:
                    frame = pd.read_parquet(cache_file)
                else:
                    for attempt in range(max(int(max_retries), 0) + 1):
                        try:
                            frame = client.rolling_option_history(
                                underlying_security_id,
                                chunk_start,
                                chunk_end,
                                instrument=instrument,
                                expiry_flag=expiry_flag,
                                expiry_code=expiry_code,
                                strike=offset_label(offset),
                                option_type=option_type,
                                interval=interval,
                                exchange_segment=exchange_segment,
                            )
                            break
                        except (DhanError, requests.RequestException):
                            if attempt >= max(int(max_retries), 0):
                                raise
                            time.sleep(min(2**attempt, 15))
                    frame.to_parquet(cache_file)
                frames[key].append(frame)

    combined: dict[tuple[str, int], pd.DataFrame] = {}
    lower = pd.Timestamp(start)
    upper = pd.Timestamp(end) + pd.Timedelta(days=1)
    for key, pieces in frames.items():
        # Empty API responses use a RangeIndex. Concatenating one with a
        # DatetimeIndex can produce an object index that cannot be compared to
        # Timestamp bounds.
        pieces = [piece for piece in pieces if not piece.empty]
        if not pieces:
            combined[key] = pd.DataFrame()
            continue
        frame = pd.concat(pieces)
        frame.index = pd.DatetimeIndex(pd.to_datetime(frame.index), name="time")
        frame = frame[~frame.index.duplicated(keep="last")].sort_index()
        combined[key] = frame[(frame.index >= lower) & (frame.index < upper)]
    return RollingOptionPanel(combined)
