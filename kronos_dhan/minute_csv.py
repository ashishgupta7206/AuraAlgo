"""Partitioned, auditable CSV storage for one-minute NSE-equity candles.

CSV is the canonical interchange format for the mover study.  Files are gzip
compressed and partitioned by security id and calendar year so interrupted
downloads can resume without rewriting the entire universe.  This module does
not fetch data or call any broker endpoint.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

BAR_COLUMNS = ("open", "high", "low", "close", "volume")
CSV_COLUMNS = (
    "timestamp",
    "security_id",
    "exchange_segment",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "source",
)
REGULAR_OPEN_MINUTE = 9 * 60 + 15
REGULAR_CLOSE_MINUTE = 15 * 60 + 30


def normalize_one_minute_bars(frame: pd.DataFrame) -> pd.DataFrame:
    """Return strict, regular-session, minute-aligned OHLCV bars."""
    missing = set(BAR_COLUMNS).difference(frame.columns)
    if missing:
        raise ValueError(f"minute frame missing columns: {sorted(missing)}")
    out = frame.loc[:, list(BAR_COLUMNS)].copy()
    out.index = pd.DatetimeIndex(pd.to_datetime(out.index), name="time")
    if out.index.tz is not None:
        out.index = out.index.tz_convert("Asia/Kolkata").tz_localize(None)
    out = out[~out.index.duplicated(keep="last")].sort_index()
    aligned = (
        (np.asarray(out.index.second) == 0)
        & (np.asarray(out.index.microsecond) == 0)
        & (np.asarray(out.index.nanosecond) == 0)
    )
    out = out.loc[aligned]
    minute = out.index.hour * 60 + out.index.minute
    out = out[
        (minute >= REGULAR_OPEN_MINUTE)
        & (minute < REGULAR_CLOSE_MINUTE)
    ]
    for column in BAR_COLUMNS:
        out[column] = pd.to_numeric(out[column], errors="coerce")
    out = out.dropna(subset=list(BAR_COLUMNS))
    finite = np.isfinite(out.loc[:, list(BAR_COLUMNS)]).all(axis=1)
    out = out.loc[
        finite
        & out["open"].gt(0)
        & out["close"].gt(0)
        & out["low"].gt(0)
        & out["volume"].ge(0)
        & out["high"].ge(out[["open", "close"]].max(axis=1))
        & out["low"].le(out[["open", "close"]].min(axis=1))
    ]
    return out


def resample_one_to_five(frame: pd.DataFrame) -> pd.DataFrame:
    """Build complete five-minute candles within each NSE regular session.

    A five-minute candle is emitted only when all five constituent one-minute
    timestamps are present.  Missing source minutes are never forward-filled.
    """
    one = normalize_one_minute_bars(frame)
    if one.empty:
        return pd.DataFrame(columns=list(BAR_COLUMNS))
    minute = one.index.hour * 60 + one.index.minute
    bucket = ((minute - REGULAR_OPEN_MINUTE) // 5).astype(int)
    session = one.index.normalize()
    grouped = one.assign(_session=session, _bucket=bucket).groupby(
        ["_session", "_bucket"],
        sort=True,
    )
    counts = grouped.size()
    complete = counts[counts.eq(5)].index
    if len(complete) == 0:
        return pd.DataFrame(columns=list(BAR_COLUMNS))
    aggregate = grouped.agg(
        open=("open", "first"),
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
        volume=("volume", "sum"),
    )
    aggregate = aggregate.loc[complete]
    timestamps = [
        pd.Timestamp(day)
        + pd.Timedelta(minutes=REGULAR_OPEN_MINUTE + int(number) * 5)
        for day, number in aggregate.index
    ]
    aggregate.index = pd.DatetimeIndex(timestamps, name="time")
    return aggregate.loc[:, list(BAR_COLUMNS)]


def partition_path(root: Path, security_id: int, year: int) -> Path:
    return (
        Path(root)
        / f"security_id={int(security_id)}"
        / f"year={int(year)}.csv.gz"
    )


def _read_paths(paths: Iterable[Path]) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for path in paths:
        raw = pd.read_csv(path, compression="gzip", parse_dates=["timestamp"])
        missing = set(CSV_COLUMNS).difference(raw.columns)
        if missing:
            raise ValueError(f"{path} missing CSV columns: {sorted(missing)}")
        raw = raw.loc[:, list(CSV_COLUMNS)].copy()
        raw = raw.set_index("timestamp")
        frames.append(raw)
    if not frames:
        return pd.DataFrame(columns=list(CSV_COLUMNS[1:]))
    output = pd.concat(frames).sort_index()
    return output[~output.index.duplicated(keep="last")]


def read_security_csv(
    root: Path,
    security_id: int,
    *,
    start: pd.Timestamp | str | None = None,
    end: pd.Timestamp | str | None = None,
) -> pd.DataFrame:
    """Read one security's CSV partitions and return indexed OHLCV."""
    folder = Path(root) / f"security_id={int(security_id)}"
    if not folder.exists():
        return pd.DataFrame(columns=list(BAR_COLUMNS))
    paths = sorted(folder.glob("year=*.csv.gz"))
    if start is not None or end is not None:
        lower_year = pd.Timestamp(start).year if start is not None else -10**9
        upper_year = pd.Timestamp(end).year if end is not None else 10**9
        paths = [
            path
            for path in paths
            if lower_year <= int(path.stem.split("=")[1].split(".")[0]) <= upper_year
        ]
    raw = _read_paths(paths)
    if raw.empty:
        return pd.DataFrame(columns=list(BAR_COLUMNS))
    raw.index = pd.DatetimeIndex(pd.to_datetime(raw.index), name="time")
    if start is not None:
        raw = raw.loc[raw.index >= pd.Timestamp(start)]
    if end is not None:
        raw = raw.loc[raw.index <= pd.Timestamp(end)]
    ids = pd.to_numeric(raw["security_id"], errors="coerce").dropna().unique()
    if len(ids) != 1 or int(ids[0]) != int(security_id):
        raise ValueError(f"security id mismatch in {folder}: {ids.tolist()}")
    return normalize_one_minute_bars(raw.loc[:, list(BAR_COLUMNS)])


def write_security_csv(
    frame: pd.DataFrame,
    root: Path,
    security_id: int,
    *,
    source: str,
    exchange_segment: str = "NSE_EQ",
    merge_existing: bool = True,
) -> list[Path]:
    """Atomically write yearly gzip CSV partitions for one security."""
    clean = normalize_one_minute_bars(frame)
    if clean.empty:
        return []
    written: list[Path] = []
    for year, yearly in clean.groupby(clean.index.year, sort=True):
        path = partition_path(root, security_id, int(year))
        if merge_existing and path.exists():
            existing = read_security_csv(
                root,
                security_id,
                start=f"{int(year)}-01-01",
                end=f"{int(year)}-12-31 23:59:59",
            )
            yearly = pd.concat([existing, yearly])
            yearly = yearly[~yearly.index.duplicated(keep="last")].sort_index()
            yearly = normalize_one_minute_bars(yearly)
        output = yearly.reset_index().rename(columns={"time": "timestamp"})
        output.insert(1, "security_id", int(security_id))
        output.insert(2, "exchange_segment", str(exchange_segment))
        output["source"] = str(source)
        output = output.loc[:, list(CSV_COLUMNS)]
        output["timestamp"] = pd.to_datetime(output["timestamp"]).dt.strftime(
            "%Y-%m-%d %H:%M:%S"
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        output.to_csv(
            temporary,
            index=False,
            compression="gzip",
            float_format="%.10g",
        )
        os.replace(temporary, path)
        written.append(path)
    return written


def write_json_atomic(path: Path, payload: dict) -> None:
    """Write a JSON manifest without exposing partially written state."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, default=str),
        encoding="utf-8",
    )
    os.replace(temporary, path)
