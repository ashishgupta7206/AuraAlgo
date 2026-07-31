from pathlib import Path

import pandas as pd

from kronos_dhan.minute_csv import (
    normalize_one_minute_bars,
    read_security_csv,
    resample_one_to_five,
    write_security_csv,
)


def _bars(index: pd.DatetimeIndex) -> pd.DataFrame:
    close = pd.Series(range(100, 100 + len(index)), index=index, dtype=float)
    return pd.DataFrame(
        {
            "open": close,
            "high": close + 1,
            "low": close - 1,
            "close": close + 0.5,
            "volume": 1000,
        },
        index=index,
    )


def test_normalize_removes_preopen_misaligned_and_invalid():
    index = pd.DatetimeIndex(
        [
            "2026-01-02 09:07:00",
            "2026-01-02 09:15:00",
            "2026-01-02 09:16:30",
            "2026-01-02 15:29:00",
            "2026-01-02 15:30:00",
        ]
    )
    result = normalize_one_minute_bars(_bars(index))
    assert result.index.tolist() == [
        pd.Timestamp("2026-01-02 09:15:00"),
        pd.Timestamp("2026-01-02 15:29:00"),
    ]


def test_partitioned_csv_roundtrip_and_merge(tmp_path: Path):
    first = _bars(
        pd.DatetimeIndex(
            ["2025-12-31 15:29:00", "2026-01-02 09:15:00"]
        )
    )
    paths = write_security_csv(
        first,
        tmp_path,
        1333,
        source="dhan_nse_eq",
    )
    assert len(paths) == 2
    second = _bars(
        pd.DatetimeIndex(
            ["2026-01-02 09:15:00", "2026-01-02 09:16:00"]
        )
    )
    second.loc[pd.Timestamp("2026-01-02 09:15:00"), "close"] = 999
    second.loc[pd.Timestamp("2026-01-02 09:15:00"), "high"] = 1000
    write_security_csv(
        second,
        tmp_path,
        1333,
        source="dhan_nse_eq",
    )
    result = read_security_csv(tmp_path, 1333)
    assert len(result) == 3
    assert result.loc[pd.Timestamp("2026-01-02 09:15:00"), "close"] == 999


def test_security_csv_range_filter(tmp_path: Path):
    frame = _bars(
        pd.DatetimeIndex(
            [
                "2025-12-31 15:29:00",
                "2026-01-02 09:15:00",
                "2026-01-02 09:16:00",
            ]
        )
    )
    write_security_csv(frame, tmp_path, 42, source="test")
    result = read_security_csv(
        tmp_path,
        42,
        start="2026-01-02 09:16:00",
        end="2026-01-02 09:16:00",
    )
    assert result.index.tolist() == [pd.Timestamp("2026-01-02 09:16:00")]


def test_resample_one_to_five_requires_every_constituent_minute():
    index = pd.date_range("2026-01-02 09:15:00", periods=10, freq="1min")
    frame = _bars(index)
    complete = resample_one_to_five(frame)
    assert complete.index.tolist() == [
        pd.Timestamp("2026-01-02 09:15:00"),
        pd.Timestamp("2026-01-02 09:20:00"),
    ]
    missing = frame.drop(pd.Timestamp("2026-01-02 09:18:00"))
    result = resample_one_to_five(missing)
    assert result.index.tolist() == [pd.Timestamp("2026-01-02 09:20:00")]
