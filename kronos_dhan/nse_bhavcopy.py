"""Official NSE cash bhavcopy access and one-minute data validation.

The public cash-market bhavcopy changed from the legacy ``cm*bhav.csv``
layout to NSE's UDiFF layout on 8 July 2024.  This module normalizes both
formats to one schema and compares a security's one-minute OHLCV aggregation
with the official daily record.

Downloaded archives are immutable cache objects: a valid existing file is
never rewritten, and a new file is validated before it is atomically
published.  No broker, quote, order, or live-market endpoint is used here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, time
from enum import Enum
import hashlib
import io
import os
from pathlib import Path
import re
from typing import Any, Iterable
from uuid import uuid4
import zipfile

import numpy as np
import pandas as pd
import requests

from .mover_universe import causal_open_scale

IST = "Asia/Kolkata"
UDIFF_CUTOVER = date(2024, 7, 8)
LEGACY_ARCHIVE_ROOTS = (
    "https://nsearchives.nseindia.com/content/historical/EQUITIES",
    "https://archives.nseindia.com/content/historical/EQUITIES",
)
UDIFF_ARCHIVE_ROOT = "https://nsearchives.nseindia.com/content/cm"
NSE_REPORTS_REFERER = "https://www.nseindia.com/all-reports"
MAX_ARCHIVE_BYTES = 20 * 1024 * 1024
MAX_CSV_BYTES = 100 * 1024 * 1024

NORMALIZED_COLUMNS = (
    "date",
    "symbol",
    "series",
    "open",
    "high",
    "low",
    "close",
    "prev_close",
    "volume",
    "turnover",
    "trades",
    "isin",
    "segment",
    "source",
    "instrument_type",
    "instrument_id",
    "session_id",
    "schema",
)


class BhavcopyError(RuntimeError):
    """Base class for official bhavcopy failures."""


class BhavcopySchemaError(BhavcopyError):
    """An archive or CSV does not satisfy a supported NSE schema."""


class BhavcopyDownloadError(BhavcopyError):
    """No official archive URL yielded a valid bhavcopy."""


class BhavcopyCacheError(BhavcopyError):
    """An immutable cache object is invalid or cannot be published safely."""


class BhavcopySchema(str, Enum):
    LEGACY = "legacy_cm_bhavcopy"
    UDIFF = "udiff_cm_bhavcopy"


class ValidationStatus(str, Enum):
    PASS = "pass"
    QUARANTINE = "quarantine"


class ValidationReason(str, Enum):
    PASS = "PASS"
    BHAVCOPY_DATE_MISMATCH = "BHAVCOPY_DATE_MISMATCH"
    BHAVCOPY_ROW_MISSING = "BHAVCOPY_ROW_MISSING"
    BHAVCOPY_SERIES_MISSING = "BHAVCOPY_SERIES_MISSING"
    BHAVCOPY_ROW_AMBIGUOUS = "BHAVCOPY_ROW_AMBIGUOUS"
    BHAVCOPY_ROW_INVALID = "BHAVCOPY_ROW_INVALID"
    MINUTE_SESSION_MISSING = "MINUTE_SESSION_MISSING"
    MINUTE_TIMESTAMP_INVALID = "MINUTE_TIMESTAMP_INVALID"
    MINUTE_TIMESTAMP_DUPLICATE = "MINUTE_TIMESTAMP_DUPLICATE"
    MINUTE_TIMESTAMP_MISALIGNED = "MINUTE_TIMESTAMP_MISALIGNED"
    MINUTE_BAR_INVALID = "MINUTE_BAR_INVALID"
    MINUTE_COVERAGE_LOW = "MINUTE_COVERAGE_LOW"
    MINUTE_OPEN_LATE = "MINUTE_OPEN_LATE"
    MINUTE_CLOSE_EARLY = "MINUTE_CLOSE_EARLY"
    MINUTE_GAP_TOO_LARGE = "MINUTE_GAP_TOO_LARGE"
    OPEN_MISMATCH = "OPEN_MISMATCH"
    HIGH_MISMATCH = "HIGH_MISMATCH"
    LOW_MISMATCH = "LOW_MISMATCH"
    CLOSE_MISMATCH = "CLOSE_MISMATCH"
    VOLUME_MISMATCH = "VOLUME_MISMATCH"
    OFFICIAL_PRICE_SCALE_INVALID = "OFFICIAL_PRICE_SCALE_INVALID"
    ADJUSTED_OPEN_MISMATCH = "ADJUSTED_OPEN_MISMATCH"
    ADJUSTED_HIGH_MISMATCH = "ADJUSTED_HIGH_MISMATCH"
    ADJUSTED_LOW_MISMATCH = "ADJUSTED_LOW_MISMATCH"
    SECURITY_MAPPING_MISSING = "SECURITY_MAPPING_MISSING"
    BHAVCOPY_ARCHIVE_MISSING = "BHAVCOPY_ARCHIVE_MISSING"
    BHAVCOPY_ARCHIVE_INVALID = "BHAVCOPY_ARCHIVE_INVALID"
    BHAVCOPY_DOWNLOAD_FAILED = "BHAVCOPY_DOWNLOAD_FAILED"
    MINUTE_FILE_MISSING = "MINUTE_FILE_MISSING"
    UTILITY_ERROR = "UTILITY_ERROR"


@dataclass(frozen=True)
class ValidationTolerances:
    """Fail-closed defaults for liquid NSE F&O underlyings.

    NSE daily prices are normally reported to paise precision.  ``price_atol``
    allows one paise plus floating-point representation error.  Daily volume
    must match exactly by default.  Coverage thresholds assume minute labels
    are candle-start timestamps for the standard 09:15--15:30 session.
    """

    price_atol: float = 0.011
    price_rtol: float = 1e-7
    intraday_extreme_atol: float = 0.051
    # Dhan retrospectively adjusts old intraday histories for later corporate
    # actions.  A session-open ratio is only an estimate of the composite
    # adjustment because NSE's daily open is an auction price.  Retain a broad
    # two-percent outward spike guard while treating daily extrema that lie
    # outside regular-session bars as auction diagnostics.
    intraday_extreme_rtol: float = 0.02
    volume_atol: float = 0.0
    volume_rtol: float = 0.0
    session_open: time = time(9, 15)
    session_close: time = time(15, 30)
    min_regular_bars: int = 370
    latest_acceptable_first_bar: time = time(9, 16)
    earliest_acceptable_last_bar: time = time(15, 28)
    max_consecutive_missing: int = 5

    def __post_init__(self) -> None:
        if (
            self.price_atol < 0
            or self.price_rtol < 0
            or self.intraday_extreme_atol < 0
            or self.intraday_extreme_rtol < 0
        ):
            raise ValueError("price tolerances must be non-negative")
        if self.volume_atol < 0 or self.volume_rtol < 0:
            raise ValueError("volume tolerances must be non-negative")
        if self.session_open >= self.session_close:
            raise ValueError("session_open must precede session_close")
        if self.min_regular_bars < 1:
            raise ValueError("min_regular_bars must be positive")
        if self.max_consecutive_missing < 0:
            raise ValueError("max_consecutive_missing must be non-negative")


@dataclass(frozen=True)
class SessionValidationResult:
    session_date: date
    symbol: str
    series: str
    status: ValidationStatus
    reason_codes: tuple[str, ...]
    metrics: dict[str, Any] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return self.status is ValidationStatus.PASS

    def to_record(self) -> dict[str, Any]:
        return {
            "date": self.session_date.isoformat(),
            "symbol": self.symbol,
            "series": self.series,
            "status": self.status.value,
            "reason_codes": "|".join(self.reason_codes),
            **self.metrics,
        }


def archive_filename(day: date | pd.Timestamp | str) -> str:
    """Return the official archive filename for one trade date."""
    session = pd.Timestamp(day).date()
    if session < UDIFF_CUTOVER:
        month = session.strftime("%b").upper()
        return f"cm{session:%d}{month}{session:%Y}bhav.csv.zip"
    return f"BhavCopy_NSE_CM_0_0_0_{session:%Y%m%d}_F_0000.csv.zip"


def official_bhavcopy_urls(
    day: date | pd.Timestamp | str,
) -> tuple[str, ...]:
    """Return official NSE URL candidates in preferred order."""
    session = pd.Timestamp(day).date()
    filename = archive_filename(session)
    if session >= UDIFF_CUTOVER:
        return (f"{UDIFF_ARCHIVE_ROOT}/{filename}",)
    month = session.strftime("%b").upper()
    return tuple(
        f"{root}/{session:%Y}/{month}/{filename}"
        for root in LEGACY_ARCHIVE_ROOTS
    )


def bhavcopy_cache_path(
    cache_root: Path,
    day: date | pd.Timestamp | str,
) -> Path:
    session = pd.Timestamp(day).date()
    return Path(cache_root) / f"{session:%Y}" / archive_filename(session)


def _column_key(value: object) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value).strip().lower())


def _column_lookup(frame: pd.DataFrame) -> dict[str, str]:
    lookup: dict[str, str] = {}
    for column in frame.columns:
        key = _column_key(column)
        if not key or key.startswith("unnamed"):
            continue
        if key in lookup:
            raise BhavcopySchemaError(
                f"duplicate normalized bhavcopy column: {key}"
            )
        lookup[key] = str(column)
    return lookup


def _source_column(
    frame: pd.DataFrame,
    lookup: dict[str, str],
    aliases: Iterable[str],
    *,
    required: bool,
    default: Any = pd.NA,
) -> pd.Series:
    for alias in aliases:
        source = lookup.get(_column_key(alias))
        if source is not None:
            return frame[source]
    if required:
        raise BhavcopySchemaError(
            f"missing bhavcopy column; expected one of {tuple(aliases)}"
        )
    return pd.Series(default, index=frame.index)


def _detect_schema(lookup: dict[str, str]) -> BhavcopySchema:
    if {"traddt", "tckrsymb", "opnpric", "ttltradgvol"}.issubset(lookup):
        return BhavcopySchema.UDIFF
    if {"timestamp", "symbol", "open", "tottrdqty"}.issubset(lookup):
        return BhavcopySchema.LEGACY
    raise BhavcopySchemaError(
        "unsupported NSE cash bhavcopy schema "
        f"(columns={sorted(lookup)[:20]})"
    )


def normalize_bhavcopy(
    frame: pd.DataFrame,
    *,
    expected_date: date | pd.Timestamp | str | None = None,
) -> pd.DataFrame:
    """Normalize legacy or UDiFF NSE cash bhavcopy rows."""
    if frame.empty:
        raise BhavcopySchemaError("bhavcopy CSV is empty")
    lookup = _column_lookup(frame)
    schema = _detect_schema(lookup)

    if schema is BhavcopySchema.LEGACY:
        aliases = {
            "date": ("TIMESTAMP",),
            "symbol": ("SYMBOL",),
            "series": ("SERIES",),
            "open": ("OPEN",),
            "high": ("HIGH",),
            "low": ("LOW",),
            "close": ("CLOSE",),
            "prev_close": ("PREVCLOSE",),
            "volume": ("TOTTRDQTY",),
            "turnover": ("TOTTRDVAL",),
            "trades": ("TOTALTRADES",),
            "isin": ("ISIN",),
        }
        output = pd.DataFrame(index=frame.index)
        for target, choices in aliases.items():
            output[target] = _source_column(
                frame,
                lookup,
                choices,
                required=target
                in {"date", "symbol", "series", "open", "high", "low", "close", "volume"},
            )
        output["segment"] = "CM"
        output["source"] = "NSE"
        output["instrument_type"] = pd.NA
        output["instrument_id"] = pd.NA
        output["session_id"] = pd.NA
        output["date"] = pd.to_datetime(
            output["date"],
            format="%d-%b-%Y",
            errors="coerce",
        )
    else:
        aliases = {
            "date": ("TradDt", "BizDt"),
            "symbol": ("TckrSymb",),
            "series": ("SctySrs",),
            "open": ("OpnPric",),
            "high": ("HghPric",),
            "low": ("LwPric",),
            "close": ("ClsPric",),
            "prev_close": ("PrvsClsgPric",),
            "volume": ("TtlTradgVol",),
            "turnover": ("TtlTrfVal",),
            "trades": ("TtlNbOfTxsExctd",),
            "isin": ("ISIN",),
            "segment": ("Sgmt",),
            "source": ("Src",),
            "instrument_type": ("FinInstrmTp",),
            "instrument_id": ("FinInstrmId",),
            "session_id": ("SsnId",),
        }
        output = pd.DataFrame(index=frame.index)
        for target, choices in aliases.items():
            output[target] = _source_column(
                frame,
                lookup,
                choices,
                required=target
                in {
                    "date",
                    "symbol",
                    "series",
                    "open",
                    "high",
                    "low",
                    "close",
                    "volume",
                    "segment",
                    "source",
                },
            )
        output["date"] = pd.to_datetime(output["date"], errors="coerce")

    for column in (
        "symbol",
        "series",
        "isin",
        "segment",
        "source",
        "instrument_type",
        "session_id",
    ):
        output[column] = output[column].astype("string").str.strip().str.upper()
    for column in (
        "open",
        "high",
        "low",
        "close",
        "prev_close",
        "volume",
        "turnover",
        "trades",
        "instrument_id",
    ):
        output[column] = pd.to_numeric(output[column], errors="coerce")

    if output["date"].isna().any():
        raise BhavcopySchemaError("bhavcopy contains invalid trade dates")
    output["date"] = output["date"].dt.normalize()
    dates = pd.DatetimeIndex(output["date"].unique()).sort_values()
    if len(dates) != 1:
        raise BhavcopySchemaError(
            "bhavcopy must contain exactly one trade date; "
            f"found {[item.date().isoformat() for item in dates]}"
        )
    if expected_date is not None:
        expected = pd.Timestamp(expected_date).normalize()
        if dates[0] != expected:
            raise BhavcopySchemaError(
                f"archive date {dates[0].date()} does not match {expected.date()}"
            )
    if output["symbol"].isna().any() or output["symbol"].eq("").any():
        raise BhavcopySchemaError("bhavcopy contains blank symbols")
    # NSE legitimately leaves series blank for a small number of debt rows.
    # Preserve those rows; equity validation still requires an exact "EQ"
    # match and therefore cannot accidentally select them.

    output["schema"] = schema.value
    return output.loc[:, list(NORMALIZED_COLUMNS)].reset_index(drop=True)


def _csv_member_and_bytes(payload: bytes) -> tuple[str, bytes]:
    if not payload:
        raise BhavcopySchemaError("empty archive payload")
    if len(payload) > MAX_ARCHIVE_BYTES:
        raise BhavcopySchemaError(
            f"archive exceeds {MAX_ARCHIVE_BYTES} bytes"
        )
    try:
        archive = zipfile.ZipFile(io.BytesIO(payload))
    except (zipfile.BadZipFile, OSError) as exc:
        raise BhavcopySchemaError("payload is not a valid ZIP archive") from exc
    with archive:
        corrupt = archive.testzip()
        if corrupt is not None:
            raise BhavcopySchemaError(f"ZIP CRC failed for {corrupt}")
        members = [
            item
            for item in archive.infolist()
            if not item.is_dir()
            and item.filename.lower().endswith(".csv")
            and not item.filename.startswith("__MACOSX/")
        ]
        if len(members) != 1:
            raise BhavcopySchemaError(
                f"expected exactly one CSV member, found {len(members)}"
            )
        member = members[0]
        if member.flag_bits & 0x1:
            raise BhavcopySchemaError("encrypted bhavcopy ZIP is not supported")
        if member.file_size > MAX_CSV_BYTES:
            raise BhavcopySchemaError(
                f"CSV member exceeds {MAX_CSV_BYTES} bytes"
            )
        return member.filename, archive.read(member)


def read_bhavcopy_bytes(
    payload: bytes,
    *,
    expected_date: date | pd.Timestamp | str | None = None,
) -> pd.DataFrame:
    """Read and normalize an in-memory official NSE archive."""
    _member, csv_bytes = _csv_member_and_bytes(payload)
    try:
        raw = pd.read_csv(io.BytesIO(csv_bytes), encoding="utf-8-sig")
    except Exception as exc:
        raise BhavcopySchemaError("unable to parse bhavcopy CSV") from exc
    return normalize_bhavcopy(raw, expected_date=expected_date)


def read_bhavcopy_archive(
    path: Path,
    *,
    expected_date: date | pd.Timestamp | str | None = None,
) -> pd.DataFrame:
    """Read an immutable cached official NSE archive."""
    path = Path(path)
    try:
        payload = path.read_bytes()
    except OSError as exc:
        raise BhavcopyCacheError(f"cannot read cached archive {path}") from exc
    try:
        return read_bhavcopy_bytes(payload, expected_date=expected_date)
    except BhavcopySchemaError as exc:
        raise BhavcopyCacheError(
            f"cached archive is invalid and will not be overwritten: {path}"
        ) from exc


def _publish_immutable(path: Path, payload: bytes) -> None:
    """Publish bytes atomically under a cooperative no-overwrite lock."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(
        f".{path.name}.{os.getpid()}.{uuid4().hex}.tmp"
    )
    lock_path = path.with_name(f".{path.name}.lock")
    try:
        with temporary.open("xb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            lock_fd = os.open(
                lock_path,
                os.O_CREAT | os.O_EXCL | os.O_WRONLY,
            )
        except FileExistsError as exc:
            if path.exists():
                return
            raise BhavcopyCacheError(
                f"cache publication lock is active: {lock_path}"
            ) from exc
        try:
            os.close(lock_fd)
            if path.exists():
                return
            os.replace(temporary, path)
        finally:
            try:
                lock_path.unlink()
            except FileNotFoundError:
                pass
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def download_bhavcopy(
    day: date | pd.Timestamp | str,
    cache_root: Path,
    *,
    session: requests.Session | Any | None = None,
    timeout: tuple[float, float] = (10.0, 30.0),
) -> Path:
    """Download one official NSE cash bhavcopy into an immutable cache.

    A valid existing archive is returned without any network call.  Invalid
    existing archives fail closed and are never refreshed implicitly.
    """
    trade_date = pd.Timestamp(day).date()
    destination = bhavcopy_cache_path(cache_root, trade_date)
    if destination.exists():
        read_bhavcopy_archive(destination, expected_date=trade_date)
        return destination

    client = session if session is not None else requests.Session()
    headers = {
        "Accept": "application/zip,application/octet-stream,*/*",
        "Referer": NSE_REPORTS_REFERER,
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 Chrome/124 Safari/537.36"
        ),
    }
    failures: list[str] = []
    for url in official_bhavcopy_urls(trade_date):
        try:
            response = client.get(url, headers=headers, timeout=timeout)
        except Exception as exc:
            failures.append(f"{url}: {type(exc).__name__}")
            continue
        status = int(getattr(response, "status_code", 0))
        if status != 200:
            failures.append(f"{url}: HTTP {status}")
            continue
        payload = bytes(getattr(response, "content", b""))
        try:
            # Validate schema and embedded date before anything reaches cache.
            read_bhavcopy_bytes(payload, expected_date=trade_date)
        except BhavcopySchemaError as exc:
            failures.append(f"{url}: invalid archive ({exc})")
            continue
        _publish_immutable(destination, payload)
        # A concurrent publisher may have won; validate the actual cache object.
        read_bhavcopy_archive(destination, expected_date=trade_date)
        return destination
    details = "; ".join(failures) if failures else "no URL attempted"
    raise BhavcopyDownloadError(
        f"official NSE bhavcopy unavailable for {trade_date}: {details}"
    )


def cached_archive_sha256(path: Path) -> str:
    """Return a reproducibility fingerprint without modifying the cache."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _coerce_minute_index(frame: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    data = frame.copy()
    if isinstance(data.index, pd.DatetimeIndex):
        raw = data.index
    else:
        timestamp_column = next(
            (column for column in ("timestamp", "time") if column in data.columns),
            None,
        )
        if timestamp_column is None:
            return data.iloc[0:0].copy(), len(data)
        raw = data.pop(timestamp_column)
    try:
        parsed = pd.to_datetime(raw, errors="coerce")
        index = pd.DatetimeIndex(parsed)
    except Exception:
        return data.iloc[0:0].copy(), len(data)
    invalid = int(index.isna().sum())
    keep = ~index.isna()
    data = data.loc[np.asarray(keep)].copy()
    index = index[keep]
    if index.tz is not None:
        index = index.tz_convert(IST).tz_localize(None)
    data.index = pd.DatetimeIndex(index, name="time")
    return data, invalid


def _longest_true_run(values: Iterable[bool]) -> int:
    longest = 0
    current = 0
    for value in values:
        if bool(value):
            current += 1
            longest = max(longest, current)
        else:
            current = 0
    return longest


def _within(
    actual: float,
    official: float,
    *,
    atol: float,
    rtol: float,
) -> bool:
    return bool(
        np.isfinite(actual)
        and np.isfinite(official)
        and abs(actual - official) <= atol + rtol * abs(official)
    )


def _empty_metrics(expected_bars: int) -> dict[str, Any]:
    output: dict[str, Any] = {
        "minute_bars": 0,
        "expected_regular_bars": int(expected_bars),
        "excluded_out_of_session_bars": 0,
        "invalid_timestamp_rows": 0,
        "invalid_minute_bars": 0,
        "duplicate_minute_rows": 0,
        "missing_regular_bars": int(expected_bars),
        "max_consecutive_missing": int(expected_bars),
        "first_minute": pd.NaT,
        "last_minute": pd.NaT,
    }
    for prefix in ("minute", "official", "absolute_error"):
        for field_name in ("open", "high", "low", "close", "volume"):
            output[f"{prefix}_{field_name}"] = np.nan
    output.update(
        {
            "official_price_scale": np.nan,
            "intraday_structure_status": ValidationStatus.QUARANTINE.value,
            "intraday_structure_reason_codes": (
                ValidationReason.MINUTE_SESSION_MISSING.value
            ),
        }
    )
    for prefix in ("adjusted_official", "adjusted_absolute_error"):
        for field_name in ("open", "high", "low", "close"):
            output[f"{prefix}_{field_name}"] = np.nan
    return output


def validate_minute_session(
    minute_bars: pd.DataFrame,
    bhavcopy: pd.DataFrame,
    *,
    symbol: str,
    session_date: date | pd.Timestamp | str,
    series: str = "EQ",
    tolerances: ValidationTolerances | None = None,
) -> SessionValidationResult:
    """Validate one security-session against normalized official daily OHLCV."""
    required_daily = {
        "date",
        "symbol",
        "series",
        "open",
        "high",
        "low",
        "close",
        "volume",
    }
    missing_daily = required_daily.difference(bhavcopy.columns)
    if missing_daily:
        raise ValueError(
            f"normalized bhavcopy missing columns: {sorted(missing_daily)}"
        )
    limits = tolerances or ValidationTolerances()
    day = pd.Timestamp(session_date).normalize()
    session = day.date()
    normalized_symbol = str(symbol).strip().upper()
    normalized_series = str(series).strip().upper()
    open_at = day + pd.Timedelta(
        hours=limits.session_open.hour,
        minutes=limits.session_open.minute,
    )
    close_at = day + pd.Timedelta(
        hours=limits.session_close.hour,
        minutes=limits.session_close.minute,
    )
    expected_grid = pd.date_range(
        open_at,
        close_at - pd.Timedelta(minutes=1),
        freq="1min",
    )
    metrics = _empty_metrics(len(expected_grid))
    reasons: list[str] = []
    aggregate: dict[str, float] | None = None

    def add(reason: ValidationReason) -> None:
        if reason.value not in reasons:
            reasons.append(reason.value)

    daily = bhavcopy.copy()
    daily_dates = pd.to_datetime(daily["date"], errors="coerce").dt.normalize()
    if day not in set(daily_dates.dropna()):
        add(ValidationReason.BHAVCOPY_DATE_MISMATCH)
        official_row = None
    else:
        on_date = daily.loc[daily_dates.eq(day)].copy()
        symbols = on_date["symbol"].astype("string").str.strip().str.upper()
        symbol_rows = on_date.loc[symbols.eq(normalized_symbol)].copy()
        if symbol_rows.empty:
            add(ValidationReason.BHAVCOPY_ROW_MISSING)
            official_row = None
        else:
            series_values = (
                symbol_rows["series"].astype("string").str.strip().str.upper()
            )
            matching = symbol_rows.loc[
                series_values.eq(normalized_series)
            ].copy()
            if matching.empty:
                add(ValidationReason.BHAVCOPY_SERIES_MISSING)
                official_row = None
            elif len(matching) != 1:
                add(ValidationReason.BHAVCOPY_ROW_AMBIGUOUS)
                official_row = None
            else:
                official_row = matching.iloc[0]
                official_values = pd.to_numeric(
                    official_row[["open", "high", "low", "close", "volume"]],
                    errors="coerce",
                )
                valid_official = (
                    np.isfinite(official_values).all()
                    and official_values[["open", "high", "low", "close"]].gt(0).all()
                    and official_values["volume"] >= 0
                    and official_values["high"]
                    >= max(official_values["open"], official_values["close"])
                    and official_values["low"]
                    <= min(official_values["open"], official_values["close"])
                )
                if not valid_official:
                    add(ValidationReason.BHAVCOPY_ROW_INVALID)
                    official_row = None
                else:
                    for name, value in official_values.items():
                        metrics[f"official_{name}"] = float(value)

    minute, invalid_timestamps = _coerce_minute_index(minute_bars)
    metrics["invalid_timestamp_rows"] = invalid_timestamps
    if invalid_timestamps:
        add(ValidationReason.MINUTE_TIMESTAMP_INVALID)
    if minute.empty:
        add(ValidationReason.MINUTE_SESSION_MISSING)
    else:
        on_day = minute.loc[minute.index.normalize() == day].copy()
        regular = on_day.loc[
            (on_day.index >= open_at) & (on_day.index < close_at)
        ].copy()
        metrics["excluded_out_of_session_bars"] = int(
            len(on_day) - len(regular)
        )
        if regular.empty:
            add(ValidationReason.MINUTE_SESSION_MISSING)
        else:
            duplicate_count = int(regular.index.duplicated(keep=False).sum())
            metrics["duplicate_minute_rows"] = duplicate_count
            if duplicate_count:
                add(ValidationReason.MINUTE_TIMESTAMP_DUPLICATE)
            aligned = (
                (regular.index.second == 0)
                & (regular.index.microsecond == 0)
                & (regular.index.nanosecond == 0)
            )
            misaligned_count = int((~aligned).sum())
            if misaligned_count:
                add(ValidationReason.MINUTE_TIMESTAMP_MISALIGNED)
                regular = regular.loc[aligned].copy()
            regular = regular[~regular.index.duplicated(keep="last")].sort_index()

            required_minute = {"open", "high", "low", "close", "volume"}
            if not required_minute.issubset(regular.columns):
                invalid_count = len(regular)
                regular = regular.iloc[0:0].copy()
            else:
                values = regular.loc[
                    :, ["open", "high", "low", "close", "volume"]
                ].apply(pd.to_numeric, errors="coerce")
                finite = np.isfinite(values).all(axis=1)
                valid = (
                    finite
                    & values["open"].gt(0)
                    & values["high"].gt(0)
                    & values["low"].gt(0)
                    & values["close"].gt(0)
                    & values["volume"].ge(0)
                    & values["high"].ge(values[["open", "close"]].max(axis=1))
                    & values["low"].le(values[["open", "close"]].min(axis=1))
                )
                invalid_count = int((~valid).sum())
                regular = values.loc[valid].copy()
            metrics["invalid_minute_bars"] = invalid_count
            if invalid_count:
                add(ValidationReason.MINUTE_BAR_INVALID)

            if regular.empty:
                add(ValidationReason.MINUTE_SESSION_MISSING)
            else:
                metrics["minute_bars"] = int(len(regular))
                metrics["first_minute"] = regular.index.min()
                metrics["last_minute"] = regular.index.max()
                missing_mask = ~expected_grid.isin(regular.index)
                missing_count = int(missing_mask.sum())
                longest_missing = _longest_true_run(missing_mask)
                metrics["missing_regular_bars"] = missing_count
                metrics["max_consecutive_missing"] = longest_missing
                if len(regular) < limits.min_regular_bars:
                    add(ValidationReason.MINUTE_COVERAGE_LOW)
                latest_first = day + pd.Timedelta(
                    hours=limits.latest_acceptable_first_bar.hour,
                    minutes=limits.latest_acceptable_first_bar.minute,
                )
                earliest_last = day + pd.Timedelta(
                    hours=limits.earliest_acceptable_last_bar.hour,
                    minutes=limits.earliest_acceptable_last_bar.minute,
                )
                if regular.index.min() > latest_first:
                    add(ValidationReason.MINUTE_OPEN_LATE)
                if regular.index.max() < earliest_last:
                    add(ValidationReason.MINUTE_CLOSE_EARLY)
                if longest_missing > limits.max_consecutive_missing:
                    add(ValidationReason.MINUTE_GAP_TOO_LARGE)

                aggregate = {
                    "open": float(regular["open"].iloc[0]),
                    "high": float(regular["high"].max()),
                    "low": float(regular["low"].min()),
                    "close": float(regular["close"].iloc[-1]),
                    "volume": float(regular["volume"].sum()),
                }
                for name, value in aggregate.items():
                    metrics[f"minute_{name}"] = value

                if official_row is not None:
                    for name in ("open", "high", "low", "close", "volume"):
                        actual = aggregate[name]
                        expected = float(metrics[f"official_{name}"])
                        metrics[f"absolute_error_{name}"] = abs(
                            actual - expected
                        )
                        if name == "volume":
                            matched = _within(
                                actual,
                                expected,
                                atol=limits.volume_atol,
                                rtol=limits.volume_rtol,
                            )
                        else:
                            matched = _within(
                                actual,
                                expected,
                                atol=limits.price_atol,
                                rtol=limits.price_rtol,
                            )
                        if not matched:
                            add(ValidationReason[f"{name.upper()}_MISMATCH"])

    # Dhan may retrospectively split-adjust historical intraday prices while
    # the official bhavcopy intentionally preserves the contemporaneous price
    # scale.  Keep the strict raw reconciliation above, then expose a separate
    # strategy-use integrity gate using the already-known session-open ratio.
    # The official closing price and total volume include exchange mechanics
    # outside the regular 09:15--15:29 minute aggregation and remain diagnostics
    # rather than structural failures.
    raw_value_mismatches = {
        ValidationReason.OPEN_MISMATCH.value,
        ValidationReason.HIGH_MISMATCH.value,
        ValidationReason.LOW_MISMATCH.value,
        ValidationReason.CLOSE_MISMATCH.value,
        ValidationReason.VOLUME_MISMATCH.value,
    }
    structure_reasons = [
        reason for reason in reasons if reason not in raw_value_mismatches
    ]
    if official_row is not None and aggregate is not None:
        official_open = float(metrics["official_open"])
        raw_scale_series, material_scale_series = causal_open_scale(
            pd.Series([float(aggregate["open"])]),
            pd.Series([official_open]),
            neutral_band=0.03,
        )
        raw_scale = float(raw_scale_series.iloc[0])
        scale = float(material_scale_series.iloc[0])
        metrics["official_price_scale_raw"] = raw_scale
        metrics["official_price_scale"] = scale
        if (
            not np.isfinite(raw_scale)
            or not np.isfinite(scale)
            or not 0.01 <= scale <= 100.0
        ):
            structure_reasons.append(
                ValidationReason.OFFICIAL_PRICE_SCALE_INVALID.value
            )
        else:
            adjusted_reasons = {
                "open": ValidationReason.ADJUSTED_OPEN_MISMATCH,
                "high": ValidationReason.ADJUSTED_HIGH_MISMATCH,
                "low": ValidationReason.ADJUSTED_LOW_MISMATCH,
            }
            for name in ("open", "high", "low", "close"):
                adjusted = float(metrics[f"official_{name}"]) * scale
                metrics[f"adjusted_official_{name}"] = adjusted
                metrics[f"adjusted_absolute_error_{name}"] = abs(
                    float(aggregate[name]) - adjusted
                )
                if name not in adjusted_reasons:
                    continue
                actual = float(aggregate[name])
                if name == "open":
                    # NSE's daily open is the opening-auction price, whereas
                    # this dataset starts with the first regular 09:15 bar.
                    # A near-one raw ratio is therefore a valid auction gap,
                    # not a retrospective split/bonus adjustment.
                    matched = bool(
                        scale == 1.0
                        or _within(
                            actual,
                            adjusted,
                            atol=limits.price_atol,
                            rtol=limits.price_rtol,
                        )
                    )
                else:
                    # Official daily extrema may contain the opening auction,
                    # which is absent from the regular 09:15--15:29 candles.
                    # Missing a small official extreme is tolerated; a minute
                    # bar extending beyond the official extreme is not.
                    impossible_direction = (
                        actual > adjusted if name == "high" else actual < adjusted
                    )
                    if impossible_direction:
                        matched = _within(
                            actual,
                            adjusted,
                            atol=limits.intraday_extreme_atol,
                            rtol=limits.intraday_extreme_rtol,
                        )
                    else:
                        # The official high/low may come from the opening
                        # auction, which is not present in regular 09:15 bars.
                        # An inward gap therefore cannot prove corruption.
                        matched = True
                if not matched:
                    structure_reasons.append(adjusted_reasons[name].value)
    structure_reasons = list(dict.fromkeys(structure_reasons))
    if structure_reasons:
        metrics["intraday_structure_status"] = (
            ValidationStatus.QUARANTINE.value
        )
        metrics["intraday_structure_reason_codes"] = "|".join(
            structure_reasons
        )
    else:
        metrics["intraday_structure_status"] = ValidationStatus.PASS.value
        metrics["intraday_structure_reason_codes"] = (
            ValidationReason.PASS.value
        )

    if reasons:
        status = ValidationStatus.QUARANTINE
        reason_codes = tuple(reasons)
    else:
        status = ValidationStatus.PASS
        reason_codes = (ValidationReason.PASS.value,)
    metrics.update(
        {
            "price_atol": limits.price_atol,
            "price_rtol": limits.price_rtol,
            "intraday_extreme_atol": limits.intraday_extreme_atol,
            "intraday_extreme_rtol": limits.intraday_extreme_rtol,
            "volume_atol": limits.volume_atol,
            "volume_rtol": limits.volume_rtol,
            "min_regular_bars_required": limits.min_regular_bars,
            "max_consecutive_missing_allowed": limits.max_consecutive_missing,
        }
    )
    return SessionValidationResult(
        session_date=session,
        symbol=normalized_symbol,
        series=normalized_series,
        status=status,
        reason_codes=reason_codes,
        metrics=metrics,
    )
