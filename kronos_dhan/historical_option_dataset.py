"""Historical-only, adaptive stock-option acquisition for mover episodes.

The Dhan expired-option archive exposes relative-moneyness buckets rather than
an actual expired contract security id.  The preregistered comparison contains
only ATM and one-step ITM contracts.  Each variant therefore uses two causal
passes:

1. fetch only that variant's thesis-side entry bucket and freeze its strike from
   the final completed option minute before entry;
2. infer which relative buckets contain that same strike over the next two
   sessions, fetch only those buckets, and label the fixed contract.

Callers provide a source with ``rolling_option_history``.  No live quote,
position, fund, or order API is imported here.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from datetime import date
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
from typing import Any, Mapping, Protocol

import numpy as np
import pandas as pd

from .adaptive_option_history import required_offsets_for_fixed_strike
from .option_costs import OptionCostModel, historical_option_cost_model
from .option_counterfactual import (
    LongOptionLabelConfig,
    OptionLabelCandidate,
    label_fixed_strike_long_option,
)
from .option_history import RollingOptionPanel, offset_label


OPTION_COLUMNS = (
    "open",
    "high",
    "low",
    "close",
    "iv",
    "volume",
    "strike",
    "oi",
    "spot",
)
CAUSAL_SETUP_FEATURE_COLUMNS = (
    "rank_return_pct",
    "distance_vwap_atr",
    "bar_range_atr",
    "volume_ratio",
    "atr_pct",
    "minutes_from_open",
    "selection_side",
    "selection_rank",
    "selection_return_pct",
    "selection_checkpoint_minute",
    "selection_accumulated_count",
    "reference_price",
    "eligible_from",
    "first_rank",
    "first_return_pct",
    "accumulated_count",
)
REGULAR_OPEN = pd.Timestamp("09:15").time()
REGULAR_CLOSE = pd.Timestamp("15:30").time()
PREREGISTERED_MONEYNESS_VARIANTS = ("ATM", "ITM1")
LABEL_ENGINE_VERSION = (
    "fixed_strike_long_option_v7_endpoint_one_based_expiry_latency_stress"
)
COST_MODEL_POLICY = "leg_date_aware_nse_options_statutory_v2"
EMPTY_RESPONSE_CONFIRMATIONS = 2
ARCHIVE_MATURITY_CALENDAR_DAYS = 3
MAX_STOCK_OPTION_OFFSETS = 7
MAX_EXPIRY_SEGMENTS_PER_OFFSET = 2
MAX_NETWORK_REQUESTS_PER_SETUP = (
    MAX_STOCK_OPTION_OFFSETS
    * MAX_EXPIRY_SEGMENTS_PER_OFFSET
    * EMPTY_RESPONSE_CONFIRMATIONS
)


class HistoricalRollingOptionSource(Protocol):
    """The sole external capability used by the acquisition layer."""

    def rolling_option_history(
        self,
        underlying_security_id: int | str,
        from_date: date | str,
        to_date: date | str,
        **kwargs: Any,
    ) -> pd.DataFrame: ...


@dataclass(frozen=True)
class HistoricalOptionRequest:
    security_id: int
    from_date: date
    to_date: date
    option_type: str
    offset: int
    expiry_code: int
    contract_expiry: date
    instrument: str = "OPTSTK"
    expiry_flag: str = "MONTH"
    interval: int = 1
    exchange_segment: str = "NSE_FNO"

    def __post_init__(self) -> None:
        if int(self.security_id) <= 0:
            raise ValueError("security_id must be positive")
        if self.to_date <= self.from_date:
            raise ValueError("to_date must be after from_date")
        if (self.to_date - self.from_date).days > 30:
            raise ValueError("historical option request cannot exceed 30 days")
        if self.option_type.upper() not in {"CALL", "PUT"}:
            raise ValueError("option_type must be CALL or PUT")
        if abs(int(self.offset)) > 3:
            raise ValueError("stock-option offset must be within ATM +/- 3")
        if int(self.expiry_code) not in {1, 2, 3}:
            raise ValueError(
                "rolling-option expiry_code must use 1=near, 2=next, 3=far"
            )
        if self.instrument != "OPTSTK" or self.expiry_flag != "MONTH":
            raise ValueError("mover labels require monthly stock options")
        if int(self.interval) != 1:
            raise ValueError("mover labels require one-minute option bars")

    @property
    def request_id(self) -> str:
        return hashlib.sha256(_canonical_json(self.to_dict()).encode()).hexdigest()[:24]

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["from_date"] = self.from_date.isoformat()
        payload["to_date"] = self.to_date.isoformat()
        payload["contract_expiry"] = self.contract_expiry.isoformat()
        payload["option_type"] = self.option_type.upper()
        payload["offset"] = int(self.offset)
        payload["expiry_code"] = int(self.expiry_code)
        payload["security_id"] = int(self.security_id)
        return payload


@dataclass(frozen=True)
class HistoricalOptionEpisodePlan:
    candidate: OptionLabelCandidate
    security_id: int
    underlying_entry_time: pd.Timestamp
    underlying_entry_open: float
    prior_underlying_time: pd.Timestamp
    prior_underlying_close: float
    request_start: date
    request_end_exclusive: date
    contract_metadata: Mapping[str, Any]
    source_event_direction: str | None
    underlying_path_fingerprint: str
    input_fingerprint: str
    moneyness_variant: str = "ITM1"
    episode_id: str = ""
    label_engine_version: str = LABEL_ENGINE_VERSION
    label_config: Mapping[str, Any] | None = None
    cost_model: Mapping[str, Any] | None = None

    @property
    def option_type(self) -> str:
        return "CALL" if self.candidate.thesis_side == "gainer" else "PUT"

    @property
    def entry_offset(self) -> int:
        if self.moneyness_variant == "ATM":
            return 0
        if self.moneyness_variant == "ITM1":
            return -1 if self.option_type == "CALL" else 1
        raise ValueError(
            f"unsupported moneyness variant {self.moneyness_variant!r}"
        )

    @property
    def causal_atm_strike(self) -> float:
        interval = float(self.contract_metadata["strike_interval"])
        # Use the final completed underlying minute, never the entry open, to
        # form a pre-entry audit expectation. The archive's actual strike is
        # still authoritative because exchange ATM tie rules can differ.
        return float(np.floor(self.prior_underlying_close / interval + 0.5) * interval)

    @property
    def causal_expected_strike(self) -> float:
        return float(
            self.causal_atm_strike
            + self.entry_offset * float(self.contract_metadata["strike_interval"])
        )

    @property
    def request_crosses_front_expiry(self) -> bool:
        front_transition = (
            pd.Timestamp(self.contract_metadata["front_expiry"])
            + pd.Timedelta(days=1)
        ).date()
        return bool(
            int(self.contract_metadata["expiry_code"]) > 1
            and self.request_start
            < front_transition
            < self.request_end_exclusive
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate": {
                **asdict(self.candidate),
                "signal_time": self.candidate.signal_time.isoformat(),
                "signal_complete_time": (
                    self.candidate.signal_complete_time.isoformat()
                    if self.candidate.signal_complete_time is not None
                    else None
                ),
                "features": dict(self.candidate.features),
            },
            "security_id": int(self.security_id),
            "underlying_entry_time": self.underlying_entry_time.isoformat(),
            "underlying_entry_open": float(self.underlying_entry_open),
            "prior_underlying_time": self.prior_underlying_time.isoformat(),
            "prior_underlying_close": float(self.prior_underlying_close),
            "request_start": self.request_start.isoformat(),
            "request_end_exclusive": self.request_end_exclusive.isoformat(),
            "contract_metadata": {
                key: _json_scalar(value)
                for key, value in self.contract_metadata.items()
            },
            "source_event_direction": self.source_event_direction,
            "episode_id": self.episode_id,
            "underlying_path_fingerprint": self.underlying_path_fingerprint,
            "input_fingerprint": self.input_fingerprint,
            "moneyness_variant": self.moneyness_variant,
            "label_engine_version": self.label_engine_version,
            "cost_model_policy": COST_MODEL_POLICY,
            "label_config": dict(self.label_config or {}),
            "cost_model": dict(self.cost_model or {}),
            "option_type": self.option_type,
            "entry_offset": self.entry_offset,
            "causal_atm_strike": self.causal_atm_strike,
            "causal_expected_strike": self.causal_expected_strike,
            "request_crosses_front_expiry": (
                self.request_crosses_front_expiry
            ),
        }


@dataclass(frozen=True)
class PlanOutcome:
    plan: HistoricalOptionEpisodePlan | None
    status_row: Mapping[str, Any]


@dataclass(frozen=True)
class CachedOptionFrame:
    frame: pd.DataFrame
    path: Path
    from_cache: bool
    request_id: str


class HistoricalOptionFetchError(RuntimeError):
    def __init__(self, reason: str, detail: str, request_id: str | None = None):
        super().__init__(detail)
        self.reason = reason
        self.detail = detail
        self.request_id = request_id


class ImmutableArchiveIntegrityError(RuntimeError):
    """Fail closed when a cached raw/label partition loses provenance."""


def _archive_today_ist() -> date:
    return pd.Timestamp.now(tz="Asia/Kolkata").date()


def _canonical_json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def _json_scalar(value: Any) -> Any:
    if value is None or value is pd.NA:
        return None
    if isinstance(value, pd.Timestamp):
        return None if pd.isna(value) else value.isoformat()
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, Mapping):
        return {str(key): _json_scalar(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_scalar(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, float):
        return None if not np.isfinite(value) else value
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if pd.isna(value) if not isinstance(value, (dict, list, tuple)) else False:
        return None
    return value


def json_safe_row(row: Mapping[str, Any]) -> dict[str, Any]:
    """Convert a label/status row to strict JSON-compatible scalar values."""

    output: dict[str, Any] = {}
    for key, value in row.items():
        clean = _json_scalar(value)
        output[str(key)] = (
            _canonical_json(clean)
            if isinstance(clean, (dict, list))
            else clean
        )
    return output


def _immutable_write(path: Path, payload: bytes) -> None:
    """Create a file once; identical retries are no-ops, conflicts fail."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != payload:
            raise FileExistsError(f"immutable artifact differs: {path}")
        return
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_bytes(payload)
    try:
        try:
            # A hard-link creates the destination atomically and fails if a
            # concurrent worker already created it; unlike replace, it cannot
            # overwrite an immutable partition.
            os.link(temporary, path)
        except FileExistsError:
            if path.read_bytes() != payload:
                raise FileExistsError(f"immutable artifact differs: {path}")
    finally:
        if temporary.exists():
            temporary.unlink()


def normalize_historical_option_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Normalize archive output without discarding raw price/IV/OI fields."""

    missing = set(OPTION_COLUMNS).difference(frame.columns)
    if missing and not frame.empty:
        raise ValueError(f"option archive frame missing columns: {sorted(missing)}")
    if frame.empty:
        return pd.DataFrame(columns=list(OPTION_COLUMNS), index=pd.DatetimeIndex([], name="time"))
    out = frame.loc[:, list(OPTION_COLUMNS)].copy()
    out.index = pd.DatetimeIndex(pd.to_datetime(out.index), name="time")
    if out.index.tz is not None:
        out.index = out.index.tz_convert("Asia/Kolkata").tz_localize(None)
    out = out[~out.index.duplicated(keep="last")].sort_index()
    regular = (out.index.time >= REGULAR_OPEN) & (out.index.time < REGULAR_CLOSE)
    out = out.loc[regular]
    for column in OPTION_COLUMNS:
        out[column] = pd.to_numeric(out[column], errors="coerce")
    return out


class ImmutableOptionArchive:
    """Content-verified immutable gzip-CSV partitions for archive requests."""

    def __init__(
        self,
        root: Path,
        *,
        max_network_requests: int | None = None,
    ):
        self.root = Path(root)
        if max_network_requests is not None and max_network_requests < 1:
            raise ValueError("max_network_requests must be positive")
        self.max_network_requests = max_network_requests
        self.network_requests = 0

    def paths_for(self, request: HistoricalOptionRequest) -> tuple[Path, Path]:
        side = request.option_type.lower()
        offset = f"p{request.offset}" if request.offset >= 0 else f"m{abs(request.offset)}"
        folder = (
            self.root
            / "raw"
            / f"security_id={request.security_id}"
            / f"year={request.from_date.year}"
            / f"expiry={request.contract_expiry.isoformat()}"
            / f"side={side}"
            / f"offset={offset}"
        )
        stem = f"request_{request.request_id}"
        return folder / f"{stem}.csv.gz", folder / f"{stem}.json"

    @staticmethod
    def _frame_bytes(frame: pd.DataFrame) -> bytes:
        output = frame.reset_index().rename(columns={"time": "timestamp"})
        output = output.loc[:, ["timestamp", *OPTION_COLUMNS]]
        output["timestamp"] = pd.to_datetime(output["timestamp"]).dt.strftime(
            "%Y-%m-%d %H:%M:%S"
        )
        text = output.to_csv(index=False, float_format="%.17g", lineterminator="\n")
        return gzip.compress(text.encode("utf-8"), compresslevel=9, mtime=0)

    @staticmethod
    def _read_frame(path: Path) -> pd.DataFrame:
        raw = pd.read_csv(
            path,
            compression="gzip",
            parse_dates=["timestamp"],
        )
        missing = {"timestamp", *OPTION_COLUMNS}.difference(raw.columns)
        if missing:
            raise ValueError(f"cached option partition missing: {sorted(missing)}")
        raw = raw.set_index("timestamp")
        return normalize_historical_option_frame(raw)

    def get_or_fetch(
        self,
        request: HistoricalOptionRequest,
        source: HistoricalRollingOptionSource,
        *,
        source_name: str = "dhan_expired_option_history",
    ) -> CachedOptionFrame:
        data_path, metadata_path = self.paths_for(request)
        last_requested_day = pd.Timestamp(
            request.to_date
        ).date() - pd.Timedelta(days=1)
        archive_age_days = (
            _archive_today_ist() - pd.Timestamp(last_requested_day).date()
        ).days
        if archive_age_days < ARCHIVE_MATURITY_CALENDAR_DAYS:
            raise HistoricalOptionFetchError(
                "OPTION_ARCHIVE_RECENT_WINDOW_PAUSE",
                (
                    "the last requested session is only "
                    f"{archive_age_days} calendar days old; wait for the "
                    "historical rolling-option archive to settle before "
                    "fetching or finalizing this window"
                ),
                request.request_id,
            )
        if data_path.exists():
            if metadata_path.exists():
                metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                if metadata.get("request") != request.to_dict():
                    raise ImmutableArchiveIntegrityError(
                        f"request metadata mismatch: {metadata_path}"
                    )
                expected = metadata.get("gzip_sha256")
                actual = hashlib.sha256(data_path.read_bytes()).hexdigest()
                if expected != actual:
                    raise ImmutableArchiveIntegrityError(
                        f"cached option checksum mismatch: {data_path}"
                    )
                frame = self._read_frame(data_path)
                if (
                    frame.empty
                    and int(metadata.get("empty_response_confirmations", 0))
                    < EMPTY_RESPONSE_CONFIRMATIONS
                ):
                    raise ImmutableArchiveIntegrityError(
                        f"cached empty response is not confirmed: {data_path}"
                    )
            else:
                frame = self._read_frame(data_path)
                # Recover cleanly from interruption after the immutable data
                # link was created but before its provenance sidecar.
                if frame.empty:
                    raise ImmutableArchiveIntegrityError(
                        "cannot prove confirmations for cached empty response "
                        f"without provenance sidecar: {data_path}"
                    )
                self._write_metadata(
                    request,
                    frame,
                    data_path,
                    metadata_path,
                    source_name=source_name,
                    empty_response_confirmations=0,
                )
            return CachedOptionFrame(frame, data_path, True, request.request_id)

        empty_confirmations = 0
        frame = pd.DataFrame()
        for attempt in range(EMPTY_RESPONSE_CONFIRMATIONS):
            if (
                self.max_network_requests is not None
                and self.network_requests >= self.max_network_requests
            ):
                raise HistoricalOptionFetchError(
                    "NETWORK_REQUEST_BUDGET_EXHAUSTED",
                    (
                        "immutable cache miss would exceed this run's historical "
                        f"request budget ({self.max_network_requests})"
                    ),
                    request.request_id,
                )
            self.network_requests += 1
            try:
                fetched = source.rolling_option_history(
                    request.security_id,
                    request.from_date,
                    request.to_date,
                    instrument=request.instrument,
                    expiry_flag=request.expiry_flag,
                    expiry_code=request.expiry_code,
                    strike=offset_label(request.offset),
                    option_type=request.option_type,
                    interval=request.interval,
                    exchange_segment=request.exchange_segment,
                )
            except Exception as exc:
                detail = f"{type(exc).__name__}: {exc}"[:1000]
                if any(
                    token in detail
                    for token in (
                        "HTTP 401",
                        "HTTP 403",
                        "'errorCode': '806'",
                        "'errorCode': '807'",
                        "'errorCode': '808'",
                        "'errorCode': '809'",
                        "'errorCode': '810'",
                        '"errorCode": "806"',
                        '"errorCode": "807"',
                        '"errorCode": "808"',
                        '"errorCode": "809"',
                        '"errorCode": "810"',
                        "'errorCode': 806",
                        "'errorCode': 807",
                        "'errorCode': 808",
                        "'errorCode': 809",
                        "'errorCode': 810",
                        '"errorCode": 806',
                        '"errorCode": 807',
                        '"errorCode": 808',
                        '"errorCode": 809',
                        '"errorCode": 810',
                        "DH-901",
                        "DH-902",
                    )
                ):
                    reason = "OPTION_ARCHIVE_AUTHENTICATION_PAUSE"
                elif any(
                    token in detail
                    for token in (
                        "HTTP 429",
                        "'errorCode': '805'",
                        '"errorCode": "805"',
                        "'errorCode': 805",
                        '"errorCode": 805',
                        "DH-904",
                    )
                ):
                    reason = "OPTION_ARCHIVE_RATE_LIMIT_PAUSE"
                elif any(
                    token in detail
                    for token in (
                        "HTTP 400",
                        "HTTP 404",
                        "'errorCode': '811'",
                        "'errorCode': '812'",
                        "'errorCode': '813'",
                        "'errorCode': '814'",
                        '"errorCode": "811"',
                        '"errorCode": "812"',
                        '"errorCode": "813"',
                        '"errorCode": "814"',
                        "'errorCode': 811",
                        "'errorCode': 812",
                        "'errorCode': 813",
                        "'errorCode': 814",
                        '"errorCode": 811',
                        '"errorCode": 812',
                        '"errorCode": 813',
                        '"errorCode": 814',
                        "DH-905",
                    )
                ):
                    reason = "OPTION_ARCHIVE_REQUEST_CONFIGURATION_PAUSE"
                else:
                    reason = "OPTION_ARCHIVE_REQUEST_FAILED"
                raise HistoricalOptionFetchError(
                    reason,
                    detail,
                    request.request_id,
                ) from exc
            try:
                frame = normalize_historical_option_frame(fetched)
                lower = pd.Timestamp(request.from_date)
                upper = pd.Timestamp(request.to_date)
                frame = frame[(frame.index >= lower) & (frame.index < upper)]
            except Exception as exc:
                raise HistoricalOptionFetchError(
                    "OPTION_ARCHIVE_RESPONSE_INVALID",
                    f"{type(exc).__name__}: {exc}"[:1000],
                    request.request_id,
                ) from exc
            if not frame.empty:
                break
            empty_confirmations = attempt + 1
        payload = self._frame_bytes(frame)
        _immutable_write(data_path, payload)
        self._write_metadata(
            request,
            frame,
            data_path,
            metadata_path,
            source_name=source_name,
            empty_response_confirmations=empty_confirmations,
        )
        return CachedOptionFrame(frame, data_path, False, request.request_id)

    @staticmethod
    def _write_metadata(
        request: HistoricalOptionRequest,
        frame: pd.DataFrame,
        data_path: Path,
        metadata_path: Path,
        *,
        source_name: str,
        empty_response_confirmations: int = 0,
    ) -> None:
        metadata = {
            "schema_version": 2,
            "request": request.to_dict(),
            "request_id": request.request_id,
            "source": source_name,
            "endpoint": "/v2/charts/rollingoption",
            "rows": int(len(frame)),
            "first_timestamp": (
                frame.index.min().isoformat() if not frame.empty else None
            ),
            "last_timestamp": (
                frame.index.max().isoformat() if not frame.empty else None
            ),
            "gzip_sha256": hashlib.sha256(data_path.read_bytes()).hexdigest(),
            "raw_fields_preserved": list(OPTION_COLUMNS),
            "historical_only": True,
            "empty_response_confirmations": int(empty_response_confirmations),
        }
        _immutable_write(
            metadata_path,
            (json.dumps(metadata, indent=2, sort_keys=True) + "\n").encode(),
        )


class ImmutableEpisodeLabelStore:
    """Immutable per-candidate final rows; safe to resume after interruption."""

    def __init__(self, root: Path):
        self.root = Path(root)

    def path_for(self, plan: HistoricalOptionEpisodePlan) -> Path:
        day = plan.candidate.signal_time.strftime("%Y-%m-%d")
        safe_id = hashlib.sha256(plan.candidate.candidate_id.encode()).hexdigest()[:20]
        return (
            self.root
            / "labels"
            / "schema=2"
            / f"session={day}"
            / f"candidate={safe_id}"
            / f"result_{plan.input_fingerprint[:24]}.json"
        )

    def load(self, plan: HistoricalOptionEpisodePlan) -> dict[str, Any] | None:
        path = self.path_for(plan)
        if not path.exists():
            return None
        row = json.loads(path.read_text(encoding="utf-8"))
        if row.get("_input_fingerprint") != plan.input_fingerprint:
            return None
        if row.get("label_engine_version") != plan.label_engine_version:
            return None
        raw_paths = row.get("raw_archive_paths_json")
        if raw_paths:
            try:
                paths = json.loads(raw_paths)
            except (TypeError, json.JSONDecodeError):
                raise ImmutableArchiveIntegrityError(
                    f"invalid raw path list in immutable label {path}"
                )
            try:
                stored_data_hashes = json.loads(
                    row["raw_archive_gzip_sha256_json"]
                )
                stored_metadata_hashes = json.loads(
                    row["raw_archive_metadata_sha256_json"]
                )
            except (KeyError, TypeError, json.JSONDecodeError) as exc:
                raise ImmutableArchiveIntegrityError(
                    "immutable label lacks bound raw-partition hashes; "
                    f"quarantine and rebuild exact label {path}"
                ) from exc
            archive = ImmutableOptionArchive(self.root)
            expected_requests: dict[str, HistoricalOptionRequest] = {}
            for offset in range(-3, 4):
                for request in requests_for_offset(plan, offset):
                    expected_path, _ = archive.paths_for(request)
                    expected_requests[
                        str(expected_path.resolve())
                    ] = request
            for item in paths:
                raw_path = Path(item)
                metadata_path = raw_path.with_suffix("").with_suffix(".json")
                if not raw_path.exists() or not metadata_path.exists():
                    raise ImmutableArchiveIntegrityError(
                        "immutable raw option partition is missing; "
                        f"raw={raw_path} metadata={metadata_path} "
                        f"label={path}"
                    )
                try:
                    metadata = json.loads(
                        metadata_path.read_text(encoding="utf-8")
                    )
                except (OSError, json.JSONDecodeError):
                    raise ImmutableArchiveIntegrityError(
                        "immutable raw option sidecar is unreadable; "
                        f"metadata={metadata_path} label={path}"
                    )
                expected_request = expected_requests.get(
                    str(raw_path.resolve())
                )
                if (
                    expected_request is None
                    or metadata.get("request")
                    != expected_request.to_dict()
                    or metadata.get("request_id")
                    != expected_request.request_id
                    or metadata.get("endpoint")
                    != "/v2/charts/rollingoption"
                    or metadata.get("historical_only") is not True
                ):
                    raise ImmutableArchiveIntegrityError(
                        "raw sidecar request/provenance does not match the "
                        f"episode plan; raw={raw_path} metadata={metadata_path} "
                        f"label={path}"
                    )
                if (
                    int(metadata.get("rows", -1)) == 0
                    and int(
                        metadata.get("empty_response_confirmations", 0)
                    )
                    < EMPTY_RESPONSE_CONFIRMATIONS
                ):
                    raise ImmutableArchiveIntegrityError(
                        "terminal empty raw partition lacks two independent "
                        f"confirmations; raw={raw_path} metadata={metadata_path} "
                        f"label={path}"
                    )
                expected = metadata.get("gzip_sha256")
                actual = hashlib.sha256(raw_path.read_bytes()).hexdigest()
                if not expected or expected != actual:
                    raise ImmutableArchiveIntegrityError(
                        "immutable raw option checksum mismatch; quarantine "
                        f"raw={raw_path}, metadata={metadata_path}, and "
                        f"label={path} before rebuilding"
                    )
                if stored_data_hashes.get(str(raw_path)) != actual:
                    raise ImmutableArchiveIntegrityError(
                        "label-bound raw checksum mismatch; quarantine "
                        f"raw={raw_path}, metadata={metadata_path}, and "
                        f"label={path} before rebuilding"
                    )
                metadata_hash = hashlib.sha256(
                    metadata_path.read_bytes()
                ).hexdigest()
                if (
                    stored_metadata_hashes.get(str(metadata_path))
                    != metadata_hash
                ):
                    raise ImmutableArchiveIntegrityError(
                        "label-bound sidecar checksum mismatch; quarantine "
                        f"raw={raw_path}, metadata={metadata_path}, and "
                        f"label={path} before rebuilding"
                    )
        return row

    def save(
        self,
        plan: HistoricalOptionEpisodePlan,
        row: Mapping[str, Any],
    ) -> Path:
        path = self.path_for(plan)
        payload = json_safe_row(row)
        payload["_input_fingerprint"] = plan.input_fingerprint
        payload.setdefault("label_engine_version", plan.label_engine_version)
        raw_paths = payload.get("raw_archive_paths_json")
        if raw_paths:
            try:
                paths = json.loads(raw_paths)
            except (TypeError, json.JSONDecodeError) as exc:
                raise ImmutableArchiveIntegrityError(
                    "cannot bind invalid raw path list to immutable label"
                ) from exc
            data_hashes: dict[str, str] = {}
            metadata_hashes: dict[str, str] = {}
            for item in paths:
                raw_path = Path(item)
                metadata_path = raw_path.with_suffix("").with_suffix(".json")
                if not raw_path.exists() or not metadata_path.exists():
                    raise ImmutableArchiveIntegrityError(
                        "cannot save label before raw partition and sidecar "
                        f"exist: raw={raw_path} metadata={metadata_path}"
                    )
                data_hashes[str(raw_path)] = hashlib.sha256(
                    raw_path.read_bytes()
                ).hexdigest()
                metadata_hashes[str(metadata_path)] = hashlib.sha256(
                    metadata_path.read_bytes()
                ).hexdigest()
            payload["raw_archive_gzip_sha256_json"] = _canonical_json(
                data_hashes
            )
            payload["raw_archive_metadata_sha256_json"] = _canonical_json(
                metadata_hashes
            )
            payload["option_path_integrity_bound_at_label_save"] = True
        _immutable_write(
            path,
            (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode(),
        )
        return path


def _event_value(event: object, *names: str, default: Any = None) -> Any:
    for name in names:
        if isinstance(event, Mapping) and name in event:
            return event[name]
        if hasattr(event, name):
            return getattr(event, name)
    return default


def historical_setup_candidate_id(event: Mapping[str, Any] | object) -> str:
    """Stable identity for one episode/setup/time/direction combination."""

    provided = _event_value(
        event,
        "setup_candidate_id",
        "candidate_id",
        "event_id",
        default=None,
    )
    if (
        provided is not None
        and not pd.isna(provided)
        and str(provided).strip()
    ):
        return str(provided).strip()
    episode = str(_event_value(event, "episode_id", default="") or "").strip()
    symbol = str(_event_value(event, "symbol", default="") or "").strip().upper()
    setup = str(
        _event_value(event, "setup_family", "source_setup", "setup", default="")
        or ""
    ).strip()
    direction = str(_event_value(event, "direction", default="") or "").strip().lower()
    raw_time = _event_value(event, "signal_time", "timestamp", default=None)
    parsed = pd.to_datetime(raw_time, errors="coerce")
    timestamp = (
        pd.Timestamp(parsed).isoformat()
        if not pd.isna(parsed)
        else str(raw_time or "")
    )
    identity = {
        "episode_id": episode,
        "symbol": symbol,
        "timestamp": timestamp,
        "setup": setup,
        "direction": direction,
    }
    digest = hashlib.sha256(_canonical_json(identity).encode()).hexdigest()[:16]
    prefix = episode or f"{symbol}|{timestamp}"
    return f"{prefix}|setup={setup}|direction={direction}|{digest}"


def normalize_moneyness_variant(value: object) -> str:
    """Return one of the two frozen, preregistered stock-option variants."""

    token = str(value).strip().upper().replace("-", "").replace("_", "")
    aliases = {
        "ATM": "ATM",
        "ATM0": "ATM",
        "ITM": "ITM1",
        "ITM1": "ITM1",
        "1ITM": "ITM1",
    }
    normalized = aliases.get(token)
    if normalized not in PREREGISTERED_MONEYNESS_VARIANTS:
        raise ValueError(
            "moneyness variant must be one of "
            f"{PREREGISTERED_MONEYNESS_VARIANTS}; got {value!r}"
        )
    return normalized


def label_config_for_moneyness(
    moneyness_variant: object,
    config: LongOptionLabelConfig | None = None,
) -> LongOptionLabelConfig:
    """Freeze both directional offsets while preserving other label gates."""

    variant = normalize_moneyness_variant(moneyness_variant)
    effective = config or LongOptionLabelConfig()
    if variant == "ATM":
        return replace(effective, call_entry_offset=0, put_entry_offset=0)
    return replace(effective, call_entry_offset=-1, put_entry_offset=1)


def historical_option_variant_candidate_id(
    event: Mapping[str, Any] | object,
    moneyness_variant: object,
) -> str:
    """Stable label identity for one setup and one preregistered strike rule."""

    base = historical_setup_candidate_id(event)
    variant = normalize_moneyness_variant(moneyness_variant)
    return f"{base}|moneyness={variant.lower()}"


def _declared_boolean(
    event: Mapping[str, Any] | object,
    name: str,
    *,
    default: bool,
) -> bool:
    raw = _event_value(event, name, default=None)
    if raw is None or pd.isna(raw):
        return bool(default)
    if isinstance(raw, str):
        token = raw.strip().lower()
        if token in {"1", "true", "yes", "y"}:
            return True
        if token in {"0", "false", "no", "n"}:
            return False
        raise ValueError(f"{name} has invalid boolean value {raw!r}")
    return bool(raw)


def strict_prior_contract_metadata_at(
    history: pd.DataFrame,
    *,
    symbol: str,
    event_date: date | pd.Timestamp,
    min_dte: int = 7,
    max_dte: int = 35,
    survive_through: date | pd.Timestamp | None = None,
) -> dict[str, Any] | None:
    """Resolve contract terms from a snapshot strictly before the session.

    ``daily_membership.parquet`` is reconstructed from end-of-day derivative
    bhavcopies.  Its same-session row is therefore unavailable at an intraday
    entry (and ``open_interest_gcd`` lot inference specifically uses EOD OI).
    Expiry activity and DTE are evaluated at the event day, while the source
    row is constrained to ``snapshot_date < event_day``.
    """

    required = {
        "date",
        "symbol",
        "nearest_expiry",
        "next_expiry",
        "far_expiry",
        "lot_size",
        "lot_source",
        "strike_interval",
    }
    missing = required.difference(history.columns)
    if missing:
        raise ValueError(f"membership history missing: {sorted(missing)}")
    if min_dte < 0 or max_dte < min_dte:
        raise ValueError("invalid DTE bounds")
    day = pd.Timestamp(event_date).normalize()
    survival_day = (
        day
        if survive_through is None
        else pd.Timestamp(survive_through).normalize()
    )
    if survival_day < day:
        raise ValueError("survive_through cannot precede the event session")
    dates = pd.to_datetime(history["date"], errors="coerce").dt.normalize()
    rows = history[
        history["symbol"].astype(str).str.upper().eq(str(symbol).upper())
        & dates.lt(day)
    ].copy()
    if rows.empty:
        return None
    rows["_snapshot_date"] = pd.to_datetime(
        rows["date"], errors="coerce"
    ).dt.normalize()
    current = rows.sort_values("_snapshot_date", kind="stable").iloc[-1]
    snapshot = pd.Timestamp(current["_snapshot_date"]).normalize()
    if snapshot >= day:
        raise AssertionError("membership snapshot is not strictly prior")

    listed: list[pd.Timestamp] = []
    for column in ("nearest_expiry", "next_expiry", "far_expiry"):
        value = pd.to_datetime(current.get(column), errors="coerce")
        if not pd.isna(value):
            listed.append(pd.Timestamp(value).normalize())
    active = sorted({expiry for expiry in listed if expiry >= day})
    chosen = next(
        (
            (code, expiry, int((expiry - day).days))
            for code, expiry in enumerate(active[:3], start=1)
            if (
                expiry >= survival_day
                and min_dte <= int((expiry - day).days) <= max_dte
            )
        ),
        None,
    )
    lot_size = pd.to_numeric(pd.Series([current["lot_size"]]), errors="coerce").iloc[0]
    strike_interval = pd.to_numeric(
        pd.Series([current["strike_interval"]]), errors="coerce"
    ).iloc[0]
    if (
        chosen is None
        or not np.isfinite(lot_size)
        or float(lot_size) <= 0
        or not np.isfinite(strike_interval)
        or float(strike_interval) <= 0
    ):
        return None
    expiry_code, chosen_expiry, dte = chosen
    return {
        "snapshot_date": snapshot,
        "front_expiry": active[0],
        "expiry": chosen_expiry,
        "expiry_code": int(expiry_code),
        "dte": int(dte),
        "lot_size": int(lot_size),
        "lot_source": str(current["lot_source"]),
        "strike_interval": float(strike_interval),
        "source_schema": str(current.get("source_schema", "")),
        "source_url": str(current.get("source_url", "")),
        "membership_cutoff_policy": "latest_snapshot_strictly_before_event_session",
        "snapshot_lag_calendar_days": int((day - snapshot).days),
        "contract_survival_required_through": survival_day,
    }


def _thesis_side(event: object) -> str | None:
    raw = _event_value(event, "thesis_side", "first_side", "selection_side")
    token = str(raw).strip().lower() if raw is not None else ""
    if token in {"gainer", "top", "gain", "call"}:
        return "gainer"
    if token in {"loser", "bottom", "loss", "put"}:
        return "loser"
    desired = str(_event_value(event, "desired_direction", default="")).lower()
    if desired == "call":
        return "gainer"
    if desired == "put":
        return "loser"
    return None


def _planning_status(
    event: object,
    *,
    status: str,
    reason: str,
    detail: str = "",
    moneyness_variant: str = "ITM1",
) -> dict[str, Any]:
    variant = normalize_moneyness_variant(moneyness_variant)
    effective_config = label_config_for_moneyness(variant)
    raw_signal_time = _event_value(
        event,
        "signal_time",
        "timestamp",
        default=None,
    )
    parsed_signal_time = pd.to_datetime(raw_signal_time, errors="coerce")
    raw_signal_complete = _event_value(
        event,
        "signal_complete_time",
        "entry_time",
        default=None,
    )
    parsed_signal_complete = pd.to_datetime(
        raw_signal_complete,
        errors="coerce",
    )
    if pd.isna(parsed_signal_complete) and not pd.isna(parsed_signal_time):
        parsed_signal_complete = (
            pd.Timestamp(parsed_signal_time)
            + pd.Timedelta(minutes=effective_config.signal_bar_minutes)
        )
    effective_cost = (
        historical_option_cost_model(parsed_signal_time)
        if not pd.isna(parsed_signal_time)
        else OptionCostModel()
    )
    provenance = {
        "setup_candidate_id": historical_setup_candidate_id(event),
        "episode_id": str(_event_value(event, "episode_id", default="") or ""),
        "symbol": str(_event_value(event, "symbol", default="") or ""),
        "signal_time": _json_scalar(parsed_signal_time),
        "signal_complete_time": _json_scalar(parsed_signal_complete),
        "moneyness_variant": variant,
        "label_engine_version": LABEL_ENGINE_VERSION,
        "cost_model_policy": COST_MODEL_POLICY,
        "label_config": asdict(effective_config),
        "cost_model": asdict(effective_cost),
        "fingerprint_scope": "planning_status_without_option_path",
    }
    status_fingerprint = hashlib.sha256(
        _canonical_json(provenance).encode()
    ).hexdigest()
    return {
        "candidate_id": historical_option_variant_candidate_id(event, variant),
        "setup_candidate_id": provenance["setup_candidate_id"],
        "moneyness_variant": variant,
        "episode_id": provenance["episode_id"],
        "symbol": str(_event_value(event, "symbol", default="") or ""),
        "signal_time": _event_value(event, "signal_time", "timestamp", default=pd.NaT),
        "setup": str(
            _event_value(event, "setup_family", "source_setup", "setup", default="")
            or ""
        ),
        "archive_status": status,
        "unavailable_reason": reason,
        "unavailable_detail": detail,
        "input_fingerprint": status_fingerprint,
        "fingerprint_scope": provenance["fingerprint_scope"],
        "label_engine_version": LABEL_ENGINE_VERSION,
        "cost_model_policy": COST_MODEL_POLICY,
        "label_config_json": _canonical_json(provenance["label_config"]),
        "cost_model_json": _canonical_json(provenance["cost_model"]),
        "historical_only": True,
        "orders_or_live_quotes_used": False,
    }


def plan_historical_option_episode(
    event: Mapping[str, Any] | object,
    *,
    membership_history: pd.DataFrame,
    underlying_1m: pd.DataFrame,
    signal_bar_minutes: int = 5,
    moneyness_variant: str = "ITM1",
    cost_model: OptionCostModel | None = None,
    label_config: LongOptionLabelConfig | None = None,
    require_exchange_session_calendar: bool = False,
) -> PlanOutcome:
    """Resolve causal entry time and point-in-time contract terms.

    Planning never queries option history.  It uses only the corrected episode,
    stored one-minute underlying bars, and historical instrument membership.
    """

    variant = normalize_moneyness_variant(moneyness_variant)
    effective_label_config = label_config_for_moneyness(
        variant,
        label_config,
    )
    symbol = str(_event_value(event, "symbol", default="") or "").strip().upper()
    setup = str(
        _event_value(event, "setup_family", "source_setup", "setup", default="") or ""
    ).strip()
    thesis = _thesis_side(event)
    raw_time = _event_value(event, "signal_time", "timestamp")
    try:
        signal_time = pd.Timestamp(raw_time)
    except Exception:
        signal_time = pd.NaT
    if not symbol or not setup or thesis is None or pd.isna(signal_time):
        return PlanOutcome(
            None,
            _planning_status(
                event,
                status="unavailable",
                reason="EVENT_FIELDS_INVALID",
                detail="symbol, setup, timestamp, and first-side thesis are required",
                moneyness_variant=variant,
            ),
        )
    effective_cost_model = cost_model or historical_option_cost_model(
        signal_time
    )
    declared_data_policy = _event_value(
        event,
        "policy_data_eligible",
        default=None,
    )
    if (
        require_exchange_session_calendar
        and (
            declared_data_policy is None
            or pd.isna(declared_data_policy)
        )
    ):
        return PlanOutcome(
            None,
            {
                **_planning_status(
                    event,
                    status="diagnostic_no_fetch",
                    reason="POLICY_DATA_ELIGIBILITY_MISSING_NO_FETCH",
                    detail=(
                        "validated setup ledger must declare a canonical "
                        "policy_data_eligible boolean"
                    ),
                    moneyness_variant=variant,
                ),
                "policy_data_eligible": False,
                "path_labeled": False,
                "eligible_for_model_selection": False,
                "failure_reason": "POLICY_DATA_ELIGIBILITY_MISSING_NO_FETCH",
            },
        )
    if (
        require_exchange_session_calendar
        and not isinstance(declared_data_policy, (bool, np.bool_))
    ):
        return PlanOutcome(
            None,
            {
                **_planning_status(
                    event,
                    status="diagnostic_no_fetch",
                    reason="POLICY_DATA_ELIGIBILITY_INVALID_NO_FETCH",
                    detail=(
                        "validated setup ledger must use a canonical boolean "
                        "policy_data_eligible value"
                    ),
                    moneyness_variant=variant,
                ),
                "policy_data_eligible": False,
                "path_labeled": False,
                "eligible_for_model_selection": False,
                "failure_reason": (
                    "POLICY_DATA_ELIGIBILITY_INVALID_NO_FETCH"
                ),
            },
        )
    try:
        policy_data_eligible = _declared_boolean(
            event,
            "policy_data_eligible",
            default=True,
        )
    except ValueError as exc:
        return PlanOutcome(
            None,
            {
                **_planning_status(
                    event,
                    status="diagnostic_no_fetch",
                    reason="POLICY_DATA_ELIGIBILITY_INVALID_NO_FETCH",
                    detail=str(exc),
                    moneyness_variant=variant,
                ),
                "policy_data_eligible": False,
                "path_labeled": False,
                "eligible_for_model_selection": False,
                "failure_reason": "POLICY_DATA_ELIGIBILITY_INVALID_NO_FETCH",
            },
        )
    if not policy_data_eligible:
        return PlanOutcome(
            None,
            {
                **_planning_status(
                    event,
                    status="diagnostic_no_fetch",
                    reason="POLICY_DATA_INELIGIBLE_NO_FETCH",
                    detail=(
                        "upstream NSE-validation quarantine marked this "
                        "setup's underlying data ineligible"
                    ),
                    moneyness_variant=variant,
                ),
                "policy_data_eligible": False,
                "path_labeled": False,
                "eligible_for_model_selection": False,
                "failure_reason": "POLICY_DATA_INELIGIBLE_NO_FETCH",
            },
        )
    required_holding_day: pd.Timestamp | None = None
    if require_exchange_session_calendar:
        raw_holding_date = _event_value(event, "holding_date", default=None)
        holding_date = pd.to_datetime(raw_holding_date, errors="coerce")
        if pd.isna(holding_date):
            return PlanOutcome(
                None,
                _planning_status(
                    event,
                    status="diagnostic_no_fetch",
                    reason="HOLDING_SESSION_CALENDAR_UNAVAILABLE_NO_FETCH",
                    detail="validated setup ledger must declare holding_date",
                    moneyness_variant=variant,
                ),
            )
        required_holding_day = pd.Timestamp(holding_date).normalize()
        if required_holding_day <= signal_time.normalize():
            return PlanOutcome(
                None,
                _planning_status(
                    event,
                    status="diagnostic_no_fetch",
                    reason="HOLDING_SESSION_CALENDAR_INVALID_NO_FETCH",
                    detail=(
                        f"entry={signal_time.date()} "
                        f"holding={required_holding_day.date()}"
                    ),
                    moneyness_variant=variant,
                ),
            )
    source_direction = str(
        _event_value(event, "direction", default="") or ""
    ).strip().lower()
    expected_direction = "call" if thesis == "gainer" else "put"
    declared_policy = _event_value(
        event, "policy_direction_eligible", default=None
    )
    if isinstance(declared_policy, str):
        policy_eligible = declared_policy.strip().lower() in {
            "1",
            "true",
            "yes",
        }
    elif declared_policy is None or pd.isna(declared_policy):
        policy_eligible = source_direction == expected_direction
    else:
        policy_eligible = bool(declared_policy)
    if (
        source_direction not in {"call", "put"}
        or source_direction != expected_direction
        or not policy_eligible
    ):
        reason = (
            "EVENT_DIRECTION_UNAVAILABLE_NO_FETCH"
            if source_direction not in {"call", "put"}
            else "POLICY_DIRECTION_MISMATCH_NO_FETCH"
        )
        return PlanOutcome(
            None,
            {
                **_planning_status(
                    event,
                    status="diagnostic_no_fetch",
                    reason=reason,
                    detail=(
                        f"frozen thesis requires {expected_direction}; "
                        f"event direction is {source_direction or 'missing'}; "
                        f"upstream eligible={policy_eligible}"
                    ),
                    moneyness_variant=variant,
                ),
                "thesis_side": thesis,
                "expected_direction": expected_direction,
                "source_event_direction": source_direction or None,
                "policy_direction_eligible": False,
                "path_labeled": False,
                "eligible_for_model_selection": False,
                "failure_reason": reason,
            },
        )
    raw_security = _event_value(event, "security_id")
    try:
        security_id = int(raw_security)
    except (TypeError, ValueError, OverflowError):
        return PlanOutcome(
            None,
            _planning_status(
                event,
                status="unavailable",
                reason="HISTORICAL_SECURITY_ID_UNAVAILABLE",
                detail="no point-in-time/retired security id was resolved",
                moneyness_variant=variant,
            ),
        )
    if security_id <= 0:
        return PlanOutcome(
            None,
            _planning_status(
                event,
                status="unavailable",
                reason="HISTORICAL_SECURITY_ID_UNAVAILABLE",
                detail=f"invalid security id {security_id}",
                moneyness_variant=variant,
            ),
        )
    metadata = strict_prior_contract_metadata_at(
        membership_history,
        symbol=symbol,
        event_date=signal_time,
        min_dte=0 if required_holding_day is not None else 7,
        survive_through=required_holding_day,
    )
    if metadata is None:
        return PlanOutcome(
            None,
            _planning_status(
                event,
                status="unavailable",
                reason="POINT_IN_TIME_CONTRACT_METADATA_UNAVAILABLE",
                detail=(
                    "no expiry survives the planned holding window within "
                    "35 DTE with historical lot/strike terms"
                ),
                moneyness_variant=variant,
            ),
        )
    required_underlying = {"open", "high", "low", "close"}
    if (
        not isinstance(underlying_1m, pd.DataFrame)
        or underlying_1m.empty
        or not required_underlying.issubset(underlying_1m.columns)
    ):
        return PlanOutcome(
            None,
            _planning_status(
                event,
                status="unavailable",
                reason="UNDERLYING_MINUTE_DATA_UNAVAILABLE",
                moneyness_variant=variant,
            ),
        )
    underlying = underlying_1m.copy()
    underlying.index = pd.DatetimeIndex(pd.to_datetime(underlying.index))
    underlying = underlying[~underlying.index.duplicated(keep="last")].sort_index()
    complete_raw = _event_value(
        event,
        "signal_complete_time",
        "entry_time",
        default=None,
    )
    expected_signal_complete = signal_time + pd.Timedelta(
        minutes=effective_label_config.signal_bar_minutes
    )
    if (
        require_exchange_session_calendar
        and (complete_raw is None or pd.isna(complete_raw))
    ):
        return PlanOutcome(
            None,
            _planning_status(
                event,
                status="diagnostic_no_fetch",
                reason="SIGNAL_COMPLETE_TIME_MISSING_NO_FETCH",
                detail=(
                    "strict historical planning requires the setup ledger's "
                    "explicit entry_time/signal_complete_time"
                ),
                moneyness_variant=variant,
            ),
        )
    signal_complete = (
        pd.Timestamp(complete_raw)
        if complete_raw is not None and not pd.isna(complete_raw)
        else expected_signal_complete
    )
    if (
        signal_complete != expected_signal_complete
        or signal_complete.normalize() != signal_time.normalize()
    ):
        return PlanOutcome(
            None,
            _planning_status(
                event,
                status=(
                    "diagnostic_no_fetch"
                    if require_exchange_session_calendar
                    else "unavailable"
                ),
                reason="SIGNAL_COMPLETE_TIME_INCONSISTENT_NO_FETCH",
                detail=(
                    f"signal={signal_time}, declared_complete="
                    f"{signal_complete}, expected={expected_signal_complete}"
                ),
                moneyness_variant=variant,
            ),
        )
    same_day = underlying.index.normalize() == signal_complete.normalize()
    prior = underlying.index[same_day & (underlying.index < signal_complete)]
    entry_not_before = signal_complete + pd.Timedelta(
        minutes=effective_label_config.minimum_entry_latency_minutes
    )
    entries = underlying.index[
        same_day & (underlying.index >= entry_not_before)
    ]
    if prior.empty or entries.empty:
        return PlanOutcome(
            None,
            _planning_status(
                event,
                status="unavailable",
                reason="CAUSAL_UNDERLYING_ENTRY_UNAVAILABLE",
                detail="needs a completed prior minute and a same-session entry minute",
                moneyness_variant=variant,
            ),
        )
    prior_time = pd.Timestamp(prior[-1])
    entry_time = pd.Timestamp(entries[0])
    entry_delay = entry_time - signal_complete
    if (
        (signal_complete - prior_time) > pd.Timedelta(minutes=2)
        or entry_delay
        < pd.Timedelta(
            minutes=effective_label_config.minimum_entry_latency_minutes
        )
        or entry_delay
        > pd.Timedelta(
            minutes=effective_label_config.max_entry_delay_minutes
        )
    ):
        return PlanOutcome(
            None,
            _planning_status(
                event,
                status="unavailable",
                reason="CAUSAL_UNDERLYING_ENTRY_STALE",
                detail=f"prior={prior_time}, entry={entry_time}, complete={signal_complete}",
                moneyness_variant=variant,
            ),
        )
    delay_times = pd.date_range(
        signal_complete,
        entry_time - pd.Timedelta(minutes=1),
        freq="min",
    )
    delay_frame = underlying.reindex(delay_times)
    delay_numeric = delay_frame.loc[
        :, ["open", "high", "low", "close"]
    ].apply(pd.to_numeric, errors="coerce")
    delay_finite = np.isfinite(
        delay_numeric.to_numpy(dtype=float)
    ).all(axis=1)
    delay_valid = (
        delay_finite
        & delay_numeric["open"].gt(0).to_numpy()
        & delay_numeric["close"].gt(0).to_numpy()
        & delay_numeric["high"]
        .ge(delay_numeric[["open", "close"]].max(axis=1))
        .to_numpy()
        & delay_numeric["low"]
        .le(delay_numeric[["open", "close"]].min(axis=1))
        .to_numpy()
        & delay_numeric["high"].ge(delay_numeric["low"]).to_numpy()
    )
    if len(delay_frame) != len(delay_times) or not delay_valid.all():
        return PlanOutcome(
            None,
            _planning_status(
                event,
                status=(
                    "diagnostic_no_fetch"
                    if require_exchange_session_calendar
                    else "unavailable"
                ),
                reason="UNDERLYING_ENTRY_DELAY_INVALID_NO_FETCH",
                detail=(
                    "the completed underlying minute between decision and "
                    "the latency-corrected entry is missing or invalid"
                ),
                moneyness_variant=variant,
            ),
        )
    raw_structure_stop = _event_value(event, "structure_stop", default=None)
    structure_stop = (
        None
        if raw_structure_stop is None or pd.isna(raw_structure_stop)
        else float(raw_structure_stop)
    )
    delay_stop_breached = bool(
        structure_stop is not None
        and np.isfinite(structure_stop)
        and (
            delay_numeric["low"].le(structure_stop).any()
            if expected_direction == "call"
            else delay_numeric["high"].ge(structure_stop).any()
        )
    )
    if delay_stop_breached:
        return PlanOutcome(
            None,
            _planning_status(
                event,
                status=(
                    "diagnostic_no_fetch"
                    if require_exchange_session_calendar
                    else "unavailable"
                ),
                reason="STRUCTURE_STOP_BREACHED_BEFORE_ENTRY_NO_FETCH",
                detail=(
                    "underlying structure stop breached during the mandatory "
                    "one-minute decision-to-entry latency"
                ),
                moneyness_variant=variant,
            ),
        )
    if require_exchange_session_calendar:
        assert required_holding_day is not None
        holding_day = required_holding_day
        sessions = pd.DatetimeIndex(
            [entry_time.normalize(), holding_day]
        )
        expected_underlying = pd.date_range(
            signal_complete,
            entry_time.normalize() + pd.Timedelta(hours=15, minutes=29),
            freq="min",
        ).append(
            pd.date_range(
                holding_day + pd.Timedelta(hours=9, minutes=15),
                holding_day + pd.Timedelta(hours=15, minutes=15),
                freq="min",
            )
        )
        missing_underlying = expected_underlying.difference(underlying.index)
        if len(missing_underlying):
            return PlanOutcome(
                None,
                {
                    **_planning_status(
                        event,
                        status="diagnostic_no_fetch",
                        reason="UNDERLYING_HOLDING_PATH_INCOMPLETE_NO_FETCH",
                        detail=(
                            f"missing {len(missing_underlying)}/"
                            f"{len(expected_underlying)} expected one-minute bars"
                        ),
                        moneyness_variant=variant,
                    ),
                    "policy_data_eligible": False,
                    "expected_underlying_bar_count": len(expected_underlying),
                    "missing_underlying_bar_count": len(missing_underlying),
                    "path_labeled": False,
                    "eligible_for_model_selection": False,
                    "failure_reason": (
                        "UNDERLYING_HOLDING_PATH_INCOMPLETE_NO_FETCH"
                    ),
                },
            )
        expected_frame = underlying.reindex(expected_underlying)
        expected_ohlc = expected_frame.loc[
            :, ["open", "high", "low", "close"]
        ].apply(pd.to_numeric, errors="coerce")
        finite = np.isfinite(expected_ohlc.to_numpy(dtype=float)).all(axis=1)
        valid_ohlc = (
            finite
            & expected_ohlc["open"].gt(0).to_numpy()
            & expected_ohlc["close"].gt(0).to_numpy()
            & expected_ohlc["high"]
            .ge(expected_ohlc[["open", "close"]].max(axis=1))
            .to_numpy()
            & expected_ohlc["low"]
            .le(expected_ohlc[["open", "close"]].min(axis=1))
            .to_numpy()
            & expected_ohlc["high"].ge(expected_ohlc["low"]).to_numpy()
        )
        invalid_underlying = int((~valid_ohlc).sum())
        if invalid_underlying:
            return PlanOutcome(
                None,
                {
                    **_planning_status(
                        event,
                        status="diagnostic_no_fetch",
                        reason="UNDERLYING_HOLDING_OHLC_INVALID_NO_FETCH",
                        detail=(
                            f"{invalid_underlying}/{len(expected_ohlc)} "
                            "expected bars have non-finite or inconsistent OHLC"
                        ),
                        moneyness_variant=variant,
                    ),
                    "policy_data_eligible": False,
                    "expected_underlying_bar_count": len(expected_ohlc),
                    "invalid_underlying_bar_count": invalid_underlying,
                    "path_labeled": False,
                    "eligible_for_model_selection": False,
                    "failure_reason": (
                        "UNDERLYING_HOLDING_OHLC_INVALID_NO_FETCH"
                    ),
                },
            )
    else:
        sessions = pd.DatetimeIndex(
            underlying.index[
                underlying.index.normalize() >= entry_time.normalize()
            ].normalize().unique()
        ).sort_values()
        if len(sessions) < 2:
            return PlanOutcome(
                None,
                _planning_status(
                    event,
                    status="censored",
                    reason="SECOND_HOLDING_SESSION_UNAVAILABLE",
                    detail="two-session outcome cannot yet be fully observed",
                    moneyness_variant=variant,
                ),
            )
    end_exclusive = (sessions[1] + pd.Timedelta(days=1)).date()
    expiry = pd.Timestamp(metadata["expiry"]).normalize()
    if expiry < sessions[1]:
        return PlanOutcome(
            None,
            _planning_status(
                event,
                status="unavailable",
                reason="CONTRACT_EXPIRES_BEFORE_HOLDING_WINDOW_END",
                moneyness_variant=variant,
            ),
        )
    metadata = {
        **dict(metadata),
        "entry_session": sessions[0],
        "second_holding_session": sessions[1],
        "holding_session_source": (
            "validated_setup_ledger_holding_date"
            if require_exchange_session_calendar
            else "observed_underlying_sessions"
        ),
        "time_exit_execution": (
            "close_of_15:15_minute_bar_approximately_15:16"
        ),
    }

    episode_id = str(_event_value(event, "episode_id", default="") or "")
    explicit_features = _event_value(event, "features", default={})
    if isinstance(explicit_features, Mapping):
        features = dict(explicit_features)
    else:
        features = {}
    for feature_name in CAUSAL_SETUP_FEATURE_COLUMNS:
        feature_value = _event_value(event, feature_name, default=None)
        if feature_value is not None and not pd.isna(feature_value):
            features.setdefault(feature_name, feature_value)

    path_cutoff = sessions[1] + pd.Timedelta(hours=15, minutes=15)
    path_for_hash = underlying[
        (underlying.index >= signal_complete)
        & (underlying.index <= path_cutoff)
    ].loc[:, ["high", "low"]]
    underlying_path_fingerprint = hashlib.sha256(
        pd.util.hash_pandas_object(
            path_for_hash,
            index=True,
        ).to_numpy(dtype=np.uint64).tobytes()
    ).hexdigest()
    canonical_event = {
        "episode_id": episode_id,
        "symbol": symbol,
        "security_id": security_id,
        "signal_time": signal_time.isoformat(),
        "signal_complete": signal_complete.isoformat(),
        "setup": setup,
        "thesis_side": thesis,
        "source_event_direction": source_direction,
        "policy_data_eligible": policy_data_eligible,
        "moneyness_variant": variant,
        "label_engine_version": LABEL_ENGINE_VERSION,
        "label_config": asdict(effective_label_config),
        "cost_model": asdict(effective_cost_model),
        "structure_stop": _event_value(event, "structure_stop"),
        "entry_not_before": entry_not_before.isoformat(),
        "minimum_entry_latency_minutes": (
            effective_label_config.minimum_entry_latency_minutes
        ),
        "underlying_entry_time": entry_time.isoformat(),
        "underlying_entry_open": float(underlying.loc[entry_time, "open"]),
        "prior_underlying_time": prior_time.isoformat(),
        "prior_underlying_close": float(underlying.loc[prior_time, "close"]),
        "second_holding_session": sessions[1].isoformat(),
        "underlying_path_fingerprint": underlying_path_fingerprint,
        "causal_features": {
            key: _json_scalar(value) for key, value in features.items()
        },
        "contract_metadata": {
            key: _json_scalar(value) for key, value in metadata.items()
        },
    }
    fingerprint = hashlib.sha256(_canonical_json(canonical_event).encode()).hexdigest()
    setup_candidate_id = historical_setup_candidate_id(event)
    candidate_id = historical_option_variant_candidate_id(event, variant)
    raw_stop = _event_value(event, "structure_stop")
    stop = None if raw_stop is None or pd.isna(raw_stop) else float(raw_stop)
    candidate = OptionLabelCandidate(
        candidate_id=candidate_id,
        symbol=symbol,
        signal_time=signal_time,
        signal_complete_time=signal_complete,
        thesis_side=thesis,
        setup=setup,
        structure_stop=stop,
        declared_direction=source_direction or None,
        features=dict(features),
    )
    plan = HistoricalOptionEpisodePlan(
        candidate=candidate,
        security_id=security_id,
        underlying_entry_time=entry_time,
        underlying_entry_open=float(underlying.loc[entry_time, "open"]),
        prior_underlying_time=prior_time,
        prior_underlying_close=float(underlying.loc[prior_time, "close"]),
        request_start=entry_time.date(),
        request_end_exclusive=end_exclusive,
        contract_metadata=dict(metadata),
        source_event_direction=source_direction or None,
        underlying_path_fingerprint=underlying_path_fingerprint,
        input_fingerprint=fingerprint,
        moneyness_variant=variant,
        episode_id=episode_id,
        label_engine_version=LABEL_ENGINE_VERSION,
        label_config=asdict(effective_label_config),
        cost_model=asdict(effective_cost_model),
    )
    return PlanOutcome(
        plan,
        {
            **_planning_status(
                event,
                status="planned",
                reason="NONE",
                moneyness_variant=variant,
            ),
            "candidate_id": candidate_id,
            "setup_candidate_id": setup_candidate_id,
            "moneyness_variant": variant,
            "policy_data_eligible": True,
            "option_type": plan.option_type,
            "entry_offset": plan.entry_offset,
            "underlying_entry_time": entry_time,
            "contract_expiry": expiry,
            "expiry_code": int(metadata["expiry_code"]),
            "lot_size": int(metadata["lot_size"]),
            "strike_interval": float(metadata["strike_interval"]),
            "input_fingerprint": fingerprint,
        },
    )


def requests_for_offset(
    plan: HistoricalOptionEpisodePlan,
    offset: int,
) -> tuple[HistoricalOptionRequest, ...]:
    """Return request segments that keep one expiry across a front-expiry roll."""

    start = plan.request_start
    end = plan.request_end_exclusive
    front = pd.Timestamp(plan.contract_metadata["front_expiry"]).date()
    expiry = pd.Timestamp(plan.contract_metadata["expiry"]).date()
    code = int(plan.contract_metadata["expiry_code"])
    transition = front + pd.Timedelta(days=1)
    transition_date = pd.Timestamp(transition).date()
    segments: list[tuple[date, date, int]] = []
    if code > 1 and start < transition_date < end:
        segments.append((start, transition_date, code))
        segments.append((transition_date, end, code - 1))
    elif code > 1 and start >= transition_date:
        segments.append((start, end, code - 1))
    else:
        segments.append((start, end, code))
    return tuple(
        HistoricalOptionRequest(
            security_id=plan.security_id,
            from_date=segment_start,
            to_date=segment_end,
            option_type=plan.option_type,
            offset=int(offset),
            expiry_code=int(segment_code),
            contract_expiry=expiry,
        )
        for segment_start, segment_end, segment_code in segments
        if segment_start < segment_end
    )


def _fetch_offsets(
    plan: HistoricalOptionEpisodePlan,
    offsets: tuple[int, ...],
    *,
    source: HistoricalRollingOptionSource,
    archive: ImmutableOptionArchive,
) -> tuple[RollingOptionPanel, list[str], int]:
    frames: dict[tuple[str, int], pd.DataFrame] = {}
    paths: list[str] = []
    cache_hits = 0
    for offset in sorted(set(int(value) for value in offsets)):
        pieces: list[pd.DataFrame] = []
        for request in requests_for_offset(plan, offset):
            result = archive.get_or_fetch(request, source)
            pieces.append(result.frame)
            paths.append(str(result.path))
            cache_hits += int(result.from_cache)
        nonempty = [piece for piece in pieces if not piece.empty]
        if nonempty:
            combined = pd.concat(nonempty).sort_index()
            combined = combined[~combined.index.duplicated(keep="last")]
        else:
            combined = pd.DataFrame(columns=list(OPTION_COLUMNS))
        frames[(plan.option_type, offset)] = combined
    return RollingOptionPanel(frames), paths, cache_hits


def _merge_panels(*panels: RollingOptionPanel) -> RollingOptionPanel:
    frames: dict[tuple[str, int], pd.DataFrame] = {}
    for panel in panels:
        for key, frame in panel.frames.items():
            if key not in frames or frames[key].empty:
                frames[key] = frame
            elif not frame.empty:
                merged = pd.concat([frames[key], frame]).sort_index()
                frames[key] = merged[~merged.index.duplicated(keep="last")]
    return RollingOptionPanel(frames)


def _empty_panel_label(
    plan: HistoricalOptionEpisodePlan,
    underlying_1m: pd.DataFrame,
    *,
    cost_model: OptionCostModel | None,
    label_config: LongOptionLabelConfig | None,
) -> dict[str, Any]:
    return label_fixed_strike_long_option(
        plan.candidate,
        RollingOptionPanel({}),
        underlying_1m,
        contract_metadata=plan.contract_metadata,
        cost_model=cost_model,
        exit_cost_model_for_date=historical_option_cost_model,
        config=label_config,
    )


def _label_config_for_plan(
    plan: HistoricalOptionEpisodePlan,
    config: LongOptionLabelConfig | None,
) -> LongOptionLabelConfig:
    """Bind the pure labeler to the plan's preregistered entry bucket."""

    effective = label_config_for_moneyness(plan.moneyness_variant, config)
    planned = dict(plan.label_config or {})
    if planned and asdict(effective) != planned:
        raise ValueError(
            "label config differs from the immutable episode-plan fingerprint"
        )
    return effective


def _annotate_episode_label(
    plan: HistoricalOptionEpisodePlan,
    row: dict[str, Any],
) -> dict[str, Any]:
    """Attach stable setup/variant identity to every terminal or pause row."""

    setup_candidate_id = plan.candidate.candidate_id.rsplit(
        "|moneyness=",
        1,
    )[0]
    row.update(
        {
            "candidate_id": plan.candidate.candidate_id,
            "setup_candidate_id": setup_candidate_id,
            "episode_id": plan.episode_id,
            "moneyness_variant": plan.moneyness_variant,
            "entry_offset": plan.entry_offset,
            "contract_expiry": plan.contract_metadata.get("expiry"),
            "expiry_code_at_entry": int(
                plan.contract_metadata["expiry_code"]
            ),
            "request_crosses_front_expiry": (
                plan.request_crosses_front_expiry
            ),
            "policy_data_eligible": True,
            "policy_direction_eligible": True,
            "source_event_direction": plan.source_event_direction,
            "input_fingerprint": plan.input_fingerprint,
            "fingerprint_scope": "full_option_path",
            "label_engine_version": plan.label_engine_version,
            "cost_model_policy": COST_MODEL_POLICY,
            "label_config_json": _canonical_json(plan.label_config or {}),
            "cost_model_json": _canonical_json(plan.cost_model or {}),
            "historical_only": True,
            "orders_or_live_quotes_used": False,
        }
    )
    return row


def _fetch_failure_status(reason: str) -> str:
    return (
        "paused_request_budget"
        if reason == "NETWORK_REQUEST_BUDGET_EXHAUSTED"
        else "paused_authentication"
        if reason == "OPTION_ARCHIVE_AUTHENTICATION_PAUSE"
        else "paused_rate_limit"
        if reason == "OPTION_ARCHIVE_RATE_LIMIT_PAUSE"
        else "paused_request_configuration"
        if reason == "OPTION_ARCHIVE_REQUEST_CONFIGURATION_PAUSE"
        else "paused_archive_backfill"
        if reason == "OPTION_ARCHIVE_RECENT_WINDOW_PAUSE"
        else "retryable_unavailable"
    )


def acquire_and_label_historical_option(
    plan: HistoricalOptionEpisodePlan,
    *,
    underlying_1m: pd.DataFrame,
    source: HistoricalRollingOptionSource,
    archive: ImmutableOptionArchive,
    cost_model: OptionCostModel | None = None,
    label_config: LongOptionLabelConfig | None = None,
) -> dict[str, Any]:
    """Run adaptive two-pass acquisition and return one explicit label row."""

    effective_label_config = _label_config_for_plan(plan, label_config)
    planned_cost_model = dict(plan.cost_model or {})
    effective_cost_model = (
        cost_model
        if cost_model is not None
        else OptionCostModel(**planned_cost_model)
        if planned_cost_model
        else OptionCostModel()
    )
    if planned_cost_model and asdict(effective_cost_model) != planned_cost_model:
        raise ValueError(
            "cost model differs from the immutable episode-plan fingerprint"
        )
    if plan.label_engine_version != LABEL_ENGINE_VERSION:
        raise ValueError(
            "label engine version differs from the immutable episode plan"
        )
    raw_paths: list[str] = []
    cache_hits = 0
    try:
        base, paths, hits = _fetch_offsets(
            plan,
            (plan.entry_offset,),
            source=source,
            archive=archive,
        )
        raw_paths.extend(paths)
        cache_hits += hits
    except HistoricalOptionFetchError as exc:
        row = _empty_panel_label(
            plan,
            underlying_1m,
            cost_model=effective_cost_model,
            label_config=effective_label_config,
        )
        row.update(
            {
                "archive_status": _fetch_failure_status(exc.reason),
                "unavailable_reason": exc.reason,
                "unavailable_detail": exc.detail,
                "failed_request_id": exc.request_id,
                "raw_archive_paths_json": json.dumps(raw_paths),
                "archive_cache_hits": cache_hits,
                "historical_only": True,
                "orders_or_live_quotes_used": False,
            }
        )
        return _annotate_episode_label(plan, row)

    if not any(not frame.empty for frame in base.frames.values()):
        row = _empty_panel_label(
            plan,
            underlying_1m,
            cost_model=effective_cost_model,
            label_config=effective_label_config,
        )
        row.update(
            {
                "archive_status": "unavailable",
                "unavailable_reason": "BASE_OPTION_ARCHIVE_EMPTY",
                "unavailable_detail": (
                    "archive returned no base relative-bucket rows; this may "
                    "include retired/unavailable underlying ids"
                ),
                "raw_archive_paths_json": json.dumps(raw_paths),
                "archive_cache_hits": cache_hits,
                "historical_only": True,
                "orders_or_live_quotes_used": False,
            }
        )
        return _annotate_episode_label(plan, row)

    need = required_offsets_for_fixed_strike(
        base,
        option_type=plan.option_type,
        entry_offset=plan.entry_offset,
        signal_complete=(
            plan.candidate.signal_complete_time
            or plan.candidate.signal_time + pd.Timedelta(minutes=5)
        ),
        strike_interval=float(plan.contract_metadata["strike_interval"]),
        max_offset=3,
        minimum_entry_latency_minutes=(
            effective_label_config.minimum_entry_latency_minutes
        ),
    )
    if need is None:
        row = label_fixed_strike_long_option(
            plan.candidate,
            base,
            underlying_1m,
            contract_metadata=plan.contract_metadata,
            cost_model=effective_cost_model,
            exit_cost_model_for_date=historical_option_cost_model,
            config=effective_label_config,
        )
        row.update(
            {
                "archive_status": "unavailable",
                "unavailable_reason": "CAUSAL_ENTRY_STRIKE_UNAVAILABLE",
                "unavailable_detail": (
                    "base archive lacks the pre-entry/entry observations needed "
                    "to freeze an actual strike"
                ),
                "raw_archive_paths_json": json.dumps(raw_paths),
                "archive_cache_hits": cache_hits,
                "historical_only": True,
                "orders_or_live_quotes_used": False,
            }
        )
        return _annotate_episode_label(plan, row)

    extras = tuple(
        offset
        for offset in need.required_offsets
        if offset != plan.entry_offset
    )
    panel = base
    if extras:
        try:
            extra_panel, paths, hits = _fetch_offsets(
                plan,
                extras,
                source=source,
                archive=archive,
            )
            raw_paths.extend(paths)
            cache_hits += hits
            panel = _merge_panels(base, extra_panel)
        except HistoricalOptionFetchError as exc:
            row = label_fixed_strike_long_option(
                plan.candidate,
                base,
                underlying_1m,
                contract_metadata=plan.contract_metadata,
                cost_model=effective_cost_model,
                exit_cost_model_for_date=historical_option_cost_model,
                config=effective_label_config,
            )
            row.update(
                {
                    "archive_status": _fetch_failure_status(exc.reason),
                    "unavailable_reason": (
                        exc.reason
                        if exc.reason
                        in {
                            "NETWORK_REQUEST_BUDGET_EXHAUSTED",
                            "OPTION_ARCHIVE_AUTHENTICATION_PAUSE",
                            "OPTION_ARCHIVE_RATE_LIMIT_PAUSE",
                            "OPTION_ARCHIVE_REQUEST_CONFIGURATION_PAUSE",
                            "OPTION_ARCHIVE_RECENT_WINDOW_PAUSE",
                        }
                        else "FIXED_STRIKE_PATH_REQUEST_FAILED"
                    ),
                    "unavailable_detail": exc.detail,
                    "failed_request_id": exc.request_id,
                    "actual_strike": float(need.strike),
                    "required_offsets_json": json.dumps(need.required_offsets),
                    "raw_archive_paths_json": json.dumps(raw_paths),
                    "archive_cache_hits": cache_hits,
                    "historical_only": True,
                    "orders_or_live_quotes_used": False,
                }
            )
            return _annotate_episode_label(plan, row)

    label = label_fixed_strike_long_option(
        plan.candidate,
        panel,
        underlying_1m,
        contract_metadata=plan.contract_metadata,
        cost_model=effective_cost_model,
        exit_cost_model_for_date=historical_option_cost_model,
        config=effective_label_config,
    )
    unavailable = (
        "FIXED_STRIKE_OUTSIDE_ARCHIVE_WINDOW"
        if need.outside_available_window
        else "NONE"
    )
    label.update(
        {
            "archive_status": (
                "unavailable" if need.outside_available_window else "complete"
            ),
            "unavailable_reason": unavailable,
            "unavailable_detail": (
                "actual strike moved outside Dhan stock-option ATM +/- 3"
                if need.outside_available_window
                else ""
            ),
            "adaptive_passes": 2 if extras else 1,
            "actual_strike": float(need.strike),
            "causal_underlying_atm_strike": plan.causal_atm_strike,
            "causal_expected_entry_strike": plan.causal_expected_strike,
            "archive_vs_causal_strike_difference": (
                float(need.strike) - plan.causal_expected_strike
            ),
            "required_offsets_json": json.dumps(need.required_offsets),
            "outside_archive_offset_window": bool(need.outside_available_window),
            "raw_archive_paths_json": json.dumps(sorted(set(raw_paths))),
            "raw_archive_partition_count": len(set(raw_paths)),
            "archive_cache_hits": cache_hits,
            "source_event_direction": plan.source_event_direction,
            "underlying_entry_time_planned": plan.underlying_entry_time,
            "underlying_entry_open_planned": plan.underlying_entry_open,
            "point_in_time_contract_snapshot": plan.contract_metadata.get(
                "snapshot_date"
            ),
            "input_fingerprint": plan.input_fingerprint,
            "historical_only": True,
            "orders_or_live_quotes_used": False,
        }
    )
    return _annotate_episode_label(plan, label)
