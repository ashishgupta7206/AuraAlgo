"""Selection-neutral, fixed-contract labels for historical mover setups.

The functions in this module are deliberately offline and pure: callers supply
the already-fetched rolling option panel and one-minute underlying candles.
There are no broker, order, credential, or network imports.

Every candidate produces one row.  Market-data, liquidity, and risk failures
are represented by one deterministic ``failure_reason`` plus independent
diagnostic flags; candidates are never silently dropped.  Gross option-path
labels are kept separate from transaction-cost scenarios so that a different
historical fee or slippage model can be applied without rerunning the path.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Mapping

import numpy as np
import pandas as pd

from .option_costs import OptionCostModel
from .option_history import HistoricalOptionBar, RollingOptionPanel
from .option_mover import SetupEvent, simulate_long_option


NO_FAILURE = "NONE"


@dataclass(frozen=True)
class OptionLabelCandidate:
    """One setup to label, independently of any model-selection decision."""

    candidate_id: str
    symbol: str
    signal_time: pd.Timestamp
    thesis_side: str
    setup: str
    structure_stop: float | None
    signal_complete_time: pd.Timestamp | None = None
    declared_direction: str | None = None
    features: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class LongOptionLabelConfig:
    """Causal entry, liquidity, risk, and data-quality gates."""

    signal_bar_minutes: int = 5
    call_entry_offset: int = -1
    put_entry_offset: int = 1
    max_selection_age_minutes: int = 2
    minimum_entry_latency_minutes: int = 1
    max_entry_delay_minutes: int = 1
    latency_stress_additional_minutes: int = 1
    minimum_pre_entry_volume: float = 1_000.0
    minimum_pre_entry_oi: float = 5_000.0
    maximum_risk_per_lot_rupees: float = 10_000.0
    minimum_fixed_path_coverage: float = 1.0
    option_tick_size: float = 0.05

    def __post_init__(self) -> None:
        if self.signal_bar_minutes < 1:
            raise ValueError("signal_bar_minutes must be positive")
        if self.max_selection_age_minutes < 1:
            raise ValueError("max_selection_age_minutes must be positive")
        if self.minimum_entry_latency_minutes != 1:
            raise ValueError(
                "minimum_entry_latency_minutes is preregistered at one"
            )
        if self.max_entry_delay_minutes != 1:
            raise ValueError(
                "max_entry_delay_minutes is preregistered at one"
            )
        if self.latency_stress_additional_minutes != 1:
            raise ValueError(
                "latency_stress_additional_minutes is preregistered at one"
            )
        if self.minimum_pre_entry_volume < 0 or self.minimum_pre_entry_oi < 0:
            raise ValueError("liquidity thresholds cannot be negative")
        if self.maximum_risk_per_lot_rupees <= 0:
            raise ValueError("maximum_risk_per_lot_rupees must be positive")
        if not 0 < self.minimum_fixed_path_coverage <= 1:
            raise ValueError("minimum_fixed_path_coverage must be in (0, 1]")
        if self.option_tick_size < 0:
            raise ValueError("option_tick_size cannot be negative")


FAILURE_PRIORITY = (
    "INVALID_CANDIDATE",
    "THESIS_DIRECTION_MISMATCH",
    "OPTION_PANEL_EMPTY",
    "PRE_ENTRY_OPTION_BAR_MISSING",
    "PRE_ENTRY_OPTION_BAR_STALE",
    "STRIKE_SELECTION_BAR_MISSING",
    "STRIKE_SELECTION_BAR_INVALID",
    "ENTRY_MINUTE_MISSING",
    "ENTRY_DELAY_EXCEEDED",
    "UNDERLYING_ENTRY_DELAY_WINDOW_MISSING",
    "UNDERLYING_ENTRY_DELAY_WINDOW_INVALID",
    "STRUCTURE_STOP_BREACHED_BEFORE_ENTRY",
    "FIXED_STRIKE_ENTRY_MISSING",
    "FIXED_STRIKE_ENTRY_INVALID",
    "ENTRY_PREMIUM_INVALID",
    "FIXED_STRIKE_PATH_MISSING",
    "FIXED_STRIKE_PATH_COVERAGE_LOW",
    "OPTION_PATH_INCOMPLETE",
    "UNDERLYING_PATH_MISSING",
    "UNDERLYING_PATH_INCOMPLETE",
    "UNDERLYING_PATH_INVALID",
    "STRUCTURE_STOP_MISSING",
    "LOT_SIZE_MISSING",
    "LOT_SIZE_INVALID",
    "PRE_ENTRY_VOLUME_LOW",
    "PRE_ENTRY_OI_LOW",
    "RISK_PER_LOT_EXCEEDED",
)


def recompute_long_option_cost_stresses(
    entry_premium: float,
    exit_premium: float,
    lot_size: int,
    *,
    cost_model: OptionCostModel | None = None,
    exit_cost_model: OptionCostModel | None = None,
    tick_size: float = 0.05,
) -> dict[str, float]:
    """Return independently recomputable transaction-cost deductions.

    ``base`` is the supplied cost model's round trip. ``1p5x`` and ``2x`` are
    explicit multiples of that all-in result. ``tick_stress`` moves the buy
    one tick higher and the sell one tick lower, recomputes statutory/broker
    costs at those prices, and adds the adverse execution-price drag.  All
    returned amounts are positive deductions from the raw gross P&L.
    """

    entry = float(entry_premium)
    exit_ = float(exit_premium)
    quantity = int(lot_size)
    tick = float(tick_size)
    if not np.isfinite(entry) or entry <= 0:
        raise ValueError("entry_premium must be finite and positive")
    if not np.isfinite(exit_) or exit_ < 0:
        raise ValueError("exit_premium must be finite and non-negative")
    if quantity <= 0:
        raise ValueError("lot_size must be positive")
    if not np.isfinite(tick) or tick < 0:
        raise ValueError("tick_size must be finite and non-negative")

    entry_model = cost_model or OptionCostModel()
    exit_model = exit_cost_model or entry_model
    base = float(
        entry_model.order_cost(entry, quantity, "buy")
        + exit_model.order_cost(exit_, quantity, "sell")
    )
    stressed_entry = entry + tick
    stressed_exit = max(exit_ - tick, 0.0)
    tick_transaction = float(
        entry_model.order_cost(stressed_entry, quantity, "buy")
        + exit_model.order_cost(stressed_exit, quantity, "sell")
    )
    execution_drag = float(
        ((stressed_entry - entry) + (exit_ - stressed_exit)) * quantity
    )
    tick_total = tick_transaction + execution_drag
    return {
        "base_cost_rupees": base,
        "cost_1p5x_rupees": 1.5 * base,
        "cost_2x_rupees": 2.0 * base,
        "tick_stress_entry_premium": stressed_entry,
        "tick_stress_exit_premium": stressed_exit,
        "tick_stress_transaction_cost_rupees": tick_transaction,
        "tick_stress_execution_drag_rupees": execution_drag,
        "tick_stress_total_cost_rupees": tick_total,
    }


def _value(source: object, *names: str, default: Any = None) -> Any:
    for name in names:
        if isinstance(source, Mapping) and name in source:
            return source[name]
        if hasattr(source, name):
            return getattr(source, name)
    return default


def _normalise_thesis(value: object) -> str | None:
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return None
    token = str(value).strip().lower().replace("-", "_").replace(" ", "_")
    if token in {"gainer", "gain", "top", "winner", "bull", "bullish", "call"}:
        return "gainer"
    if token in {"loser", "loss", "bottom", "bear", "bearish", "put"}:
        return "loser"
    return None


def _normalise_direction(value: object) -> str | None:
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return None
    token = str(value).strip().lower()
    if token in {"call", "buy", "long", "bull", "bullish"}:
        return "call"
    if token in {"put", "sell", "short", "bear", "bearish"}:
        return "put"
    return None


def _coerce_candidate(source: object) -> tuple[OptionLabelCandidate | None, str | None]:
    if isinstance(source, OptionLabelCandidate):
        candidate = source
    else:
        raw_time = _value(source, "signal_time", "timestamp")
        symbol = str(_value(source, "symbol", default="") or "").strip()
        setup = str(_value(source, "setup", "source_setup", default="") or "").strip()
        declared = _normalise_direction(_value(source, "declared_direction", "direction"))
        thesis = _normalise_thesis(
            _value(source, "thesis_side", "first_side", "selection_side")
        )
        if thesis is None and declared is not None:
            thesis = "gainer" if declared == "call" else "loser"
        try:
            signal_time = pd.Timestamp(raw_time)
        except Exception:
            return None, "signal timestamp is missing or invalid"
        if pd.isna(signal_time):
            return None, "signal timestamp is missing or invalid"
        raw_complete = _value(source, "signal_complete_time", default=None)
        complete = (
            None
            if raw_complete is None or pd.isna(raw_complete)
            else pd.Timestamp(raw_complete)
        )
        raw_stop = _value(source, "structure_stop", default=None)
        stop = (
            None
            if raw_stop is None or pd.isna(raw_stop)
            else float(raw_stop)
        )
        features = _value(source, "features", default={})
        if not isinstance(features, Mapping):
            features = {}
        fallback_id = f"{symbol}|{signal_time.isoformat()}|{setup}"
        candidate = OptionLabelCandidate(
            candidate_id=str(
                _value(source, "candidate_id", "candidate_key", default=fallback_id)
                or fallback_id
            ),
            symbol=symbol,
            signal_time=signal_time,
            thesis_side=thesis or "",
            setup=setup,
            structure_stop=stop,
            signal_complete_time=complete,
            declared_direction=declared,
            features=dict(features),
        )

    thesis = _normalise_thesis(candidate.thesis_side)
    if (
        not candidate.candidate_id
        or not candidate.symbol
        or not candidate.setup
        or pd.isna(pd.Timestamp(candidate.signal_time))
        or thesis is None
    ):
        return None, "candidate id, symbol, setup, time, and thesis side are required"
    return (
        OptionLabelCandidate(
            candidate_id=str(candidate.candidate_id),
            symbol=str(candidate.symbol),
            signal_time=pd.Timestamp(candidate.signal_time),
            thesis_side=thesis,
            setup=str(candidate.setup),
            structure_stop=(
                None
                if candidate.structure_stop is None
                or pd.isna(candidate.structure_stop)
                else float(candidate.structure_stop)
            ),
            signal_complete_time=(
                None
                if candidate.signal_complete_time is None
                or pd.isna(candidate.signal_complete_time)
                else pd.Timestamp(candidate.signal_complete_time)
            ),
            declared_direction=_normalise_direction(candidate.declared_direction),
            features=dict(candidate.features),
        ),
        None,
    )


def _target_defaults() -> dict[str, Any]:
    row: dict[str, Any] = {}
    for target in (1, 2, 3, 4):
        prefix = f"target_{target}r"
        row.update(
            {
                f"{prefix}_resolved": False,
                f"{prefix}_hit": False,
                f"{prefix}_exit_time": pd.NaT,
                f"{prefix}_exit_premium": np.nan,
                f"{prefix}_exit_reason": None,
                f"{prefix}_bars_held": 0,
                f"{prefix}_gross_pnl_per_unit": np.nan,
                f"{prefix}_gross_pnl_rupees": np.nan,
                f"{prefix}_gross_r": np.nan,
                f"{prefix}_base_cost_rupees": np.nan,
                f"{prefix}_base_cost_per_unit": np.nan,
                f"{prefix}_base_net_pnl_rupees": np.nan,
                f"{prefix}_base_net_r": np.nan,
                f"{prefix}_cost_1p5x_rupees": np.nan,
                f"{prefix}_net_1p5x_r": np.nan,
                f"{prefix}_cost_2x_rupees": np.nan,
                f"{prefix}_net_2x_r": np.nan,
                f"{prefix}_tick_stress_entry_premium": np.nan,
                f"{prefix}_tick_stress_exit_premium": np.nan,
                f"{prefix}_tick_stress_transaction_cost_rupees": np.nan,
                f"{prefix}_tick_stress_execution_drag_rupees": np.nan,
                f"{prefix}_tick_stress_total_cost_rupees": np.nan,
                f"{prefix}_tick_stress_net_r": np.nan,
                f"{prefix}_latency_plus_1m_resolved": False,
                f"{prefix}_latency_plus_1m_hit": False,
                f"{prefix}_latency_plus_1m_exit_time": pd.NaT,
                f"{prefix}_latency_plus_1m_exit_premium": np.nan,
                f"{prefix}_latency_plus_1m_exit_reason": None,
                f"{prefix}_latency_plus_1m_bars_held": 0,
                f"{prefix}_latency_plus_1m_gross_r": np.nan,
                f"{prefix}_latency_plus_1m_base_net_r": np.nan,
                f"{prefix}_latency_plus_1m_tick_stress_net_r": np.nan,
                f"{prefix}_exit_cost_model_exchange_txn_pct": np.nan,
                f"{prefix}_exit_cost_model_ipft_pct": np.nan,
                f"{prefix}_exit_cost_model_stt_sell_pct": np.nan,
            }
        )
    return row


def _empty_row(source: object, cost_model: OptionCostModel) -> dict[str, Any]:
    raw_time = _value(source, "signal_time", "timestamp", default=pd.NaT)
    try:
        signal_time = pd.Timestamp(raw_time)
    except Exception:
        signal_time = pd.NaT
    row: dict[str, Any] = {
        "candidate_id": str(
            _value(source, "candidate_id", "candidate_key", default="") or ""
        ),
        "symbol": str(_value(source, "symbol", default="") or ""),
        "signal_time": signal_time,
        "signal_complete_time": pd.NaT,
        "setup": str(_value(source, "setup", "source_setup", default="") or ""),
        "thesis_side": _normalise_thesis(
            _value(source, "thesis_side", "first_side", "selection_side")
        ),
        "direction": None,
        "option_type": None,
        "entry_offset": np.nan,
        "structure_stop": np.nan,
        "strike_selection_time": pd.NaT,
        "entry_time": pd.NaT,
        "entry_not_before": pd.NaT,
        "entry_delay_minutes": np.nan,
        "minimum_entry_latency_minutes": 1,
        "entry_execution_policy": (
            "first_one_minute_bar_open_at_least_one_minute_after_"
            "signal_complete"
        ),
        "market_data_resolution": "1_minute_ohlcv",
        "minimum_evidenced_trade_duration_seconds": 60,
        "subminute_exit_supported": False,
        "expected_entry_delay_underlying_bar_count": 0,
        "missing_entry_delay_underlying_bar_count": 0,
        "invalid_entry_delay_underlying_bar_count": 0,
        "entry_delay_structure_stop_survived": False,
        "latency_stress_additional_minutes": 1,
        "latency_stress_entry_time": pd.NaT,
        "latency_stress_entry_premium": np.nan,
        "latency_stress_adverse_tick_entry_premium": np.nan,
        "latency_stress_available": False,
        "latency_stress_structure_stop_survived": False,
        "latency_stress_expected_option_bar_count": 0,
        "latency_stress_fixed_contract_bar_count": 0,
        "latency_stress_fixed_path_coverage": np.nan,
        "latency_stress_path_complete": False,
        "latency_stress_failure_reason": None,
        "actual_strike": np.nan,
        "pre_entry_premium": np.nan,
        "entry_premium": np.nan,
        "pre_entry_iv": np.nan,
        "pre_entry_volume": np.nan,
        "pre_entry_oi": np.nan,
        "entry_iv": np.nan,
        "lot_size": np.nan,
        "initial_risk_per_unit": np.nan,
        "risk_per_lot_rupees": np.nan,
        "expiry": None,
        "front_expiry": None,
        "expiry_code": np.nan,
        "dte": np.nan,
        "strike_interval": np.nan,
        "fixed_contract_bar_count": 0,
        "reference_option_bar_count": 0,
        "expected_option_bar_count": 0,
        "missing_fixed_contract_bar_count": 0,
        "invalid_fixed_contract_bar_count": 0,
        "fixed_path_coverage": np.nan,
        "path_session_calendar_source": None,
        "expected_underlying_bar_count": 0,
        "missing_underlying_bar_count": 0,
        "invalid_underlying_bar_count": 0,
        "underlying_path_coverage": np.nan,
        "raw_path_mfe_r": np.nan,
        "raw_path_mae_r": np.nan,
        "maximum_holding_sessions": 2,
        "time_exit_local": "15:15",
        "time_exit_execution": "close_of_15:15_minute_bar_approximately_15:16",
        "trailing_applied": True,
        "path_simulator": "option_mover.simulate_long_option",
        "cost_formula_version": "long_option_split_leg_date_v2",
        "cost_tick_size": np.nan,
        "data_has_pre_entry_bar": False,
        "data_pre_entry_fresh": False,
        "data_has_entry_minute": False,
        "data_entry_delay_ok": False,
        "data_has_fixed_strike_entry": False,
        "data_has_fixed_strike_path": False,
        "data_fixed_path_coverage_ok": False,
        "data_underlying_path_available": False,
        "data_underlying_path_complete": False,
        "data_path_complete": False,
        "data_ok": False,
        "liquidity_volume_ok": False,
        "liquidity_oi_ok": False,
        "liquidity_ok": False,
        "risk_lot_size_ok": False,
        "risk_structure_stop_ok": False,
        "risk_per_lot_ok": False,
        "risk_ok": False,
        "path_labeled": False,
        "eligible_for_model_selection": False,
        "label_status": "unlabeled",
        "failure_reason": "INVALID_CANDIDATE",
        "failure_detail": None,
    }
    for name, value in asdict(cost_model).items():
        row[f"cost_model_{name}"] = value
    row.update(_target_defaults())
    return row


def _regular_side_timestamps(
    panel: RollingOptionPanel,
    option_type: str,
) -> pd.DatetimeIndex:
    indices = [
        frame.index
        for (side, _), frame in panel.frames.items()
        if side == option_type and not frame.empty
    ]
    if not indices:
        return pd.DatetimeIndex([])
    out = pd.DatetimeIndex(indices[0])
    for index in indices[1:]:
        out = out.union(pd.DatetimeIndex(index))
    out = out.sort_values().unique()
    return out[
        (out.time >= pd.Timestamp("09:15").time())
        & (out.time < pd.Timestamp("15:30").time())
    ]


def _select_failure(failures: set[str]) -> str:
    for reason in FAILURE_PRIORITY:
        if reason in failures:
            return reason
    return NO_FAILURE


def _valid_option_ohlc(bar: HistoricalOptionBar) -> bool:
    values = np.asarray(
        [bar.open, bar.high, bar.low, bar.close, bar.strike],
        dtype=float,
    )
    if not np.isfinite(values).all():
        return False
    open_, high, low, close, strike = values
    return bool(
        open_ > 0
        and close > 0
        and strike > 0
        and low >= 0
        and high >= max(open_, close)
        and low <= min(open_, close)
        and high >= low
    )


def _finish(
    row: dict[str, Any],
    failures: set[str],
    *,
    detail: str | None = None,
) -> dict[str, Any]:
    reason = _select_failure(failures)
    row["failure_reason"] = reason
    row["failure_detail"] = detail
    row["eligible_for_model_selection"] = reason == NO_FAILURE
    if reason == NO_FAILURE:
        row["label_status"] = "labeled_eligible"
    elif row["path_labeled"]:
        row["label_status"] = "labeled_ineligible"
    else:
        row["label_status"] = "unlabeled"
    return row


def label_fixed_strike_long_option(
    candidate: OptionLabelCandidate | SetupEvent | Mapping[str, Any],
    panel: RollingOptionPanel,
    underlying_1m: pd.DataFrame,
    *,
    contract_metadata: Mapping[str, Any] | None = None,
    cost_model: OptionCostModel | None = None,
    exit_cost_model_for_date: (
        Callable[[pd.Timestamp], OptionCostModel] | None
    ) = None,
    config: LongOptionLabelConfig | None = None,
) -> dict[str, Any]:
    """Label one candidate and always return exactly one explicit result row.

    A gainer thesis is always a long call and a loser thesis is always a long
    put.  The strike is selected from the last completed option minute before
    the signal completes, then that same actual strike is bought at the first
    one-minute open at least one full minute later.  A separately reported,
    preregistered stress delays entry one additional minute and applies the
    adverse-tick cost stress.  All four target paths use the existing
    conservative stop-first/trailing simulator and may hold no more than two
    sessions.  One-minute OHLC cannot evidence a 30-second exit.
    """

    model = cost_model or OptionCostModel()
    cfg = config or LongOptionLabelConfig()
    row = _empty_row(candidate, model)
    failures: set[str] = set()

    item, invalid_detail = _coerce_candidate(candidate)
    if item is None:
        failures.add("INVALID_CANDIDATE")
        return _finish(row, failures, detail=invalid_detail)

    direction = "call" if item.thesis_side == "gainer" else "put"
    option_type = direction.upper()
    offset = (
        cfg.call_entry_offset if direction == "call" else cfg.put_entry_offset
    )
    complete = item.signal_complete_time or (
        item.signal_time + pd.Timedelta(minutes=cfg.signal_bar_minutes)
    )
    metadata = dict(contract_metadata or {})
    lot_raw = metadata.get("lot_size", _value(candidate, "lot_size", default=None))
    try:
        lot_size = int(lot_raw) if lot_raw is not None and not pd.isna(lot_raw) else None
    except (TypeError, ValueError, OverflowError):
        lot_size = None

    row.update(
        {
            "candidate_id": item.candidate_id,
            "symbol": item.symbol,
            "signal_time": item.signal_time,
            "signal_complete_time": complete,
            "setup": item.setup,
            "thesis_side": item.thesis_side,
            "direction": direction,
            "option_type": option_type,
            "entry_offset": offset,
            "structure_stop": (
                np.nan if item.structure_stop is None else item.structure_stop
            ),
            "lot_size": np.nan if lot_size is None else lot_size,
            "expiry": metadata.get("expiry"),
            "front_expiry": metadata.get("front_expiry"),
            "expiry_code": metadata.get("expiry_code", np.nan),
            "dte": metadata.get("dte", np.nan),
            "strike_interval": metadata.get("strike_interval", np.nan),
            "cost_tick_size": cfg.option_tick_size,
            "minimum_entry_latency_minutes": (
                cfg.minimum_entry_latency_minutes
            ),
            "latency_stress_additional_minutes": (
                cfg.latency_stress_additional_minutes
            ),
        }
    )
    for name, value in item.features.items():
        if name and f"feature_{name}" not in row:
            row[f"feature_{name}"] = value

    declared = item.declared_direction
    if declared is not None and declared != direction:
        failures.add("THESIS_DIRECTION_MISMATCH")

    if lot_raw is None or (isinstance(lot_raw, float) and pd.isna(lot_raw)):
        failures.add("LOT_SIZE_MISSING")
    elif lot_size is None or lot_size <= 0:
        failures.add("LOT_SIZE_INVALID")
    else:
        row["risk_lot_size_ok"] = True

    side_times = _regular_side_timestamps(panel, option_type)
    if side_times.empty:
        failures.add("OPTION_PANEL_EMPTY")
        return _finish(row, failures)

    same_session = side_times.normalize() == complete.normalize()
    prior_times = side_times[same_session & (side_times < complete)]
    if prior_times.empty:
        failures.add("PRE_ENTRY_OPTION_BAR_MISSING")
        return _finish(row, failures)
    selection_time = pd.Timestamp(prior_times[-1])
    row["strike_selection_time"] = selection_time
    row["data_has_pre_entry_bar"] = True
    selection_age = (complete - selection_time).total_seconds() / 60.0
    selection_fresh = 0 < selection_age <= cfg.max_selection_age_minutes
    row["data_pre_entry_fresh"] = bool(selection_fresh)
    if not selection_fresh:
        failures.add("PRE_ENTRY_OPTION_BAR_STALE")

    selection_bar = panel.relative_bar(option_type, offset, selection_time)
    if selection_bar is None:
        failures.add("STRIKE_SELECTION_BAR_MISSING")
        return _finish(row, failures)
    if not _valid_option_ohlc(selection_bar):
        failures.add("STRIKE_SELECTION_BAR_INVALID")
        return _finish(
            row,
            failures,
            detail="pre-entry option OHLC/strike is non-finite or inconsistent",
        )
    row.update(
        {
            "actual_strike": float(selection_bar.strike),
            "pre_entry_premium": float(selection_bar.close),
            "pre_entry_iv": float(selection_bar.iv),
            "pre_entry_volume": float(selection_bar.volume),
            "pre_entry_oi": float(selection_bar.oi),
        }
    )
    volume_ok = (
        np.isfinite(selection_bar.volume)
        and float(selection_bar.volume) >= cfg.minimum_pre_entry_volume
    )
    oi_ok = (
        np.isfinite(selection_bar.oi)
        and float(selection_bar.oi) >= cfg.minimum_pre_entry_oi
    )
    row["liquidity_volume_ok"] = bool(volume_ok)
    row["liquidity_oi_ok"] = bool(oi_ok)
    row["liquidity_ok"] = bool(volume_ok and oi_ok)
    if not volume_ok:
        failures.add("PRE_ENTRY_VOLUME_LOW")
    if not oi_ok:
        failures.add("PRE_ENTRY_OI_LOW")

    entry_not_before = complete + pd.Timedelta(
        minutes=cfg.minimum_entry_latency_minutes
    )
    row["entry_not_before"] = entry_not_before
    entry_times = side_times[
        same_session & (side_times >= entry_not_before)
    ]
    if entry_times.empty:
        failures.add("ENTRY_MINUTE_MISSING")
        return _finish(row, failures)
    entry_time = pd.Timestamp(entry_times[0])
    entry_delay = (entry_time - complete).total_seconds() / 60.0
    row.update(
        {
            "entry_time": entry_time,
            "entry_delay_minutes": entry_delay,
            "data_has_entry_minute": True,
            "data_entry_delay_ok": bool(
                cfg.minimum_entry_latency_minutes
                <= entry_delay
                <= cfg.max_entry_delay_minutes
            ),
        }
    )
    if not row["data_entry_delay_ok"]:
        failures.add("ENTRY_DELAY_EXCEEDED")

    if entry_time > complete:
        delay_times = pd.date_range(
            complete,
            entry_time - pd.Timedelta(minutes=1),
            freq="min",
        )
        row["expected_entry_delay_underlying_bar_count"] = len(
            delay_times
        )
        delay_underlying_available = (
            isinstance(underlying_1m, pd.DataFrame)
            and not underlying_1m.empty
            and {"open", "high", "low", "close"}.issubset(
                underlying_1m.columns
            )
        )
        if not delay_underlying_available:
            row["missing_entry_delay_underlying_bar_count"] = len(
                delay_times
            )
            failures.add("UNDERLYING_ENTRY_DELAY_WINDOW_MISSING")
            return _finish(
                row,
                failures,
                detail=(
                    "underlying path is required to prove the setup survived "
                    "until a delayed option fill"
                ),
            )
        delay_frame = underlying_1m.sort_index().reindex(delay_times)
        missing_delay = int(
            (
                ~delay_frame.index.isin(
                    pd.DatetimeIndex(underlying_1m.index)
                )
            ).sum()
        )
        numeric_delay = delay_frame.loc[
            :, ["open", "high", "low", "close"]
        ].apply(pd.to_numeric, errors="coerce")
        finite_delay = np.isfinite(
            numeric_delay.to_numpy(dtype=float)
        ).all(axis=1)
        valid_delay = (
            finite_delay
            & numeric_delay["open"].gt(0).to_numpy()
            & numeric_delay["close"].gt(0).to_numpy()
            & numeric_delay["high"]
            .ge(numeric_delay[["open", "close"]].max(axis=1))
            .to_numpy()
            & numeric_delay["low"]
            .le(numeric_delay[["open", "close"]].min(axis=1))
            .to_numpy()
            & numeric_delay["high"]
            .ge(numeric_delay["low"])
            .to_numpy()
        )
        invalid_delay = int(
            (
                ~valid_delay
                & delay_frame.index.isin(
                    pd.DatetimeIndex(underlying_1m.index)
                )
            ).sum()
        )
        row["missing_entry_delay_underlying_bar_count"] = missing_delay
        row["invalid_entry_delay_underlying_bar_count"] = invalid_delay
        if missing_delay:
            failures.add("UNDERLYING_ENTRY_DELAY_WINDOW_MISSING")
        if invalid_delay:
            failures.add("UNDERLYING_ENTRY_DELAY_WINDOW_INVALID")
        if missing_delay or invalid_delay:
            return _finish(
                row,
                failures,
                detail=(
                    "underlying entry-delay candles are missing or invalid"
                ),
            )
        if item.structure_stop is not None and np.isfinite(
            item.structure_stop
        ):
            breached_before_entry = bool(
                numeric_delay["low"].le(item.structure_stop).any()
                if direction == "call"
                else numeric_delay["high"].ge(item.structure_stop).any()
            )
            row["entry_delay_structure_stop_survived"] = bool(
                not breached_before_entry
            )
            if breached_before_entry:
                failures.add("STRUCTURE_STOP_BREACHED_BEFORE_ENTRY")
                return _finish(
                    row,
                    failures,
                    detail=(
                        "the underlying structure stop breached after signal "
                        "completion but before the delayed option fill"
                    ),
                )
    else:
        row["entry_delay_structure_stop_survived"] = True

    entry_bar = panel.fixed_strike_bar(
        option_type, selection_bar.strike, entry_time
    )
    if entry_bar is None:
        failures.add("FIXED_STRIKE_ENTRY_MISSING")
        return _finish(row, failures)
    if not _valid_option_ohlc(entry_bar):
        failures.add("FIXED_STRIKE_ENTRY_INVALID")
        return _finish(
            row,
            failures,
            detail="entry option OHLC/strike is non-finite or inconsistent",
        )
    row["data_has_fixed_strike_entry"] = True
    entry_premium = float(entry_bar.open)
    row.update(
        {
            "actual_strike": float(entry_bar.strike),
            "entry_premium": entry_premium,
            "entry_iv": float(entry_bar.iv),
        }
    )
    if not np.isfinite(entry_premium) or entry_premium <= 0:
        failures.add("ENTRY_PREMIUM_INVALID")
        return _finish(row, failures)

    initial_risk = 0.30 * entry_premium
    row["initial_risk_per_unit"] = initial_risk
    if lot_size is not None and lot_size > 0:
        risk_per_lot = initial_risk * lot_size
        row["risk_per_lot_rupees"] = risk_per_lot
        row["risk_per_lot_ok"] = bool(
            risk_per_lot <= cfg.maximum_risk_per_lot_rupees
        )
        if not row["risk_per_lot_ok"]:
            failures.add("RISK_PER_LOT_EXCEEDED")

    row["risk_structure_stop_ok"] = bool(
        item.structure_stop is not None and np.isfinite(item.structure_stop)
    )
    if not row["risk_structure_stop_ok"]:
        failures.add("STRUCTURE_STOP_MISSING")

    planned_entry_session = pd.to_datetime(
        metadata.get("entry_session"), errors="coerce"
    )
    planned_second_session = pd.to_datetime(
        metadata.get("second_holding_session"), errors="coerce"
    )
    if (
        not pd.isna(planned_entry_session)
        and not pd.isna(planned_second_session)
    ):
        first_day = pd.Timestamp(planned_entry_session).normalize()
        second_day = pd.Timestamp(planned_second_session).normalize()
        first_end = first_day + pd.Timedelta(hours=15, minutes=29)
        reference_times = pd.date_range(
            entry_time,
            first_end,
            freq="min",
        ).append(
            pd.date_range(
                second_day + pd.Timedelta(hours=9, minutes=15),
                second_day + pd.Timedelta(hours=15, minutes=15),
                freq="min",
            )
        )
        session_days = pd.DatetimeIndex([first_day, second_day])
        row["path_session_calendar_source"] = metadata.get(
            "holding_session_source",
            "contract_metadata",
        )
    else:
        post_times = side_times[side_times >= entry_time]
        session_days = pd.DatetimeIndex(
            post_times.normalize().unique()
        ).sort_values()
        allowed_days = set(session_days[:2])
        reference_times = post_times[
            post_times.normalize().isin(allowed_days)
        ]
        if len(session_days) >= 2:
            second_cutoff = session_days[1] + pd.Timedelta(
                hours=15, minutes=15
            )
            reference_times = reference_times[
                reference_times <= second_cutoff
            ]
        row["path_session_calendar_source"] = "observed_option_timestamps"

    bars: list[HistoricalOptionBar] = []
    invalid_option_bars = 0
    fixed_path = panel.fixed_strike_bars(
        option_type,
        entry_bar.strike,
        pd.DatetimeIndex(reference_times),
    )
    for bar in fixed_path:
        if bar is not None and _valid_option_ohlc(bar):
            bars.append(bar)
        elif bar is not None:
            invalid_option_bars += 1
    row["reference_option_bar_count"] = int(len(reference_times))
    row["expected_option_bar_count"] = int(len(reference_times))
    row["fixed_contract_bar_count"] = int(len(bars))
    row["missing_fixed_contract_bar_count"] = int(
        len(reference_times) - len(bars)
    )
    row["invalid_fixed_contract_bar_count"] = int(invalid_option_bars)
    if not bars:
        failures.add("FIXED_STRIKE_PATH_MISSING")
        return _finish(row, failures)
    row["data_has_fixed_strike_path"] = True
    coverage = len(bars) / max(len(reference_times), 1)
    row["fixed_path_coverage"] = float(coverage)
    row["data_fixed_path_coverage_ok"] = bool(
        coverage >= cfg.minimum_fixed_path_coverage
    )
    if not row["data_fixed_path_coverage_ok"]:
        failures.add("FIXED_STRIKE_PATH_COVERAGE_LOW")

    underlying_available = (
        isinstance(underlying_1m, pd.DataFrame)
        and not underlying_1m.empty
        and {"high", "low"}.issubset(underlying_1m.columns)
    )
    row["data_underlying_path_available"] = bool(underlying_available)
    if not underlying_available:
        failures.add("UNDERLYING_PATH_MISSING")
        underlying_path = None
    else:
        underlying_path = underlying_1m.sort_index()
        expected_underlying = pd.DatetimeIndex(reference_times)
        present_underlying = expected_underlying.intersection(
            pd.DatetimeIndex(underlying_path.index)
        )
        missing_underlying = len(expected_underlying) - len(present_underlying)
        aligned_underlying = underlying_path.reindex(expected_underlying)
        numeric_underlying = aligned_underlying.loc[
            :, ["open", "high", "low", "close"]
        ].apply(pd.to_numeric, errors="coerce")
        finite = np.isfinite(numeric_underlying.to_numpy(dtype=float)).all(
            axis=1
        )
        valid_ohlc = (
            finite
            & numeric_underlying["open"].gt(0).to_numpy()
            & numeric_underlying["close"].gt(0).to_numpy()
            & numeric_underlying["high"]
            .ge(numeric_underlying[["open", "close"]].max(axis=1))
            .to_numpy()
            & numeric_underlying["low"]
            .le(numeric_underlying[["open", "close"]].min(axis=1))
            .to_numpy()
            & numeric_underlying["high"]
            .ge(numeric_underlying["low"])
            .to_numpy()
        )
        invalid_underlying = int((~valid_ohlc & aligned_underlying.index.isin(
            present_underlying
        )).sum())
        row["expected_underlying_bar_count"] = int(len(expected_underlying))
        row["missing_underlying_bar_count"] = int(missing_underlying)
        row["invalid_underlying_bar_count"] = invalid_underlying
        row["underlying_path_coverage"] = (
            len(present_underlying) / max(len(expected_underlying), 1)
        )
        row["data_underlying_path_complete"] = (
            missing_underlying == 0 and invalid_underlying == 0
        )
        if missing_underlying:
            failures.add("UNDERLYING_PATH_INCOMPLETE")
        if invalid_underlying:
            failures.add("UNDERLYING_PATH_INVALID")

    latency_stress_bars: list[HistoricalOptionBar] = []
    latency_stress_underlying: pd.DataFrame | None = None
    latency_stress_entry_premium: float | None = None
    latency_stress_time = entry_time + pd.Timedelta(
        minutes=cfg.latency_stress_additional_minutes
    )
    row["latency_stress_entry_time"] = latency_stress_time
    if (
        latency_stress_time.normalize() != entry_time.normalize()
        or latency_stress_time.time() >= pd.Timestamp("15:30").time()
    ):
        row["latency_stress_failure_reason"] = (
            "LATENCY_STRESS_ENTRY_OUTSIDE_SESSION"
        )
    else:
        stress_entry_bar = panel.fixed_strike_bar(
            option_type,
            entry_bar.strike,
            latency_stress_time,
        )
        if stress_entry_bar is None:
            row["latency_stress_failure_reason"] = (
                "LATENCY_STRESS_ENTRY_BAR_MISSING"
            )
        elif not _valid_option_ohlc(stress_entry_bar):
            row["latency_stress_failure_reason"] = (
                "LATENCY_STRESS_ENTRY_BAR_INVALID"
            )
        elif underlying_path is None:
            row["latency_stress_failure_reason"] = (
                "LATENCY_STRESS_UNDERLYING_MISSING"
            )
        else:
            stress_delay_times = pd.date_range(
                entry_time,
                latency_stress_time - pd.Timedelta(minutes=1),
                freq="min",
            )
            stress_delay = underlying_path.reindex(stress_delay_times)
            stress_numeric = stress_delay.loc[
                :, ["open", "high", "low", "close"]
            ].apply(pd.to_numeric, errors="coerce")
            stress_finite = np.isfinite(
                stress_numeric.to_numpy(dtype=float)
            ).all(axis=1)
            stress_valid = (
                stress_finite
                & stress_numeric["open"].gt(0).to_numpy()
                & stress_numeric["close"].gt(0).to_numpy()
                & stress_numeric["high"]
                .ge(stress_numeric[["open", "close"]].max(axis=1))
                .to_numpy()
                & stress_numeric["low"]
                .le(stress_numeric[["open", "close"]].min(axis=1))
                .to_numpy()
                & stress_numeric["high"]
                .ge(stress_numeric["low"])
                .to_numpy()
            )
            if (
                len(stress_delay) != len(stress_delay_times)
                or not stress_valid.all()
            ):
                row["latency_stress_failure_reason"] = (
                    "LATENCY_STRESS_UNDERLYING_INVALID"
                )
            else:
                stop_breached = bool(
                    item.structure_stop is not None
                    and np.isfinite(item.structure_stop)
                    and (
                        stress_numeric["low"]
                        .le(float(item.structure_stop))
                        .any()
                        if direction == "call"
                        else stress_numeric["high"]
                        .ge(float(item.structure_stop))
                        .any()
                    )
                )
                row["latency_stress_structure_stop_survived"] = bool(
                    not stop_breached
                )
                if stop_breached:
                    row["latency_stress_failure_reason"] = (
                        "LATENCY_STRESS_STRUCTURE_STOP_BREACHED"
                    )
                else:
                    stress_reference_times = pd.DatetimeIndex(
                        reference_times[
                            pd.DatetimeIndex(reference_times)
                            >= latency_stress_time
                        ]
                    )
                    stress_fixed_path = panel.fixed_strike_bars(
                        option_type,
                        entry_bar.strike,
                        stress_reference_times,
                    )
                    latency_stress_bars = [
                        bar
                        for bar in stress_fixed_path
                        if bar is not None and _valid_option_ohlc(bar)
                    ]
                    stress_coverage = len(latency_stress_bars) / max(
                        len(stress_reference_times),
                        1,
                    )
                    row.update(
                        {
                            "latency_stress_expected_option_bar_count": (
                                len(stress_reference_times)
                            ),
                            "latency_stress_fixed_contract_bar_count": (
                                len(latency_stress_bars)
                            ),
                            "latency_stress_fixed_path_coverage": float(
                                stress_coverage
                            ),
                        }
                    )
                    if (
                        not latency_stress_bars
                        or pd.Timestamp(
                            latency_stress_bars[0].timestamp
                        )
                        != latency_stress_time
                    ):
                        row["latency_stress_failure_reason"] = (
                            "LATENCY_STRESS_FIXED_PATH_MISSING"
                        )
                    else:
                        latency_stress_entry_premium = float(
                            stress_entry_bar.open
                        )
                        row.update(
                            {
                                "latency_stress_entry_premium": (
                                    latency_stress_entry_premium
                                ),
                                "latency_stress_adverse_tick_entry_premium": (
                                    latency_stress_entry_premium
                                    + cfg.option_tick_size
                                ),
                                "latency_stress_available": True,
                                "latency_stress_failure_reason": "NONE",
                            }
                        )
                        latency_stress_underlying = underlying_path.loc[
                            underlying_path.index >= latency_stress_time
                        ]

    highs = np.asarray([float(bar.high) for bar in bars], dtype=float)
    lows = np.asarray([float(bar.low) for bar in bars], dtype=float)
    row["raw_path_mfe_r"] = float((np.nanmax(highs) - entry_premium) / initial_risk)
    row["raw_path_mae_r"] = float((np.nanmin(lows) - entry_premium) / initial_risk)

    complete_paths = True
    for target in (1, 2, 3, 4):
        result = simulate_long_option(
            bars,
            target_r=target,
            underlying_bars=underlying_path,
            structure_stop=item.structure_stop,
            direction=direction,
            cost_rupees_per_unit=0.0,
        )
        if result is None:
            complete_paths = False
            continue
        prefix = f"target_{target}r"
        resolved = result.reason != "data_end"
        complete_paths = complete_paths and resolved
        gross_per_unit = float(result.exit_price - entry_premium)
        gross_r = gross_per_unit / initial_risk
        gross_rupees = (
            gross_per_unit * lot_size
            if lot_size is not None and lot_size > 0
            else np.nan
        )
        row.update(
            {
                f"{prefix}_resolved": bool(resolved),
                f"{prefix}_hit": bool(result.reason == "target"),
                f"{prefix}_exit_time": pd.Timestamp(result.exit_time),
                f"{prefix}_exit_premium": float(result.exit_price),
                f"{prefix}_exit_reason": result.reason,
                f"{prefix}_bars_held": int(result.bars_held),
                f"{prefix}_gross_pnl_per_unit": gross_per_unit,
                f"{prefix}_gross_pnl_rupees": gross_rupees,
                f"{prefix}_gross_r": gross_r,
            }
        )
        if lot_size is None or lot_size <= 0:
            continue
        exit_cost_model = (
            exit_cost_model_for_date(pd.Timestamp(result.exit_time))
            if exit_cost_model_for_date is not None
            else model
        )
        stresses = recompute_long_option_cost_stresses(
            entry_premium,
            float(result.exit_price),
            lot_size,
            cost_model=model,
            exit_cost_model=exit_cost_model,
            tick_size=cfg.option_tick_size,
        )
        base_per_unit = stresses["base_cost_rupees"] / lot_size
        row.update(
            {
                f"{prefix}_base_cost_rupees": stresses["base_cost_rupees"],
                f"{prefix}_base_cost_per_unit": base_per_unit,
                f"{prefix}_base_net_pnl_rupees": (
                    gross_rupees - stresses["base_cost_rupees"]
                ),
                f"{prefix}_base_net_r": (
                    gross_r - base_per_unit / initial_risk
                ),
                f"{prefix}_cost_1p5x_rupees": stresses["cost_1p5x_rupees"],
                f"{prefix}_net_1p5x_r": (
                    gross_r
                    - stresses["cost_1p5x_rupees"]
                    / lot_size
                    / initial_risk
                ),
                f"{prefix}_cost_2x_rupees": stresses["cost_2x_rupees"],
                f"{prefix}_net_2x_r": (
                    gross_r
                    - stresses["cost_2x_rupees"]
                    / lot_size
                    / initial_risk
                ),
                f"{prefix}_tick_stress_entry_premium": stresses[
                    "tick_stress_entry_premium"
                ],
                f"{prefix}_tick_stress_exit_premium": stresses[
                    "tick_stress_exit_premium"
                ],
                f"{prefix}_tick_stress_transaction_cost_rupees": stresses[
                    "tick_stress_transaction_cost_rupees"
                ],
                f"{prefix}_tick_stress_execution_drag_rupees": stresses[
                    "tick_stress_execution_drag_rupees"
                ],
                f"{prefix}_tick_stress_total_cost_rupees": stresses[
                    "tick_stress_total_cost_rupees"
                ],
                f"{prefix}_tick_stress_net_r": (
                    gross_r
                    - stresses["tick_stress_total_cost_rupees"]
                    / lot_size
                    / initial_risk
                ),
                f"{prefix}_exit_cost_model_exchange_txn_pct": (
                    exit_cost_model.exchange_txn_pct
                ),
                f"{prefix}_exit_cost_model_ipft_pct": (
                    exit_cost_model.ipft_pct
                ),
                f"{prefix}_exit_cost_model_stt_sell_pct": (
                    exit_cost_model.stt_sell_pct
                ),
            }
        )

    latency_stress_complete = bool(row["latency_stress_available"])
    if (
        row["latency_stress_available"]
        and latency_stress_entry_premium is not None
    ):
        stress_initial_risk = 0.30 * latency_stress_entry_premium
        for target in (1, 2, 3, 4):
            result = simulate_long_option(
                latency_stress_bars,
                target_r=target,
                underlying_bars=latency_stress_underlying,
                structure_stop=item.structure_stop,
                direction=direction,
                cost_rupees_per_unit=0.0,
            )
            prefix = f"target_{target}r_latency_plus_1m"
            if result is None:
                latency_stress_complete = False
                continue
            resolved = result.reason != "data_end"
            latency_stress_complete = (
                latency_stress_complete and resolved
            )
            gross_per_unit = float(
                result.exit_price - latency_stress_entry_premium
            )
            gross_r = gross_per_unit / stress_initial_risk
            row.update(
                {
                    f"{prefix}_resolved": bool(resolved),
                    f"{prefix}_hit": bool(result.reason == "target"),
                    f"{prefix}_exit_time": pd.Timestamp(
                        result.exit_time
                    ),
                    f"{prefix}_exit_premium": float(result.exit_price),
                    f"{prefix}_exit_reason": result.reason,
                    f"{prefix}_bars_held": int(result.bars_held),
                    f"{prefix}_gross_r": float(gross_r),
                }
            )
            if lot_size is None or lot_size <= 0:
                continue
            exit_cost_model = (
                exit_cost_model_for_date(
                    pd.Timestamp(result.exit_time)
                )
                if exit_cost_model_for_date is not None
                else model
            )
            stresses = recompute_long_option_cost_stresses(
                latency_stress_entry_premium,
                float(result.exit_price),
                lot_size,
                cost_model=model,
                exit_cost_model=exit_cost_model,
                tick_size=cfg.option_tick_size,
            )
            row[f"{prefix}_base_net_r"] = float(
                gross_r
                - stresses["base_cost_rupees"]
                / lot_size
                / stress_initial_risk
            )
            row[f"{prefix}_tick_stress_net_r"] = float(
                gross_r
                - stresses["tick_stress_total_cost_rupees"]
                / lot_size
                / stress_initial_risk
            )
    row["latency_stress_path_complete"] = bool(
        latency_stress_complete
        and row["latency_stress_fixed_path_coverage"]
        >= cfg.minimum_fixed_path_coverage
    )

    row["data_path_complete"] = bool(complete_paths)
    row["path_labeled"] = bool(complete_paths)
    if not complete_paths:
        failures.add("OPTION_PATH_INCOMPLETE")
    row["risk_ok"] = bool(
        row["risk_lot_size_ok"]
        and row["risk_structure_stop_ok"]
        and row["risk_per_lot_ok"]
    )
    row["data_ok"] = bool(
        row["data_has_pre_entry_bar"]
        and row["data_pre_entry_fresh"]
        and row["data_has_entry_minute"]
        and row["data_entry_delay_ok"]
        and row["data_has_fixed_strike_entry"]
        and row["data_has_fixed_strike_path"]
        and row["data_fixed_path_coverage_ok"]
        and row["data_underlying_path_available"]
        and row["data_underlying_path_complete"]
        and row["data_path_complete"]
    )
    return _finish(row, failures)


def label_fixed_strike_long_options(
    items: list[
        tuple[
            OptionLabelCandidate | SetupEvent | Mapping[str, Any],
            RollingOptionPanel,
            pd.DataFrame,
            Mapping[str, Any] | None,
        ]
    ],
    *,
    cost_model: OptionCostModel | None = None,
    config: LongOptionLabelConfig | None = None,
) -> pd.DataFrame:
    """Batch convenience wrapper that preserves input cardinality and order."""

    rows = [
        label_fixed_strike_long_option(
            candidate,
            panel,
            underlying,
            contract_metadata=metadata,
            cost_model=cost_model,
            config=config,
        )
        for candidate, panel, underlying, metadata in items
    ]
    return pd.DataFrame(rows)
