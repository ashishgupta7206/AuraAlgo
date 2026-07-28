"""Live-Dhan-data shadow scanner for defined-risk NIFTY option spreads.

The scanner records what it *would* do and contains no order-placement call.
Its purpose is to accumulate honest forward bid/ask snapshots before any live
capital is considered.
"""

from __future__ import annotations

import json
import hashlib
import math
import sqlite3
from contextlib import closing
from dataclasses import asdict, dataclass, replace
from datetime import date, datetime, time
from pathlib import Path

import numpy as np
import pandas as pd

from .config import CACHE_DIR
from .data import (
    MARKET_CLOSE,
    MARKET_OPEN,
    fetch_timeframe,
    now_ist,
)
from .dhan_client import DhanClient
from .kronos_model import KronosForecaster
from .nse_calendar import (
    CalendarCoverageError,
    NSE_FNO_CALENDAR_REVISION,
    is_nse_fno_market_open as is_market_open,
    is_nse_fno_session,
    nse_fno_sessions_between,
    previous_nse_fno_session,
)
from .option_market import (
    DebitSpreadPlan,
    InstrumentMaster,
    OptionChainSnapshot,
    OptionDataError,
    build_directional_debit_spread,
    parse_option_chain,
    reprice_debit_spread_plan,
    select_expiry,
)
from .option_costs import OptionCostModel

SHADOW_ENGINE_REVISION = "2026-07-28.9"
MARKING_POLICY_VERSION = 1


class ShadowCapacityError(RuntimeError):
    """Raised when an atomic plan insert would exceed the unresolved cap."""

    def __init__(self, current: int, maximum: int):
        self.current = int(current)
        self.maximum = int(maximum)
        super().__init__(
            f"{self.current} unresolved plan(s); cap is {self.maximum}"
        )


def _policy_clock(value: object, field: str):
    try:
        return pd.Timestamp(str(value)).time().replace(microsecond=0)
    except Exception as exc:
        raise ValueError(f"{field} is invalid") from exc


def _finite_policy_number(
    value: object,
    field: str,
    *,
    allow_zero: bool = False,
) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{field} must be numeric")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{field} must be numeric") from exc
    if not np.isfinite(number) or number < 0 or (number == 0 and not allow_zero):
        qualifier = "non-negative" if allow_zero else "positive"
        raise ValueError(f"{field} must be finite and {qualifier}")
    return number


def _integer_config(
    value: object,
    field: str,
    *,
    minimum: int,
    maximum: int,
) -> int:
    """Parse a bounded integer without accepting booleans or truncation."""
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{field} must be an integer")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{field} must be an integer") from exc
    if (
        not np.isfinite(number)
        or not number.is_integer()
        or number < minimum
        or number > maximum
    ):
        raise ValueError(
            f"{field} must be an integer between {minimum} and {maximum}"
        )
    return int(number)


def _finite_config(
    value: object,
    field: str,
    *,
    minimum: float,
    maximum: float,
) -> float:
    """Parse a bounded finite numeric configuration value."""
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{field} must be numeric")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{field} must be numeric") from exc
    if not np.isfinite(number) or not minimum <= number <= maximum:
        raise ValueError(
            f"{field} must be finite and between {minimum} and {maximum}"
        )
    return number


def _decision_window(engine_cfg: dict) -> tuple[time, int, int]:
    """Return the canonical entry clock and half-open minute window."""
    decision_clock = _policy_clock(
        engine_cfg.get("decision_time", "10:15"),
        "decision_time",
    )
    window_minutes = _integer_config(
        engine_cfg.get("decision_window_minutes", 15),
        "decision_window_minutes",
        minimum=1,
        maximum=60,
    )
    start = decision_clock.hour * 60 + decision_clock.minute
    end = start + window_minutes
    market_open = MARKET_OPEN.hour * 60 + MARKET_OPEN.minute
    market_close = MARKET_CLOSE.hour * 60 + MARKET_CLOSE.minute
    if start < market_open or end > market_close:
        raise ValueError("decision window must remain inside regular market hours")
    return decision_clock, start, end


def _inside_decision_window(
    observed_at: datetime,
    *,
    session_date: date,
    start_minute: int,
    end_minute: int,
) -> bool:
    minute = observed_at.hour * 60 + observed_at.minute
    return (
        observed_at.date() == session_date
        and is_market_open(observed_at)
        and start_minute <= minute < end_minute
    )


def _marking_policy(engine_cfg: dict) -> dict:
    """Normalize the complete exit-marking policy persisted with a plan."""
    exit_clock = _policy_clock(
        engine_cfg.get("planned_exit_mark_time", "15:15"),
        "planned_exit_mark_time",
    )
    final_clock = _policy_clock(
        engine_cfg.get("final_mark_time", "15:25"),
        "final_mark_time",
    )
    failure_clock = _policy_clock(
        engine_cfg.get("final_failure_time", "15:28"),
        "final_failure_time",
    )
    if not (
        MARKET_OPEN
        <= exit_clock
        <= final_clock
        <= failure_clock
        < MARKET_CLOSE
    ):
        raise ValueError(
            "marking clocks must satisfy market_open <= exit <= final "
            "<= failure < market_close"
        )
    chain_latency = _finite_policy_number(
        engine_cfg.get("max_chain_latency_seconds", 10.0),
        "max_chain_latency_seconds",
    )
    quote_latency = _finite_policy_number(
        engine_cfg.get("max_quote_latency_seconds", 5.0),
        "max_quote_latency_seconds",
    )
    default_chain_age = chain_latency + quote_latency
    chain_age = _finite_policy_number(
        engine_cfg.get(
            "max_chain_age_seconds",
            engine_cfg.get("max_chain_to_quote_seconds", default_chain_age),
        ),
        "max_chain_age_seconds",
    )
    return {
        "policy_version": MARKING_POLICY_VERSION,
        "planned_exit_mark_time": exit_clock.isoformat(),
        "final_mark_time": final_clock.isoformat(),
        "final_failure_time": failure_clock.isoformat(),
        "max_chain_latency_seconds": chain_latency,
        "max_quote_latency_seconds": quote_latency,
        "max_chain_age_seconds": chain_age,
        "max_last_trade_age_seconds": _finite_policy_number(
            engine_cfg.get("max_last_trade_age_seconds", 300.0),
            "max_last_trade_age_seconds",
            allow_zero=True,
        ),
        "max_chain_spot_gap_pct": _finite_policy_number(
            engine_cfg.get("max_chain_spot_gap_pct", 0.20),
            "max_chain_spot_gap_pct",
            allow_zero=True,
        ),
    }


def _marking_policy_json(engine_cfg: dict) -> str:
    return json.dumps(_marking_policy(engine_cfg), sort_keys=True)


def _load_marking_policy(raw: object) -> dict:
    try:
        payload = json.loads(str(raw or ""))
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        raise ValueError("persisted marking policy is invalid JSON") from exc
    if not isinstance(payload, dict):
        raise ValueError("persisted marking policy is not an object")
    expected_keys = {
        "policy_version",
        "planned_exit_mark_time",
        "final_mark_time",
        "final_failure_time",
        "max_chain_latency_seconds",
        "max_quote_latency_seconds",
        "max_chain_age_seconds",
        "max_last_trade_age_seconds",
        "max_chain_spot_gap_pct",
    }
    if set(payload) != expected_keys:
        raise ValueError("persisted marking policy fields are incomplete")
    if payload.get("policy_version") != MARKING_POLICY_VERSION:
        raise ValueError("persisted marking policy version is unsupported")
    normalized = _marking_policy(payload)
    if normalized != payload:
        raise ValueError("persisted marking policy is not canonical")
    return normalized


def _load_cost_model(raw: object) -> OptionCostModel:
    try:
        payload = json.loads(str(raw or ""))
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        raise ValueError("persisted cost model is invalid JSON") from exc
    defaults = asdict(OptionCostModel())
    if not isinstance(payload, dict) or set(payload) != set(defaults):
        raise ValueError("persisted cost model fields are incomplete")
    normalized: dict[str, float] = {}
    for field, value in payload.items():
        normalized[field] = _finite_policy_number(
            value,
            f"cost_model.{field}",
            allow_zero=True,
        )
    return OptionCostModel(**normalized)


@dataclass(frozen=True)
class UnderlyingSignal:
    timestamp: str
    direction: str
    score: float
    consensus: float
    expected_move_pct: float
    timeframe_details: dict[str, dict[str, float]]
    reference_price: float = float("nan")
    forecast_terminal_spot: float = float("nan")
    forecast_end_date: str = ""


def _parsed_date(value: object) -> date | None:
    try:
        parsed = pd.to_datetime(value, errors="coerce")
    except Exception:
        return None
    if not isinstance(parsed, (pd.Timestamp, datetime)) or pd.isna(parsed):
        return None
    return pd.Timestamp(parsed).date()


def _conservative_plan_max_loss(plan: dict | None) -> float | None:
    """Upper-bound a damaged vertical using only simple finite risk fields."""
    if not isinstance(plan, dict):
        return None
    try:
        width = float(plan["width"])
        quantity = int(plan["quantity"])
        stored_max_loss = float(plan.get("max_loss") or 0.0)
        stored_costs = float(plan.get("estimated_costs") or 0.0)
    except (KeyError, TypeError, ValueError, OverflowError):
        return None
    if (
        not np.isfinite([width, stored_max_loss, stored_costs]).all()
        or width <= 0
        or quantity <= 0
        or stored_max_loss < 0
        or stored_costs < 0
    ):
        return None
    upper_bound = max(
        stored_max_loss,
        width * quantity + stored_costs,
    )
    return float(upper_bound) if np.isfinite(upper_bound) else None


def _validate_persisted_plan(
    row: dict,
    plan: dict,
    costs: OptionCostModel,
) -> dict:
    """Validate all fields that determine contract identity, risk and P&L."""
    if not isinstance(plan, dict):
        raise ValueError("plan JSON is not an object")
    plan_expiry = _parsed_date(plan.get("expiry"))
    decision_expiry = _parsed_date(row.get("expiry"))
    decided_date = _parsed_date(row.get("decided_at"))
    planned_exit = _parsed_date(row.get("planned_exit"))
    if None in (plan_expiry, decision_expiry, decided_date, planned_exit):
        raise ValueError("plan, decision, or planned-exit date is invalid")
    assert plan_expiry is not None
    assert decision_expiry is not None
    assert decided_date is not None
    assert planned_exit is not None
    if plan_expiry != decision_expiry:
        raise ValueError("plan expiry does not match decision expiry")
    if not is_nse_fno_session(decision_expiry):
        raise ValueError("decision expiry is not a reviewed NSE F&O session")
    if not is_nse_fno_session(planned_exit):
        raise ValueError("planned exit is not a reviewed NSE F&O session")
    if not (decided_date <= planned_exit <= decision_expiry):
        raise ValueError("planned exit must be between decision and expiry")

    row_underlying = str(row.get("underlying") or "").strip().upper()
    plan_underlying = str(plan.get("underlying") or "").strip().upper()
    if not row_underlying or plan_underlying != row_underlying:
        raise ValueError("plan underlying does not match decision underlying")
    direction = str(plan.get("direction") or "").strip().lower()
    strategy = str(plan.get("strategy") or "").strip().lower()
    expected_strategy = {
        "up": ("bull_call_debit", "CE"),
        "down": ("bear_put_debit", "PE"),
    }.get(direction)
    if expected_strategy is None or strategy != expected_strategy[0]:
        raise ValueError("plan direction and strategy are inconsistent")

    try:
        long_quote = plan["long_quote"]
        short_quote = plan["short_quote"]
        long_contract = long_quote["contract"]
        short_contract = short_quote["contract"]
    except (KeyError, TypeError) as exc:
        raise ValueError("plan leg or contract fields are incomplete") from exc
    if not all(
        isinstance(value, dict)
        for value in (long_quote, short_quote, long_contract, short_contract)
    ):
        raise ValueError("plan leg or contract fields are not objects")

    try:
        long_id = int(long_contract["security_id"])
        short_id = int(short_contract["security_id"])
        quantity = int(plan["quantity"])
        long_lot = int(long_contract["lot_size"])
        short_lot = int(short_contract["lot_size"])
        long_strike = float(long_contract["strike"])
        short_strike = float(short_contract["strike"])
        long_tick = float(long_contract["tick_size"])
        short_tick = float(short_contract["tick_size"])
        width = float(plan["width"])
        long_bid = float(long_quote["bid"])
        long_ask = float(long_quote["ask"])
        short_bid = float(short_quote["bid"])
        short_ask = float(short_quote["ask"])
        entry_debit = float(plan["entry_debit"])
        estimated_costs = float(plan["estimated_costs"])
        max_loss = float(plan["max_loss"])
        max_profit = float(plan["max_profit"])
        reward_risk = float(plan["reward_risk"])
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError("plan contains invalid numeric fields") from exc
    numeric = np.asarray(
        [
            long_strike,
            short_strike,
            long_tick,
            short_tick,
            width,
            long_bid,
            long_ask,
            short_bid,
            short_ask,
            entry_debit,
            estimated_costs,
            max_loss,
            max_profit,
            reward_risk,
        ],
        dtype=float,
    )
    if not np.isfinite(numeric).all():
        raise ValueError("plan contains non-finite numeric fields")
    if (
        min(long_id, short_id, quantity, long_lot, short_lot) <= 0
        or long_id == short_id
        or long_lot != short_lot
        or quantity % long_lot != 0
        or min(long_strike, short_strike, long_tick, short_tick) <= 0
        or min(long_bid, long_ask, short_bid, short_ask) <= 0
        or long_bid > long_ask
        or short_bid > short_ask
    ):
        raise ValueError("plan contains invalid leg identity, size, or book")
    if (
        _parsed_date(long_contract.get("expiry")) != decision_expiry
        or _parsed_date(short_contract.get("expiry")) != decision_expiry
        or str(long_contract.get("underlying") or "").strip().upper()
        != row_underlying
        or str(short_contract.get("underlying") or "").strip().upper()
        != row_underlying
        or str(long_contract.get("option_type") or "").strip().upper()
        != expected_strategy[1]
        or str(short_contract.get("option_type") or "").strip().upper()
        != expected_strategy[1]
    ):
        raise ValueError("plan contract identity is inconsistent")
    strike_width = abs(short_strike - long_strike)
    correct_order = (
        short_strike > long_strike
        if direction == "up"
        else short_strike < long_strike
    )
    if not correct_order or not math.isclose(
        width, strike_width, rel_tol=1e-10, abs_tol=1e-6
    ):
        raise ValueError("plan strike order or width is inconsistent")
    calculated_debit = long_ask - short_bid
    if (
        entry_debit <= 0
        or entry_debit >= width
        or not math.isclose(
            entry_debit,
            calculated_debit,
            rel_tol=1e-10,
            abs_tol=1e-6,
        )
    ):
        raise ValueError("plan entry debit is inconsistent")
    calculated_costs = costs.multi_leg_round_trip(
        [("buy", long_ask, quantity), ("sell", short_bid, quantity)],
        [("buy", short_ask, quantity), ("sell", long_bid, quantity)],
    )
    calculated_max_loss = entry_debit * quantity + calculated_costs
    calculated_max_profit = (width - entry_debit) * quantity - calculated_costs
    calculated_reward_risk = calculated_max_profit / calculated_max_loss
    for field, actual, expected in (
        ("estimated costs", estimated_costs, calculated_costs),
        ("max loss", max_loss, calculated_max_loss),
        ("max profit", max_profit, calculated_max_profit),
        ("reward/risk", reward_risk, calculated_reward_risk),
    ):
        if not math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-6):
            raise ValueError(f"plan {field} is inconsistent")
    if min(estimated_costs, max_loss, max_profit, reward_risk) <= 0:
        raise ValueError("plan risk economics must be positive")
    return {
        "plan": plan,
        "expiry": decision_expiry,
        "planned_exit": planned_exit,
        "max_loss": max_loss,
        "width": width,
        "quantity": quantity,
        "long_id": long_id,
        "short_id": short_id,
        "long_contract": long_contract,
        "short_contract": short_contract,
        "long_entry": long_ask,
        "short_entry": short_bid,
        "entry_debit": entry_debit,
        "underlying": row_underlying,
    }


def _current_contract_matches_stored(contract, stored: dict) -> bool:
    try:
        return (
            int(stored["security_id"]) == int(contract.security_id)
            and str(stored["underlying"]).strip().upper()
            == str(contract.underlying).strip().upper()
            and _parsed_date(stored["expiry"]) == contract.expiry
            and str(stored["option_type"]).strip().upper()
            == str(contract.option_type).strip().upper()
            and math.isclose(
                float(stored["strike"]),
                float(contract.strike),
                rel_tol=1e-10,
                abs_tol=1e-6,
            )
            and int(stored["lot_size"]) == int(contract.lot_size)
            and math.isclose(
                float(stored["tick_size"]),
                float(contract.tick_size),
                rel_tol=1e-10,
                abs_tol=1e-9,
            )
            and str(stored["instrument"]).strip().upper()
            == str(contract.instrument).strip().upper()
        )
    except (KeyError, TypeError, ValueError, OverflowError):
        return False


class ShadowJournal:
    """Single-file durable journal for forward option-chain decisions."""

    def __init__(self, path: Path | None = None):
        self.path = path or (CACHE_DIR / "options_shadow.sqlite3")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=10.0)
        connection.execute("PRAGMA foreign_keys=ON")
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA busy_timeout=10000")
        return connection

    def _initialize(self) -> None:
        with closing(self._connect()) as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS shadow_decisions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    decided_at TEXT NOT NULL,
                    underlying TEXT NOT NULL,
                    expiry TEXT,
                    spot REAL,
                    status TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    signal_json TEXT,
                    plan_json TEXT,
                    chain_json TEXT NOT NULL,
                    strategy_id TEXT,
                    planned_exit TEXT,
                    config_hash TEXT,
                    model_id TEXT,
                    decision_key TEXT,
                    underlying_security_id INTEGER,
                    underlying_segment TEXT,
                    cost_model_json TEXT,
                    engine_revision TEXT,
                    marking_policy_json TEXT
                )
                """
            )
            columns = {
                row[1]
                for row in connection.execute(
                    "PRAGMA table_info(shadow_decisions)"
                ).fetchall()
            }
            migrations = {
                "strategy_id": "TEXT",
                "planned_exit": "TEXT",
                "config_hash": "TEXT",
                "model_id": "TEXT",
                "decision_key": "TEXT",
                "underlying_security_id": "INTEGER",
                "underlying_segment": "TEXT",
                "cost_model_json": "TEXT",
                "engine_revision": "TEXT",
                "marking_policy_json": "TEXT",
            }
            for column, definition in migrations.items():
                if column not in columns:
                    connection.execute(
                        f"ALTER TABLE shadow_decisions ADD COLUMN {column} {definition}"
                    )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_shadow_time "
                "ON shadow_decisions(decided_at)"
            )
            connection.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS idx_shadow_decision_key "
                "ON shadow_decisions(decision_key)"
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS shadow_marks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    decision_id INTEGER NOT NULL,
                    observed_at TEXT NOT NULL,
                    status TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    long_bid REAL,
                    short_ask REAL,
                    gross_pnl REAL,
                    estimated_costs REAL,
                    net_pnl REAL,
                    net_r REAL,
                    is_final INTEGER NOT NULL DEFAULT 0,
                    chain_json TEXT NOT NULL,
                    UNIQUE(decision_id, observed_at),
                    FOREIGN KEY(decision_id) REFERENCES shadow_decisions(id)
                )
                """
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_shadow_marks_decision "
                "ON shadow_marks(decision_id, observed_at)"
            )
            connection.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS idx_shadow_one_final "
                "ON shadow_marks(decision_id) WHERE is_final = 1"
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS shadow_attempts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    attempted_at TEXT NOT NULL,
                    strategy_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    decision_id INTEGER,
                    config_hash TEXT NOT NULL,
                    UNIQUE(attempted_at, strategy_id, config_hash)
                )
                """
            )
            connection.commit()

    def record(
        self,
        *,
        snapshot: OptionChainSnapshot,
        raw_chain: dict,
        status: str,
        reason: str,
        signal: UnderlyingSignal | None,
        plan: DebitSpreadPlan | None,
        strategy_id: str | None = None,
        planned_exit: str | None = None,
        config_hash: str | None = None,
        model_id: str | None = None,
        decision_key: str | None = None,
        underlying_security_id: int | None = None,
        underlying_segment: str | None = None,
        cost_model_json: str | None = None,
        engine_revision: str | None = None,
        marking_policy_json: str | None = None,
        max_unresolved_plans: int | None = None,
        return_inserted: bool = False,
    ) -> int | tuple[int, bool]:
        signal_json = json.dumps(asdict(signal), sort_keys=True) if signal else None
        plan_json = json.dumps(plan.to_dict(), sort_keys=True) if plan else None
        with closing(self._connect()) as connection:
            connection.execute("BEGIN IMMEDIATE")
            if decision_key:
                existing = connection.execute(
                    "SELECT id FROM shadow_decisions WHERE decision_key = ?",
                    (decision_key,),
                ).fetchone()
                if existing is not None:
                    decision_id = int(existing[0])
                    connection.commit()
                    return (
                        (decision_id, False)
                        if return_inserted
                        else decision_id
                    )
            if status == "SHADOW_PLAN" and max_unresolved_plans is not None:
                maximum = max(int(max_unresolved_plans), 0)
                current = int(
                    connection.execute(
                        """
                        SELECT COUNT(*)
                        FROM shadow_decisions d
                        WHERE d.status = 'SHADOW_PLAN'
                          AND d.plan_json IS NOT NULL
                          AND NOT EXISTS (
                              SELECT 1 FROM shadow_marks m
                              WHERE m.decision_id = d.id AND m.is_final = 1
                          )
                        """
                    ).fetchone()[0]
                )
                if current >= maximum:
                    connection.rollback()
                    raise ShadowCapacityError(current, maximum)
            cursor = connection.execute(
                """
                INSERT INTO shadow_decisions (
                    decided_at, underlying, expiry, spot, status, reason,
                    signal_json, plan_json, chain_json, strategy_id,
                    planned_exit, config_hash, model_id, decision_key
                    , underlying_security_id, underlying_segment,
                    cost_model_json, engine_revision, marking_policy_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    snapshot.timestamp.isoformat(),
                    snapshot.underlying,
                    snapshot.expiry.isoformat(),
                    snapshot.spot,
                    status,
                    reason,
                    signal_json,
                    plan_json,
                    json.dumps(raw_chain, sort_keys=True, default=str),
                    strategy_id,
                    planned_exit,
                    config_hash,
                    model_id,
                    decision_key,
                    underlying_security_id,
                    underlying_segment,
                    cost_model_json,
                    engine_revision,
                    marking_policy_json,
                ),
            )
            decision_id = int(cursor.lastrowid)
            inserted = True
            connection.commit()
            return (decision_id, inserted) if return_inserted else decision_id

    def recent(self, limit: int = 20) -> list[dict]:
        with closing(self._connect()) as connection:
            connection.row_factory = sqlite3.Row
            rows = connection.execute(
                """
                SELECT id, decided_at, underlying, expiry, spot, status, reason,
                       signal_json, plan_json, strategy_id, planned_exit,
                       config_hash, model_id, decision_key, engine_revision,
                       marking_policy_json
                FROM shadow_decisions
                ORDER BY id DESC
                LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
        return [dict(row) for row in rows]

    def by_decision_key(self, decision_key: str) -> dict | None:
        with closing(self._connect()) as connection:
            connection.row_factory = sqlite3.Row
            row = connection.execute(
                "SELECT * FROM shadow_decisions WHERE decision_key = ?",
                (decision_key,),
            ).fetchone()
        return dict(row) if row is not None else None

    def unresolved_plans(self, limit: int = 100) -> list[dict]:
        with closing(self._connect()) as connection:
            connection.row_factory = sqlite3.Row
            rows = connection.execute(
                """
                SELECT d.*
                FROM shadow_decisions d
                WHERE d.status = 'SHADOW_PLAN'
                  AND d.plan_json IS NOT NULL
                  AND NOT EXISTS (
                      SELECT 1 FROM shadow_marks m
                      WHERE m.decision_id = d.id AND m.is_final = 1
                  )
                ORDER BY COALESCE(d.planned_exit, d.expiry), d.id
                LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
        return [dict(row) for row in rows]

    def record_mark(
        self,
        *,
        decision_id: int,
        observed_at: str,
        status: str,
        reason: str,
        raw_chain: dict,
        long_bid: float | None = None,
        short_ask: float | None = None,
        gross_pnl: float | None = None,
        estimated_costs: float | None = None,
        net_pnl: float | None = None,
        net_r: float | None = None,
        is_final: bool = False,
        return_stored: bool = False,
    ) -> int | dict:
        values = (
            status,
            reason,
            long_bid,
            short_ask,
            gross_pnl,
            estimated_costs,
            net_pnl,
            net_r,
            int(bool(is_final)),
            json.dumps(raw_chain, sort_keys=True, default=str),
        )
        with closing(self._connect()) as connection:
            # Serialize the read/upgrade/insert sequence.  A mark can become
            # final later in the same minute, but a final observation must
            # never be overwritten by a less authoritative non-final retry.
            connection.execute("BEGIN IMMEDIATE")
            existing = connection.execute(
                """
                SELECT id, is_final FROM shadow_marks
                WHERE decision_id = ? AND observed_at = ?
                """,
                (int(decision_id), observed_at),
            ).fetchone()
            if existing is not None:
                mark_id = int(existing[0])
                if is_final and not bool(existing[1]):
                    prior_final = connection.execute(
                        """
                        SELECT id FROM shadow_marks
                        WHERE decision_id = ? AND is_final = 1 AND id != ?
                        """,
                        (int(decision_id), mark_id),
                    ).fetchone()
                    if prior_final is None:
                        connection.execute(
                            """
                            UPDATE shadow_marks
                            SET status = ?, reason = ?, long_bid = ?,
                                short_ask = ?, gross_pnl = ?,
                                estimated_costs = ?, net_pnl = ?, net_r = ?,
                                is_final = ?, chain_json = ?
                            WHERE id = ? AND is_final = 0
                            """,
                            (*values, mark_id),
                        )
                    else:
                        mark_id = int(prior_final[0])
            else:
                if is_final:
                    prior_final = connection.execute(
                        """
                        SELECT id FROM shadow_marks
                        WHERE decision_id = ? AND is_final = 1
                        """,
                        (int(decision_id),),
                    ).fetchone()
                    if prior_final is not None:
                        mark_id = int(prior_final[0])
                    else:
                        cursor = connection.execute(
                            """
                            INSERT INTO shadow_marks (
                                decision_id, observed_at, status, reason,
                                long_bid, short_ask, gross_pnl,
                                estimated_costs, net_pnl, net_r, is_final,
                                chain_json
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (int(decision_id), observed_at, *values),
                        )
                        mark_id = int(cursor.lastrowid)
                else:
                    cursor = connection.execute(
                        """
                        INSERT INTO shadow_marks (
                            decision_id, observed_at, status, reason, long_bid,
                            short_ask, gross_pnl, estimated_costs, net_pnl,
                            net_r, is_final, chain_json
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (int(decision_id), observed_at, *values),
                    )
                    mark_id = int(cursor.lastrowid)
            connection.row_factory = sqlite3.Row
            stored = connection.execute(
                "SELECT * FROM shadow_marks WHERE id = ?",
                (mark_id,),
            ).fetchone()
            if stored is None:
                connection.rollback()
                raise RuntimeError("persisted mark could not be re-read")
            connection.commit()
            return dict(stored) if return_stored else mark_id

    def recent_marks(self, limit: int = 50) -> list[dict]:
        with closing(self._connect()) as connection:
            connection.row_factory = sqlite3.Row
            rows = connection.execute(
                """
                SELECT m.*, d.strategy_id, d.planned_exit
                FROM shadow_marks m
                JOIN shadow_decisions d ON d.id = m.decision_id
                ORDER BY m.id DESC
                LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
        return [dict(row) for row in rows]

    def record_attempt(
        self,
        *,
        attempted_at: str,
        strategy_id: str,
        status: str,
        reason: str,
        config_hash: str,
        decision_id: int | None = None,
    ) -> int:
        with closing(self._connect()) as connection:
            connection.execute("BEGIN IMMEDIATE")
            existing = connection.execute(
                """
                SELECT id, status, decision_id FROM shadow_attempts
                WHERE attempted_at = ? AND strategy_id = ?
                  AND config_hash = ?
                """,
                (attempted_at, strategy_id, config_hash),
            ).fetchone()
            if existing is not None:
                attempt_id = int(existing[0])
                existing_is_decision = (
                    str(existing[1]).upper() in {"SHADOW_PLAN", "NO_TRADE"}
                    and existing[2] is not None
                )
                incoming_is_decision = (
                    str(status).upper() in {"SHADOW_PLAN", "NO_TRADE"}
                    and decision_id is not None
                )
                # An actual persisted decision is the authoritative audit
                # outcome.  A concurrent duplicate observer must never
                # overwrite it merely because it commits last.
                if incoming_is_decision or not existing_is_decision:
                    connection.execute(
                        """
                        UPDATE shadow_attempts
                        SET status = ?, reason = ?, decision_id = ?
                        WHERE id = ?
                        """,
                        (status, reason, decision_id, attempt_id),
                    )
            else:
                cursor = connection.execute(
                    """
                    INSERT INTO shadow_attempts (
                        attempted_at, strategy_id, status, reason,
                        decision_id, config_hash
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        attempted_at,
                        strategy_id,
                        status,
                        reason,
                        decision_id,
                        config_hash,
                    ),
                )
                attempt_id = int(cursor.lastrowid)
            connection.commit()
            return attempt_id

    def recent_attempts(self, limit: int = 50) -> list[dict]:
        with closing(self._connect()) as connection:
            connection.row_factory = sqlite3.Row
            rows = connection.execute(
                """
                SELECT * FROM shadow_attempts
                ORDER BY id DESC
                LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
        return [dict(row) for row in rows]


def kronos_underlying_signal(
    cfg: dict,
    client: DhanClient,
    *,
    security_id: int = 13,
    timeframes: tuple[str, ...] = ("1d",),
    pred_len_overrides: dict[str, int] | None = None,
    forecast_end_date: str | pd.Timestamp | None = None,
) -> UnderlyingSignal | None:
    """Cost-aware same-session signal on the underlying index."""
    forecaster = KronosForecaster(cfg["kronos"])
    observed_now = now_ist()
    details: dict[str, dict[str, float]] = {}
    weighted_moves = []
    weighted_scores = []
    weighted_references = []
    weighted_terminals = []
    weights = {"15m": 1.0, "1h": 1.5}
    engine_cfg = cfg.get("option_engine") or {}
    path_count = _integer_config(
        engine_cfg.get("kronos_scenario_paths", 1),
        "kronos_scenario_paths",
        minimum=1,
        maximum=100,
    )
    pred_len_overrides = pred_len_overrides or {}

    for timeframe in timeframes:
        frame = fetch_timeframe(
            client,
            str(security_id),
            timeframe,
            exchange_segment="IDX_I",
            instrument="INDEX",
        )
        if frame.empty:
            continue
        last_timestamp = pd.Timestamp(frame.index[-1])
        if timeframe == "1d":
            expected_last_session = previous_nse_fno_session(
                observed_now.date()
            )
            if last_timestamp.date() != expected_last_session:
                continue
        else:
            max_intraday_age = _finite_config(
                engine_cfg.get("max_intraday_input_age_seconds", 7_200),
                "max_intraday_input_age_seconds",
                minimum=0.0,
                maximum=86_400.0,
            )
            intraday_age = (
                observed_now - last_timestamp.to_pydatetime()
            ).total_seconds()
            if intraday_age < 0 or intraday_age > max_intraday_age:
                continue
        required_values = frame[
            ["open", "high", "low", "close", "volume", "amount"]
        ].tail(60)
        if not np.isfinite(required_values.to_numpy(dtype=float)).all():
            continue
        forecast_timestamps = None
        if timeframe == "1d" and forecast_end_date is not None:
            target_date = pd.Timestamp(forecast_end_date).date()
            session_dates = nse_fno_sessions_between(
                last_timestamp.date(),
                target_date,
            )
            forecast_timestamps = pd.Series(
                pd.to_datetime(
                    [
                        datetime.combine(session_date, last_timestamp.time())
                        for session_date in session_dates
                    ]
                )
            )
            pred_len = len(forecast_timestamps)
        else:
            pred_len = int(
                pred_len_overrides.get(
                    timeframe, cfg["timeframes"][timeframe]["pred_len"]
                )
            )
        if pred_len < 1:
            continue
        if path_count >= 2:
            distribution = forecaster.forecast_distribution(
                frame,
                timeframe,
                pred_len,
                path_count=path_count,
                y_timestamps=forecast_timestamps,
            )
            if distribution is None:
                continue
            move = distribution.terminal_q50_pct
            predicted_rv = distribution.rv_q50_pct
            predicted_range = distribution.range_q50_pct
            mean_path_move = float(
                np.median([path.exp_move_pct for path in distribution.paths])
            )
            path_confidence = float(
                max(distribution.p_terminal_up, 1.0 - distribution.p_terminal_up)
            )
        else:
            forecast = forecaster.forecast(
                frame,
                timeframe,
                pred_len,
                y_timestamps=forecast_timestamps,
            )
            if forecast is None:
                continue
            move = (
                forecast.terminal_move_pct
                if np.isfinite(forecast.terminal_move_pct)
                else forecast.exp_move_pct
            )
            predicted_rv = forecast.predicted_rv_pct
            predicted_range = forecast.predicted_range_pct
            mean_path_move = forecast.exp_move_pct
            path_confidence = 1.0
        closes = frame["close"].tail(120).to_numpy(dtype=float)
        log_returns = np.diff(np.log(closes[closes > 0]))
        historical_horizon_vol = (
            float(np.std(log_returns, ddof=1) * math.sqrt(pred_len) * 100.0)
            if len(log_returns) > 10
            else float("nan")
        )
        scale = np.nanmax(
            [historical_horizon_vol, predicted_rv, 0.01]
        )
        # Shrink stochastic-path signals toward zero when their directions
        # disagree.  This is still a heuristic until coverage is calibrated.
        normalized = float(move / scale * max(2.0 * path_confidence - 1.0, 0.0))
        weight = weights.get(timeframe, 1.0)
        reference_price = float(frame["close"].iloc[-1])
        terminal_spot = reference_price * (1.0 + float(move) / 100.0)
        weighted_moves.append((weight, float(move)))
        weighted_scores.append((weight, normalized))
        weighted_references.append((weight, reference_price))
        weighted_terminals.append((weight, terminal_spot))
        details[timeframe] = {
            "reference_price": reference_price,
            "forecast_terminal_spot": terminal_spot,
            "mean_path_move_pct": float(mean_path_move),
            "terminal_move_pct": float(move),
            "predicted_rv_pct": float(predicted_rv),
            "predicted_range_pct": float(predicted_range),
            "historical_horizon_vol_pct": historical_horizon_vol,
            "path_direction_confidence": path_confidence,
            "forecast_horizon_bars": float(pred_len),
            "normalized_score": normalized,
        }

    if len(details) != len(timeframes):
        return None
    score = sum(weight * value for weight, value in weighted_scores) / sum(
        weight for weight, _ in weighted_scores
    )
    expected_move = sum(weight * value for weight, value in weighted_moves) / sum(
        weight for weight, _ in weighted_moves
    )
    reference_price = sum(
        weight * value for weight, value in weighted_references
    ) / sum(weight for weight, _ in weighted_references)
    forecast_terminal_spot = sum(
        weight * value for weight, value in weighted_terminals
    ) / sum(weight for weight, _ in weighted_terminals)
    finite_values = [
        score,
        expected_move,
        reference_price,
        forecast_terminal_spot,
        *[
            value
            for detail in details.values()
            for value in detail.values()
        ],
    ]
    if (
        not np.isfinite(np.asarray(finite_values, dtype=float)).all()
        or reference_price <= 0
        or forecast_terminal_spot <= 0
    ):
        return None
    direction = "up" if score > 0 else "down"
    signs = [np.sign(value["terminal_move_pct"]) for value in details.values()]
    desired = 1 if direction == "up" else -1
    consensus = float(np.mean([sign == desired for sign in signs]))
    return UnderlyingSignal(
        timestamp=now_ist().isoformat(),
        direction=direction,
        score=float(score),
        consensus=consensus,
        expected_move_pct=float(expected_move),
        timeframe_details=details,
        reference_price=float(reference_price),
        forecast_terminal_spot=float(forecast_terminal_spot),
        forecast_end_date=(
            pd.Timestamp(forecast_end_date).date().isoformat()
            if forecast_end_date is not None
            else ""
        ),
    )


def _fresh_full_depth_quotes(
    client: DhanClient,
    quotes: tuple,
    *,
    engine_cfg: dict,
    chain_requested_at: datetime | None = None,
) -> tuple[dict[int, object], dict, datetime]:
    """Refresh option legs from Dhan's full quote endpoint and verify trades."""
    ids = [quote.contract.security_id for quote in quotes]
    requested_at = now_ist()
    try:
        raw_quotes = client.market_quote(ids, "NSE_FNO")
    except Exception as exc:
        failed_at = now_ist()
        error = OptionDataError(f"full quote request failed: {exc}")
        error.observed_at = failed_at
        error.retryable = True
        raise error from exc
    received_at = now_ist()

    def fail_after_receipt(message: str) -> None:
        error = OptionDataError(message)
        error.observed_at = received_at
        # This helper is limited to quote transport, freshness, and payload
        # integrity failures.  A fresh retry can recover inside the window;
        # strategy/liquidity rejections are raised by the caller instead.
        error.retryable = True
        raise error

    if not is_market_open(received_at):
        fail_after_receipt(
            "full quote was received outside the regular NSE session"
        )
    if not isinstance(raw_quotes, dict):
        fail_after_receipt("full quote response is not an object")

    latency = (received_at - requested_at).total_seconds()
    try:
        max_latency = _finite_policy_number(
            engine_cfg.get("max_quote_latency_seconds", 5.0),
            "max_quote_latency_seconds",
        )
    except ValueError as exc:
        fail_after_receipt(str(exc))
    if latency < 0 or latency > max_latency:
        fail_after_receipt(
            f"full-quote latency {latency:.1f}s exceeds {max_latency:.1f}s"
        )
    if chain_requested_at is not None:
        chain_age = (received_at - chain_requested_at).total_seconds()
        try:
            chain_latency_budget = _finite_policy_number(
                engine_cfg.get("max_chain_latency_seconds", 10.0),
                "max_chain_latency_seconds",
            )
            default_chain_age = chain_latency_budget + max_latency
            max_chain_age = _finite_policy_number(
                engine_cfg.get(
                    "max_chain_age_seconds",
                    engine_cfg.get(
                        "max_chain_to_quote_seconds", default_chain_age
                    ),
                ),
                "max_chain_age_seconds",
            )
        except ValueError as exc:
            fail_after_receipt(str(exc))
        if chain_age < 0 or chain_age > max_chain_age:
            fail_after_receipt(
                f"option-chain age at full-quote receipt {chain_age:.1f}s "
                f"exceeds {max_chain_age:.1f}s"
            )
    try:
        max_trade_age = _finite_policy_number(
            engine_cfg.get("max_last_trade_age_seconds", 300.0),
            "max_last_trade_age_seconds",
            allow_zero=True,
        )
    except ValueError as exc:
        fail_after_receipt(str(exc))
    refreshed = {}
    for quote in quotes:
        security_id = quote.contract.security_id
        raw = raw_quotes.get(str(security_id))
        if not isinstance(raw, dict):
            fail_after_receipt(f"securityId {security_id}: full quote missing")
        try:
            last_trade = pd.to_datetime(
                raw.get("last_trade_time"), dayfirst=True, errors="coerce"
            )
        except Exception as exc:
            fail_after_receipt(
                f"securityId {security_id}: invalid last-trade time ({exc})"
            )
        if not isinstance(last_trade, (pd.Timestamp, datetime)) or pd.isna(
            last_trade
        ):
            fail_after_receipt(
                f"securityId {security_id}: invalid last-trade time"
            )
        try:
            age = (
                received_at - pd.Timestamp(last_trade).to_pydatetime()
            ).total_seconds()
        except (TypeError, ValueError, OverflowError) as exc:
            fail_after_receipt(
                f"securityId {security_id}: invalid last-trade time ({exc})"
            )
        if age < -60 or age > max_trade_age:
            fail_after_receipt(
                f"securityId {security_id}: last trade age {age:.0f}s "
                f"exceeds {max_trade_age:.0f}s"
            )
        depth = raw.get("depth") or {}
        if not isinstance(depth, dict):
            fail_after_receipt(f"securityId {security_id}: invalid market depth")
        buys = depth.get("buy") or []
        sells = depth.get("sell") or []
        if not isinstance(buys, list) or not isinstance(sells, list):
            fail_after_receipt(f"securityId {security_id}: invalid market depth")
        buy = buys[0] if buys else {}
        sell = sells[0] if sells else {}
        if not isinstance(buy, dict) or not isinstance(sell, dict):
            fail_after_receipt(f"securityId {security_id}: invalid market depth")
        try:
            bid = float(buy.get("price") or 0.0)
            bid_quantity = int(buy.get("quantity") or 0)
            ask = float(sell.get("price") or 0.0)
            ask_quantity = int(sell.get("quantity") or 0)
            last = float(raw.get("last_price") or 0.0)
            volume = int(raw.get("volume") or 0)
            oi = int(raw.get("oi") or 0)
        except (TypeError, ValueError, OverflowError) as exc:
            fail_after_receipt(
                f"securityId {security_id}: invalid numeric quote field ({exc})"
            )
        if (
            not np.isfinite([bid, ask, last]).all()
            or min(bid, ask, last, bid_quantity, ask_quantity, volume, oi) < 0
        ):
            fail_after_receipt(
                f"securityId {security_id}: non-finite or negative quote field"
            )
        if bid > 0 and ask > 0 and bid > ask:
            fail_after_receipt(
                f"securityId {security_id}: crossed full-quote book"
            )
        refreshed[security_id] = replace(
            quote,
            timestamp=received_at,
            bid=bid,
            bid_quantity=bid_quantity,
            ask=ask,
            ask_quantity=ask_quantity,
            last=last,
            volume=volume,
            oi=oi,
        )
    return refreshed, raw_quotes, received_at


def run_shadow_scan(
    cfg: dict,
    client: DhanClient,
    *,
    journal: ShadowJournal | None = None,
) -> dict:
    """Run one live-data decision and persist it without placing an order."""
    engine_cfg = cfg.get("option_engine") or {}
    observed_now = now_ist()
    journal = journal or ShadowJournal()
    strategy_id = str(
        engine_cfg.get("strategy_id", "kronos_expiry_debit_v0_unvalidated")
    )
    cost_model = OptionCostModel()
    config_payload = {
        "option_engine": engine_cfg,
        "kronos": cfg.get("kronos") or {},
        "timeframes": cfg.get("timeframes") or {},
        "cost_model": asdict(cost_model),
        "engine_revision": SHADOW_ENGINE_REVISION,
        "calendar_revision": NSE_FNO_CALENDAR_REVISION,
    }
    config_hash = hashlib.sha256(
        json.dumps(config_payload, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()
    attempted_at = observed_now.replace(second=0, microsecond=0).isoformat()

    def finish(status: str, reason: str, **payload) -> dict:
        decision_id = payload.get("id")
        attempt_id = journal.record_attempt(
            attempted_at=attempted_at,
            strategy_id=strategy_id,
            status=status,
            reason=reason,
            config_hash=config_hash,
            decision_id=int(decision_id) if decision_id is not None else None,
        )
        return {
            "attempt_id": attempt_id,
            "status": status,
            "reason": reason,
            **payload,
        }

    if str(engine_cfg.get("mode", "shadow")).lower() != "shadow":
        return finish("DISABLED", "option engine supports shadow mode only")
    try:
        if not strategy_id.strip():
            raise ValueError("strategy_id must not be empty")
        decision_clock, decision_start, decision_end = _decision_window(
            engine_cfg
        )
        frozen_marking_policy = _marking_policy(engine_cfg)
        frozen_marking_policy_json = json.dumps(
            frozen_marking_policy,
            sort_keys=True,
        )
        underlying = str(engine_cfg.get("underlying", "NIFTY")).strip().upper()
        if not underlying:
            raise ValueError("underlying must not be empty")
        security_id = _integer_config(
            engine_cfg.get("underlying_security_id", 13),
            "underlying_security_id",
            minimum=1,
            maximum=2_147_483_647,
        )
        underlying_segment = str(
            engine_cfg.get("underlying_segment", "IDX_I")
        ).strip().upper()
        if underlying_segment not in {"IDX_I", "NSE_EQ"}:
            raise ValueError("underlying_segment must be IDX_I or NSE_EQ")
        timeframes = tuple(engine_cfg.get("kronos_timeframes", ["1d"]))
        if not timeframes or any(
            timeframe not in cfg.get("timeframes", {})
            for timeframe in timeframes
        ):
            raise ValueError("kronos_timeframes contains an unknown timeframe")
        min_dte = _integer_config(
            engine_cfg.get("min_dte_calendar", 2),
            "min_dte_calendar",
            minimum=0,
            maximum=365,
        )
        max_dte = _integer_config(
            engine_cfg.get("max_dte_calendar", 14),
            "max_dte_calendar",
            minimum=0,
            maximum=365,
        )
        if max_dte < min_dte:
            raise ValueError("max_dte_calendar must be at least min_dte_calendar")
        exit_sessions = _integer_config(
            engine_cfg.get("exit_before_expiry_sessions", 1),
            "exit_before_expiry_sessions",
            minimum=0,
            maximum=30,
        )
        max_unresolved = _integer_config(
            engine_cfg.get("max_unresolved_plans", 1),
            "max_unresolved_plans",
            minimum=0,
            maximum=1_000,
        )
        max_reference_gap_pct = _finite_config(
            engine_cfg.get("max_forecast_reference_gap_pct", 3.0),
            "max_forecast_reference_gap_pct",
            minimum=0.0,
            maximum=100.0,
        )
        min_score = _finite_config(
            engine_cfg.get("min_abs_kronos_score", 0.20),
            "min_abs_kronos_score",
            minimum=0.0,
            maximum=1_000_000.0,
        )
        min_consensus = _finite_config(
            engine_cfg.get("min_consensus", 1.0),
            "min_consensus",
            minimum=0.0,
            maximum=1.0,
        )
        lots = _integer_config(
            engine_cfg.get("lots", 1),
            "lots",
            minimum=1,
            maximum=1_000,
        )
        min_volume = _integer_config(
            engine_cfg.get("min_volume", 1_000),
            "min_volume",
            minimum=0,
            maximum=2_147_483_647,
        )
        min_oi = _integer_config(
            engine_cfg.get("min_oi", 5_000),
            "min_oi",
            minimum=0,
            maximum=2_147_483_647,
        )
        risk_budget = _finite_config(
            engine_cfg.get("risk_budget_rupees", 10_000),
            "risk_budget_rupees",
            minimum=0.01,
            maximum=1_000_000_000_000.0,
        )
        min_reward_risk = _finite_config(
            engine_cfg.get("min_reward_risk", 0.35),
            "min_reward_risk",
            minimum=0.0,
            maximum=1_000_000.0,
        )
        max_quote_spread = _finite_config(
            engine_cfg.get("max_quote_spread_pct", 12.0),
            "max_quote_spread_pct",
            minimum=0.0,
            maximum=199.999999,
        )
        _integer_config(
            engine_cfg.get("kronos_scenario_paths", 1),
            "kronos_scenario_paths",
            minimum=1,
            maximum=100,
        )
    except (TypeError, ValueError) as exc:
        return finish("NO_DATA", f"invalid option engine config: {exc}")
    try:
        reviewed_session = is_nse_fno_session(observed_now.date())
    except CalendarCoverageError as exc:
        return finish("NO_DATA", str(exc))
    if not reviewed_session:
        return finish(
            "NO_MARKET",
            "the reviewed NSE F&O calendar marks today as closed",
        )
    if not is_market_open(observed_now):
        return finish(
            "NO_MARKET",
            "regular NSE session is closed; stale option books are rejected",
        )
    if not _inside_decision_window(
        observed_now,
        session_date=observed_now.date(),
        start_minute=decision_start,
        end_minute=decision_end,
    ):
        return finish(
            "NO_WINDOW",
            (
                f"shadow entry decisions are frozen to {decision_clock.strftime('%H:%M')} "
                f"for {decision_end - decision_start} minutes"
            ),
        )
    try:
        expiries = client.expiry_list(security_id, underlying_segment)
        expiry = select_expiry(
            expiries,
            today=observed_now.date(),
            min_calendar_days=min_dte,
            max_calendar_days=max_dte,
        )
    except Exception as exc:
        return finish("NO_DATA", f"expiry discovery failed: {exc}")
    try:
        exit_date = previous_nse_fno_session(
            expiry,
            exit_sessions,
        )
    except CalendarCoverageError as exc:
        return finish("NO_DATA", str(exc))
    decision_key = (
        f"{strategy_id}|{observed_now.date().isoformat()}|"
        f"{expiry.isoformat()}|{config_hash[:16]}"
    )
    existing = journal.by_decision_key(decision_key)
    if existing is not None:
        reason = (
                f"daily decision already stored as {existing['status']}; "
                "the signal is not re-entered"
        )
        return finish(
            "DUPLICATE",
            reason,
            id=int(existing["id"]),
            stored_status=str(existing["status"]),
        )
    unresolved = journal.unresolved_plans(limit=max_unresolved + 1)
    if max_unresolved == 0 or len(unresolved) >= max_unresolved:
        return finish(
            "NO_CAPACITY",
            f"{len(unresolved)} unresolved plan(s); cap is {max_unresolved}",
        )
    record_metadata = {
        "strategy_id": strategy_id,
        "planned_exit": exit_date.isoformat(),
        "config_hash": config_hash,
        "model_id": str((cfg.get("kronos") or {}).get("model", "unknown")),
        "decision_key": decision_key,
        "underlying_security_id": security_id,
        "underlying_segment": underlying_segment,
        "cost_model_json": json.dumps(asdict(cost_model), sort_keys=True),
        "engine_revision": SHADOW_ENGINE_REVISION,
        "marking_policy_json": frozen_marking_policy_json,
    }

    def persist_decision(
        *,
        status: str,
        reason: str,
        signal_value: UnderlyingSignal | None,
        plan_value: DebitSpreadPlan | None,
        market_data: dict,
    ) -> tuple[int, dict | None]:
        result = journal.record(
            snapshot=snapshot,
            raw_chain=market_data,
            status=status,
            reason=reason,
            signal=signal_value,
            plan=plan_value,
            max_unresolved_plans=(
                max_unresolved if status == "SHADOW_PLAN" else None
            ),
            return_inserted=True,
            **record_metadata,
        )
        decision_id, inserted = result
        if inserted:
            return decision_id, None
        stored = journal.by_decision_key(decision_key)
        return decision_id, {
            "id": decision_id,
            "status": "DUPLICATE",
            "stored_status": stored["status"] if stored else "UNKNOWN",
            "reason": "a concurrent worker already stored the daily decision",
        }
    try:
        signal = kronos_underlying_signal(
            cfg,
            client,
            security_id=security_id,
            timeframes=timeframes,
            forecast_end_date=exit_date,
        )
    except Exception as exc:
        return finish("NO_DATA", f"Kronos signal failed: {exc}")
    if signal is None:
        return finish(
            "NO_DATA",
            "Kronos signal could not be computed for every configured timeframe",
        )
    if (
        not np.isfinite(
            [
                signal.score,
                signal.consensus,
                signal.expected_move_pct,
                signal.reference_price,
                signal.forecast_terminal_spot,
            ]
        ).all()
        or not 0.0 <= signal.consensus <= 1.0
        or signal.reference_price <= 0
        or signal.forecast_terminal_spot <= 0
    ):
        return finish("NO_DATA", "Kronos signal contains invalid numeric values")
    post_forecast_at = now_ist()
    if not _inside_decision_window(
        post_forecast_at,
        session_date=observed_now.date(),
        start_minute=decision_start,
        end_minute=decision_end,
    ):
        return finish(
            "NO_WINDOW",
            "Kronos forecast completed after the frozen decision window",
        )

    # Load/cross-check the contract master before collecting the live chain so
    # parsing cannot make an old response appear fresher after a slow refresh.
    try:
        master = InstrumentMaster.load()
        chain_requested_at = now_ist()
        raw_chain = client.option_chain(
            security_id, underlying_segment, expiry.isoformat()
        )
        chain_received_at = now_ist()
    except Exception as exc:
        return finish("NO_DATA", f"option-chain request failed: {exc}")
    if not _inside_decision_window(
        chain_received_at,
        session_date=observed_now.date(),
        start_minute=decision_start,
        end_minute=decision_end,
    ):
        return finish(
            "NO_WINDOW",
            "option chain was received after the frozen decision window",
        )
    chain_latency = (chain_received_at - chain_requested_at).total_seconds()
    max_chain_latency = float(
        frozen_marking_policy["max_chain_latency_seconds"]
    )
    if chain_latency < 0 or chain_latency > max_chain_latency:
        return finish(
            "NO_DATA",
            (
                f"option-chain response took {chain_latency:.1f}s, above "
                f"{max_chain_latency:.1f}s freshness budget"
            ),
        )
    try:
        snapshot = parse_option_chain(
            raw_chain,
            underlying=underlying,
            underlying_security_id=security_id,
            underlying_segment=underlying_segment,
            expiry=expiry,
            master=master,
            timestamp=chain_received_at,
        )
        live_spot_raw = client.ltp(
            [str(security_id)], underlying_segment
        ).get(
            str(security_id)
        )
        live_spot = float(live_spot_raw)
        ltp_received_at = now_ist()
    except Exception as exc:
        return finish("NO_DATA", f"chain validation failed: {exc}")
    if not _inside_decision_window(
        ltp_received_at,
        session_date=observed_now.date(),
        start_minute=decision_start,
        end_minute=decision_end,
    ):
        return finish(
            "NO_WINDOW",
            "independent live LTP was received after the frozen decision window",
        )
    max_spot_gap_pct = float(
        frozen_marking_policy["max_chain_spot_gap_pct"]
    )
    if (
        live_spot is None
        or not np.isfinite(live_spot)
        or live_spot <= 0
        or abs(snapshot.spot / live_spot - 1.0) * 100.0 > max_spot_gap_pct
    ):
        return finish(
            "NO_DATA",
            "option-chain spot failed independent live-LTP freshness check",
        )
    if (
        not np.isfinite(signal.reference_price)
        or abs(signal.reference_price / live_spot - 1.0) * 100.0
        > max_reference_gap_pct
    ):
        return finish(
            "NO_DATA",
            (
                "Kronos reference close is too far from live spot; "
                "the expiry path is not re-anchored intraday"
            ),
        )
    if abs(signal.score) < min_score or signal.consensus < min_consensus:
        reason = (
            f"signal below gate: |score|={abs(signal.score):.3f}/{min_score:.3f}, "
            f"consensus={signal.consensus:.0%}/{min_consensus:.0%}"
        )
        decision_id, duplicate = persist_decision(
            status="NO_TRADE",
            reason=reason,
            signal_value=signal,
            plan_value=None,
            market_data=raw_chain,
        )
        if duplicate:
            return finish(
                "DUPLICATE",
                duplicate["reason"],
                id=duplicate["id"],
                stored_status=duplicate["stored_status"],
            )
        return finish("NO_TRADE", reason, id=decision_id, signal=signal)

    try:
        plan = build_directional_debit_spread(
            snapshot,
            signal.direction,
            lots=lots,
            max_spread_pct=max_quote_spread,
            min_volume=min_volume,
            min_oi=min_oi,
            risk_budget=risk_budget,
            min_reward_risk=min_reward_risk,
            signal_score=signal.score,
            costs=cost_model,
        )
        refreshed, raw_full_quotes, entry_quote_received_at = (
            _fresh_full_depth_quotes(
                client,
                (plan.long_quote, plan.short_quote),
                engine_cfg=frozen_marking_policy,
                chain_requested_at=chain_requested_at,
            )
        )
        if not _inside_decision_window(
            entry_quote_received_at,
            session_date=observed_now.date(),
            start_minute=decision_start,
            end_minute=decision_end,
        ):
            return finish(
                "NO_WINDOW",
                "entry quote was received after the frozen decision window",
            )
        live_long = refreshed[plan.long_quote.contract.security_id]
        live_short = refreshed[plan.short_quote.contract.security_id]
        if (
            live_long.volume < min_volume
            or live_short.volume < min_volume
            or live_long.oi < min_oi
            or live_short.oi < min_oi
        ):
            raise OptionDataError("full quote failed volume/OI liquidity gate")
        plan = reprice_debit_spread_plan(
            plan,
            live_long,
            live_short,
            max_spread_pct=max_quote_spread,
            costs=cost_model,
        )
        if plan.max_loss > risk_budget:
            raise OptionDataError(
                f"repriced max loss Rs {plan.max_loss:.2f} exceeds "
                f"risk budget Rs {risk_budget:.2f}"
            )
        if plan.reward_risk < min_reward_risk:
            raise OptionDataError(
                f"repriced reward/risk {plan.reward_risk:.2f} is below "
                f"{min_reward_risk:.2f}"
            )
    except OptionDataError as exc:
        receipt_time = getattr(exc, "observed_at", None)
        if receipt_time is not None and not _inside_decision_window(
            receipt_time,
            session_date=observed_now.date(),
            start_minute=decision_start,
            end_minute=decision_end,
        ):
            return finish(
                "NO_WINDOW",
                "entry market data was received after the frozen decision window",
            )
        if bool(getattr(exc, "retryable", False)):
            return finish(
                "NO_DATA",
                f"entry market data unavailable: {exc}",
                signal=signal,
            )
        reason = f"structure rejected: {exc}"
        decision_id, duplicate = persist_decision(
            status="NO_TRADE",
            reason=reason,
            signal_value=signal,
            plan_value=None,
            market_data=raw_chain,
        )
        if duplicate:
            return finish(
                "DUPLICATE",
                duplicate["reason"],
                id=duplicate["id"],
                stored_status=duplicate["stored_status"],
            )
        return finish("NO_TRADE", reason, id=decision_id, signal=signal)

    reason = (
        "unvalidated expiry-horizon hypothesis; pre-expiry option value is not "
        "inferred from terminal spot and live execution is unavailable"
    )
    try:
        decision_id, duplicate = persist_decision(
            status="SHADOW_PLAN",
            reason=reason,
            signal_value=signal,
            plan_value=plan,
            market_data={
                "option_chain": raw_chain,
                "entry_full_quotes": raw_full_quotes,
            },
        )
    except ShadowCapacityError as exc:
        return finish("NO_CAPACITY", str(exc))
    if duplicate:
        return finish(
            "DUPLICATE",
            duplicate["reason"],
            id=duplicate["id"],
            stored_status=duplicate["stored_status"],
        )
    return finish(
        "SHADOW_PLAN",
        reason,
        id=decision_id,
        signal=signal,
        plan=plan,
    )


def mark_shadow_plans(
    cfg: dict,
    client: DhanClient,
    *,
    journal: ShadowJournal | None = None,
    limit: int = 100,
) -> list[dict]:
    """Mark unresolved paper spreads from current executable bid/ask quotes."""
    journal = journal or ShadowJournal()
    rows = journal.unresolved_plans(limit=limit)
    if not rows:
        return []
    observed_now = now_ist()
    try:
        reviewed_session = is_nse_fno_session(observed_now.date())
    except CalendarCoverageError as exc:
        return [{"status": "NO_CALENDAR", "reason": str(exc)}]
    if not reviewed_session:
        return [
            {
                "status": "NO_MARKET",
                "reason": "the reviewed NSE F&O calendar marks today as closed",
            }
        ]
    if not is_market_open(observed_now):
        return [
            {
                "status": "NO_MARKET",
                "reason": "regular NSE session is closed; shadow marks require live books",
            }
        ]

    engine_cfg = cfg.get("option_engine") or {}
    # These are used only for legacy rows created before identity persistence.
    # Parse them inside each row's validation block so a malformed current
    # config cannot block correctly frozen newer rows.
    fallback_security_id = engine_cfg.get("underlying_security_id", 13)
    fallback_segment = engine_cfg.get("underlying_segment", "IDX_I")
    results: list[dict] = []
    chain_cache: dict[tuple[int, str, str, str], tuple] = {}
    master: InstrumentMaster | None = None
    master_error: Exception | None = None

    def classify(
        mark_time: datetime,
        planned_exit: date,
        policy: dict,
    ) -> tuple[bool, bool, bool]:
        exit_window_clock = _policy_clock(
            policy["planned_exit_mark_time"],
            "planned_exit_mark_time",
        )
        final_clock = _policy_clock(
            policy["final_mark_time"],
            "final_mark_time",
        )
        failure_clock = _policy_clock(
            policy["final_failure_time"],
            "final_failure_time",
        )
        is_final = (
            mark_time.date() > planned_exit
            or (
                mark_time.date() == planned_exit
                and mark_time.time() >= final_clock
            )
        )
        failure_is_final = (
            mark_time.date() > planned_exit
            or (
                mark_time.date() == planned_exit
                and mark_time.time() >= failure_clock
            )
        )
        in_exit_window = (
            mark_time.date() == planned_exit
            and mark_time.time() >= exit_window_clock
        )
        return is_final, failure_is_final, in_exit_window

    def minute_key(mark_time: datetime) -> str:
        return mark_time.replace(second=0, microsecond=0).isoformat()

    def persist_mark(**kwargs) -> dict:
        stored = journal.record_mark(return_stored=True, **kwargs)
        assert isinstance(stored, dict)
        output = {
            "mark_id": int(stored["id"]),
            "decision_id": int(stored["decision_id"]),
            "status": str(stored["status"]),
            "reason": str(stored["reason"]),
            "observed_at": str(stored["observed_at"]),
            "is_final": int(stored["is_final"]),
        }
        for field in (
            "long_bid",
            "short_ask",
            "gross_pnl",
            "estimated_costs",
            "net_pnl",
            "net_r",
        ):
            if stored[field] is not None:
                output[field] = float(stored[field])
        return output

    def record_invalid_row(
        row: dict,
        *,
        reason: str,
        decoded_plan: dict | None,
        policy: dict | None,
        mark_time: datetime,
    ) -> dict:
        fallback_dates = [
            parsed
            for parsed in (
                _parsed_date(row.get("planned_exit")),
                _parsed_date(
                    decoded_plan.get("expiry") if decoded_plan else None
                ),
                _parsed_date(row.get("expiry")),
            )
            if parsed is not None
        ]
        fallback_exit = min(fallback_dates) if fallback_dates else None
        max_loss = _conservative_plan_max_loss(decoded_plan)
        if fallback_exit is None:
            # With no trustworthy date the row can never become "due".
            # Quarantine it immediately so corruption cannot occupy the
            # unresolved-plan cap forever.  Use the conservative vertical
            # upper bound when recoverable; otherwise leave P&L explicitly
            # unavailable so promotion's zero-gap gate remains failed.
            if max_loss is not None:
                return persist_mark(
                    decision_id=int(row["id"]),
                    observed_at=minute_key(mark_time),
                    status="FINAL_ROW_INVALID_MAX_LOSS",
                    reason=reason,
                    raw_chain={},
                    net_pnl=-max_loss,
                    net_r=-1.0,
                    is_final=True,
                )
            return persist_mark(
                decision_id=int(row["id"]),
                observed_at=minute_key(mark_time),
                status="FINAL_ROW_INVALID_UNPRICED",
                reason=reason,
                raw_chain={},
                is_final=True,
            )
        failure_is_final = (
            (
                mark_time.date() > fallback_exit
                or (
                    policy is not None
                    and classify(mark_time, fallback_exit, policy)[1]
                )
            )
            if fallback_exit is not None
            else False
        )
        if failure_is_final:
            if max_loss is not None:
                return persist_mark(
                    decision_id=int(row["id"]),
                    observed_at=minute_key(mark_time),
                    status="FINAL_ROW_INVALID_MAX_LOSS",
                    reason=reason,
                    raw_chain={},
                    net_pnl=-max_loss,
                    net_r=-1.0,
                    is_final=True,
                )
            return persist_mark(
                decision_id=int(row["id"]),
                observed_at=minute_key(mark_time),
                status="FINAL_ROW_INVALID_UNPRICED",
                reason=reason,
                raw_chain={},
                is_final=True,
            )
        return persist_mark(
            decision_id=int(row["id"]),
            observed_at=minute_key(mark_time),
            status="MARK_ROW_INVALID",
            reason=reason,
            raw_chain={},
            is_final=False,
        )

    for row in rows:
        decoded_plan: dict | None = None
        policy: dict | None = None
        try:
            policy = _load_marking_policy(row.get("marking_policy_json"))
            decoded = json.loads(row["plan_json"])
            if not isinstance(decoded, dict):
                raise ValueError("plan JSON is not an object")
            decoded_plan = decoded
            costs = _load_cost_model(row.get("cost_model_json"))
            validated = _validate_persisted_plan(row, decoded_plan, costs)
            row_security_id_value = int(
                row.get("underlying_security_id") or fallback_security_id
            )
            row_segment_value = str(
                row.get("underlying_segment") or fallback_segment
            ).strip().upper()
            if (
                row_security_id_value <= 0
                or row_segment_value not in {"IDX_I", "NSE_EQ"}
            ):
                raise ValueError("decision underlying identity is invalid")
        except Exception as exc:
            results.append(
                record_invalid_row(
                    row,
                    reason=f"persisted plan/date row is invalid: {exc}",
                    decoded_plan=decoded_plan,
                    policy=policy,
                    mark_time=observed_now,
                )
            )
            continue

        decision_expiry = validated["expiry"]
        planned_exit = validated["planned_exit"]
        max_loss_value = validated["max_loss"]
        width_value = validated["width"]
        quantity_value = validated["quantity"]
        long_id_value = validated["long_id"]
        short_id_value = validated["short_id"]
        underlying_value = validated["underlying"]
        assert policy is not None
        observed_key = minute_key(observed_now)

        # Once the planned exit session is missed, later quotes are not a
        # valid substitute.  Resolve at the recorded maximum loss.
        if observed_now.date() > planned_exit:
            results.append(
                persist_mark(
                    decision_id=int(row["id"]),
                    observed_at=observed_key,
                    status="MISSED_EXIT_MAX_LOSS",
                    reason=(
                        "planned exit quote was not recorded; "
                        "conservative max-loss outcome"
                    ),
                    raw_chain={},
                    net_pnl=-max_loss_value,
                    net_r=-1.0,
                    is_final=True,
                )
            )
            continue

        expiry = decision_expiry.isoformat()
        row_security_id = row_security_id_value
        row_segment = row_segment_value
        chain_key = (
            row_security_id,
            row_segment,
            expiry,
            underlying_value,
        )
        if chain_key not in chain_cache:
            try:
                if master is None and master_error is None:
                    try:
                        master = InstrumentMaster.load()
                    except Exception as exc:
                        master_error = exc
                if master_error is not None:
                    raise OptionDataError(
                        f"instrument master unavailable: {master_error}"
                    )
                if master is None:
                    raise OptionDataError("instrument master unavailable")
                requested_at = now_ist()
                raw_chain = client.option_chain(
                    row_security_id, row_segment, expiry
                )
                received_at = now_ist()
                if not is_market_open(received_at):
                    raise OptionDataError(
                        "option chain was received outside the regular NSE session"
                    )
                snapshot = parse_option_chain(
                    raw_chain,
                    underlying=underlying_value,
                    underlying_security_id=row_security_id,
                    underlying_segment=row_segment,
                    expiry=expiry,
                    master=master,
                    timestamp=received_at,
                )
                live_spot = client.ltp([str(row_security_id)], row_segment).get(
                    str(row_security_id)
                )
                chain_cache[chain_key] = (
                    raw_chain,
                    snapshot,
                    requested_at,
                    received_at,
                    live_spot,
                )
            except Exception as exc:
                chain_cache[chain_key] = (exc, now_ist())

        cached = chain_cache[chain_key]
        chain_error: Exception | None = None
        if isinstance(cached[0], Exception):
            chain_error = cached[0]
            error_mark_time = cached[1]
        else:
            (
                raw_chain,
                snapshot,
                chain_requested_at,
                chain_received_at,
                live_spot,
            ) = cached
            try:
                chain_latency = (
                    chain_received_at - chain_requested_at
                ).total_seconds()
                max_chain_latency = float(
                    policy["max_chain_latency_seconds"]
                )
                if chain_latency < 0 or chain_latency > max_chain_latency:
                    raise OptionDataError(
                        f"option-chain latency {chain_latency:.1f}s exceeds "
                        f"{max_chain_latency:.1f}s"
                    )
                max_gap = float(policy["max_chain_spot_gap_pct"])
                if (
                    live_spot is None
                    or not np.isfinite(live_spot)
                    or live_spot <= 0
                    or abs(snapshot.spot / live_spot - 1.0) * 100.0
                    > max_gap
                ):
                    raise OptionDataError(
                        "option-chain spot failed independent live-LTP check"
                    )
            except Exception as exc:
                chain_error = exc
                error_mark_time = now_ist()

        if chain_error is not None:
            _, failure_is_final, _ = classify(
                error_mark_time, planned_exit, policy
            )
            observed_key = minute_key(error_mark_time)
            if failure_is_final:
                results.append(
                    persist_mark(
                        decision_id=int(row["id"]),
                        observed_at=observed_key,
                        status="FINAL_QUOTE_MISSING_MAX_LOSS",
                        reason=f"final chain unavailable: {chain_error}",
                        raw_chain={},
                        net_pnl=-max_loss_value,
                        net_r=-1.0,
                        is_final=True,
                    )
                )
            else:
                results.append(
                    persist_mark(
                        decision_id=int(row["id"]),
                        observed_at=observed_key,
                        status="MARK_UNAVAILABLE",
                        reason=str(chain_error),
                        raw_chain={},
                        is_final=False,
                    )
                )
            continue

        quote_by_id = {
            quote.contract.security_id: quote for quote in snapshot.quotes
        }
        long_id = long_id_value
        short_id = short_id_value
        long_quote = quote_by_id.get(long_id)
        short_quote = quote_by_id.get(short_id)
        quantity = quantity_value
        quote_error = None
        quote_received_at: datetime | None = None
        raw_full_quotes: dict = {}
        try:
            if long_quote is None or short_quote is None:
                raise OptionDataError("planned security IDs are absent from current chain")
            if not _current_contract_matches_stored(
                long_quote.contract, validated["long_contract"]
            ) or not _current_contract_matches_stored(
                short_quote.contract, validated["short_contract"]
            ):
                raise OptionDataError(
                    "current contracts do not match persisted planned legs"
                )
            refreshed, raw_full_quotes, quote_received_at = _fresh_full_depth_quotes(
                client,
                (long_quote, short_quote),
                engine_cfg=policy,
                chain_requested_at=chain_requested_at,
            )
            long_quote = refreshed[long_id]
            short_quote = refreshed[short_id]
            if (
                not np.isfinite(long_quote.bid)
                or long_quote.bid <= 0
                or long_quote.bid_quantity < quantity
            ):
                raise OptionDataError(
                    "long leg lacks executable bid/depth for liquidation"
                )
            if (
                not np.isfinite(short_quote.ask)
                or short_quote.ask <= 0
                or short_quote.ask_quantity < quantity
            ):
                raise OptionDataError(
                    "short leg lacks executable ask/depth for liquidation"
                )
            width = width_value
            liquidation_value = long_quote.bid - short_quote.ask
            if (
                not np.isfinite(width)
                or width <= 0
                or liquidation_value > width + 1e-9
            ):
                raise OptionDataError(
                    "liquidation quotes violate vertical-spread payoff bounds"
                )
        except OptionDataError as exc:
            receipt_time = getattr(exc, "observed_at", None)
            if isinstance(receipt_time, datetime):
                quote_received_at = receipt_time
            quote_error = exc

        if quote_error is not None:
            error_mark_time = quote_received_at or now_ist()
            _, failure_is_final, _ = classify(
                error_mark_time, planned_exit, policy
            )
            observed_key = minute_key(error_mark_time)
            if failure_is_final:
                results.append(
                    persist_mark(
                        decision_id=int(row["id"]),
                        observed_at=observed_key,
                        status="FINAL_BOOK_INVALID_MAX_LOSS",
                        reason=str(quote_error),
                        raw_chain={
                            "option_chain": raw_chain,
                            "exit_full_quotes": raw_full_quotes,
                        },
                        net_pnl=-max_loss_value,
                        net_r=-1.0,
                        is_final=True,
                    )
                )
            else:
                results.append(
                    persist_mark(
                        decision_id=int(row["id"]),
                        observed_at=observed_key,
                        status="MARK_UNAVAILABLE",
                        reason=str(quote_error),
                        raw_chain={
                            "option_chain": raw_chain,
                            "exit_full_quotes": raw_full_quotes,
                        },
                        is_final=False,
                    )
                )
            continue

        assert long_quote is not None and short_quote is not None
        assert quote_received_at is not None
        is_final, _, in_exit_window = classify(
            quote_received_at, planned_exit, policy
        )
        observed_key = minute_key(quote_received_at)
        long_entry = validated["long_entry"]
        short_entry = validated["short_entry"]
        entry_debit = validated["entry_debit"]
        gross_pnl = (
            long_quote.bid - short_quote.ask - entry_debit
        ) * quantity
        estimated_costs = costs.multi_leg_round_trip(
            [("buy", long_entry, quantity), ("sell", short_entry, quantity)],
            [
                ("buy", short_quote.ask, quantity),
                ("sell", long_quote.bid, quantity),
            ],
        )
        net_pnl = gross_pnl - estimated_costs
        net_r = net_pnl / max_loss_value
        if not np.isfinite(
            [gross_pnl, estimated_costs, net_pnl, net_r]
        ).all():
            error = OptionDataError(
                "calculated mark contains non-finite P&L or costs"
            )
            failure_is_final = classify(
                quote_received_at, planned_exit, policy
            )[1]
            results.append(
                persist_mark(
                    decision_id=int(row["id"]),
                    observed_at=observed_key,
                    status=(
                        "FINAL_BOOK_INVALID_MAX_LOSS"
                        if failure_is_final
                        else "MARK_UNAVAILABLE"
                    ),
                    reason=str(error),
                    raw_chain={
                        "option_chain": raw_chain,
                        "exit_full_quotes": raw_full_quotes,
                    },
                    net_pnl=(-max_loss_value if failure_is_final else None),
                    net_r=(-1.0 if failure_is_final else None),
                    is_final=failure_is_final,
                )
            )
            continue
        status = (
            "FINAL_MARK"
            if is_final
            else ("EXIT_WINDOW_MARK" if in_exit_window else "OPEN_MARK")
        )
        results.append(
            persist_mark(
                decision_id=int(row["id"]),
                observed_at=observed_key,
                status=status,
                reason="executable long bid / short ask paper liquidation",
                raw_chain={
                    "option_chain": raw_chain,
                    "exit_full_quotes": raw_full_quotes,
                },
                long_bid=long_quote.bid,
                short_ask=short_quote.ask,
                gross_pnl=gross_pnl,
                estimated_costs=estimated_costs,
                net_pnl=net_pnl,
                net_r=net_r,
                is_final=is_final,
            )
        )
    return results
