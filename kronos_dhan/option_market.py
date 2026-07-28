"""Typed option-chain snapshots and conservative debit-spread planning.

This module is deliberately execution-free.  It turns a Dhan option-chain
response into immutable contracts/quotes and can produce a *paper* plan using
executable top-of-book prices.  No function here sends an order.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, replace
from datetime import date, datetime
from pathlib import Path
from typing import Iterable

import pandas as pd

from .data import now_ist
from .instruments import CACHE_FILE, _load_scrip_master
from .option_costs import OptionCostModel


class OptionDataError(ValueError):
    """Raised when market data is incomplete or internally inconsistent."""


def _finite_threshold(
    name: str,
    value: object,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
    minimum_exclusive: bool = False,
    maximum_exclusive: bool = False,
) -> float:
    if isinstance(value, bool):
        raise OptionDataError(f"{name} must be a finite numeric threshold")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise OptionDataError(f"{name} must be a finite numeric threshold") from exc
    if not math.isfinite(number):
        raise OptionDataError(f"{name} must be finite")
    if minimum is not None and (
        number < minimum or (minimum_exclusive and number == minimum)
    ):
        relation = "greater than" if minimum_exclusive else "at least"
        raise OptionDataError(f"{name} must be {relation} {minimum}")
    if maximum is not None and (
        number > maximum or (maximum_exclusive and number == maximum)
    ):
        relation = "less than" if maximum_exclusive else "at most"
        raise OptionDataError(f"{name} must be {relation} {maximum}")
    return number


def _integer_threshold(name: str, value: object, *, minimum: int) -> int:
    number = _finite_threshold(name, value, minimum=float(minimum))
    if not number.is_integer():
        raise OptionDataError(f"{name} must be an integer")
    return int(number)


def _spread_threshold(value: object) -> float:
    # With positive bid/ask, spread / mid is in [0, 200).  A threshold at or
    # above 200% disables the gate and is therefore rejected.
    return _finite_threshold(
        "max_spread_pct",
        value,
        minimum=0.0,
        maximum=200.0,
        maximum_exclusive=True,
    )


@dataclass(frozen=True)
class OptionContract:
    security_id: int
    underlying: str
    expiry: date
    option_type: str
    strike: float
    lot_size: int
    tick_size: float
    instrument: str


@dataclass(frozen=True)
class OptionQuote:
    contract: OptionContract
    timestamp: datetime
    bid: float
    bid_quantity: int
    ask: float
    ask_quantity: int
    last: float
    volume: int
    oi: int
    iv: float
    delta: float
    gamma: float
    theta: float
    vega: float

    @property
    def mid(self) -> float:
        return (self.bid + self.ask) / 2.0

    @property
    def spread_pct(self) -> float:
        return (self.ask - self.bid) / self.mid * 100.0 if self.mid > 0 else float("inf")

    def validate(self, quantity: int, max_spread_pct: float) -> None:
        quantity_value = _integer_threshold("quantity", quantity, minimum=1)
        spread_limit = _spread_threshold(max_spread_pct)
        if not all(
            math.isfinite(value)
            for value in (self.bid, self.ask, self.last, self.iv)
        ):
            raise OptionDataError(f"{self.contract.security_id}: non-finite quote")
        if not math.isfinite(self.delta) or self.delta == 0:
            raise OptionDataError(
                f"{self.contract.security_id}: missing or non-finite/zero delta"
            )
        if self.contract.option_type == "CE" and not (0 < self.delta <= 1):
            raise OptionDataError(
                f"{self.contract.security_id}: call delta must be in (0, 1]"
            )
        if self.contract.option_type == "PE" and not (-1 <= self.delta < 0):
            raise OptionDataError(
                f"{self.contract.security_id}: put delta must be in [-1, 0)"
            )
        if self.bid <= 0 or self.ask <= 0:
            raise OptionDataError(f"{self.contract.security_id}: missing two-sided quote")
        if self.ask < self.bid:
            raise OptionDataError(f"{self.contract.security_id}: crossed quote")
        if (
            self.bid_quantity < quantity_value
            or self.ask_quantity < quantity_value
        ):
            raise OptionDataError(
                f"{self.contract.security_id}: top-of-book depth is below "
                f"{quantity_value}"
            )
        if self.spread_pct > spread_limit:
            raise OptionDataError(
                f"{self.contract.security_id}: spread {self.spread_pct:.2f}% "
                f"exceeds {spread_limit:.2f}%"
            )


@dataclass(frozen=True)
class OptionChainSnapshot:
    underlying: str
    underlying_security_id: int
    underlying_segment: str
    expiry: date
    timestamp: datetime
    spot: float
    quotes: tuple[OptionQuote, ...]

    def side(self, option_type: str) -> list[OptionQuote]:
        option_type = option_type.upper()
        return sorted(
            (q for q in self.quotes if q.contract.option_type == option_type),
            key=lambda q: q.contract.strike,
        )


@dataclass(frozen=True)
class DebitSpreadPlan:
    strategy: str
    direction: str
    timestamp: datetime
    underlying: str
    spot: float
    expiry: date
    long_quote: OptionQuote
    short_quote: OptionQuote
    quantity: int
    entry_debit: float
    width: float
    estimated_costs: float
    max_loss: float
    max_profit: float
    reward_risk: float
    signal_score: float | None = None

    def to_dict(self) -> dict:
        out = asdict(self)
        out["timestamp"] = self.timestamp.isoformat()
        out["expiry"] = self.expiry.isoformat()
        for leg in ("long_quote", "short_quote"):
            out[leg]["timestamp"] = out[leg]["timestamp"].isoformat()
            out[leg]["contract"]["expiry"] = out[leg]["contract"]["expiry"].isoformat()
        return out


class InstrumentMaster:
    """Minimal contract metadata view over Dhan's daily instrument master."""

    REQUIRED = [
        "SEM_SMST_SECURITY_ID",
        "SEM_INSTRUMENT_NAME",
        "SEM_TRADING_SYMBOL",
        "SEM_LOT_UNITS",
        "SEM_EXPIRY_DATE",
        "SEM_STRIKE_PRICE",
        "SEM_OPTION_TYPE",
        "SEM_TICK_SIZE",
    ]
    OPTIONAL = [
        "SEM_EXM_EXCH_ID",
        "SEM_SEGMENT",
        "SEM_UNDERLYING_SYMBOL",
        "SM_SYMBOL_NAME",
    ]
    _NSE_EXCHANGES = frozenset({"NSE", "NSE_FNO"})
    _DERIVATIVE_SEGMENTS = frozenset(
        {"D", "FNO", "NSE_FNO", "DERIVATIVE", "DERIVATIVES"}
    )

    def __init__(self, frame: pd.DataFrame):
        missing = [c for c in self.REQUIRED if c not in frame.columns]
        if missing:
            raise OptionDataError(f"instrument master missing columns: {missing}")
        optional = [column for column in self.OPTIONAL if column in frame.columns]
        work = frame[self.REQUIRED + optional].copy()
        work["SEM_SMST_SECURITY_ID"] = pd.to_numeric(
            work["SEM_SMST_SECURITY_ID"], errors="coerce"
        )
        work = work.dropna(subset=["SEM_SMST_SECURITY_ID"])
        work["SEM_SMST_SECURITY_ID"] = work["SEM_SMST_SECURITY_ID"].astype(int)

        # Dhan securityIds are scoped by exchange segment.  In the current
        # detailed master, NSE derivatives are represented as exchange=NSE and
        # segment=D, while the API calls them NSE_FNO.  Filter before indexing
        # so an identical BSE/MCX id cannot silently win a drop_duplicates().
        if "SEM_EXM_EXCH_ID" in work:
            exchange = work["SEM_EXM_EXCH_ID"].map(self._clean_text)
            if exchange.ne("").any():
                work = work[exchange.isin(self._NSE_EXCHANGES)]
        if "SEM_SEGMENT" in work:
            segment = work["SEM_SEGMENT"].map(self._clean_text)
            if segment.ne("").any():
                work = work[segment.isin(self._DERIVATIVE_SEGMENTS)]

        grouped: dict[tuple[str, int], pd.DataFrame] = {}
        for security_id, rows in work.groupby("SEM_SMST_SECURITY_ID", sort=False):
            grouped[("NSE_FNO", int(security_id))] = rows.reset_index(drop=True)
        self._by_segment_and_id = grouped

    @classmethod
    def load(cls, path: Path | None = None) -> "InstrumentMaster":
        if path is None or Path(path) == CACHE_FILE:
            frame = _load_scrip_master()
        else:
            frame = pd.read_csv(path, low_memory=False)
        return cls(frame)

    @staticmethod
    def _tick_size(raw: float) -> float:
        # Dhan's compact master currently reports NSE tick sizes in paise
        # (5 means Rs 0.05), whereas newer/detailed schemas may report rupees.
        raw = float(raw)
        return raw / 100.0 if raw >= 1.0 else raw

    @staticmethod
    def _clean_text(value: object) -> str:
        if value is None or pd.isna(value):
            return ""
        return str(value).strip().upper()

    @classmethod
    def _api_segment(cls, value: str) -> str:
        segment = cls._clean_text(value)
        if segment in cls._NSE_EXCHANGES or segment in cls._DERIVATIVE_SEGMENTS:
            return "NSE_FNO"
        return segment

    @classmethod
    def _master_underlying(cls, row: pd.Series) -> str:
        for column in ("SEM_UNDERLYING_SYMBOL", "SM_SYMBOL_NAME"):
            if column in row.index:
                value = cls._clean_text(row[column])
                if value:
                    return value

        # Compact masters do not carry an explicit underlying column.  Dhan's
        # option symbols end in "-<MonYYYY>-<strike>-<CE|PE>"; rsplit keeps
        # symbols containing a hyphen (for example MCDOWELL-N) intact.
        trading_symbol = cls._clean_text(row["SEM_TRADING_SYMBOL"])
        parts = trading_symbol.rsplit("-", 3)
        if len(parts) == 4:
            return parts[0]
        return ""

    def contract(
        self,
        security_id: int,
        *,
        underlying: str,
        expiry: date,
        option_type: str,
        strike: float,
        exchange_segment: str = "NSE_FNO",
        expected_instrument: str | None = None,
    ) -> OptionContract:
        segment = self._api_segment(exchange_segment)
        rows = self._by_segment_and_id.get((segment, int(security_id)))
        if rows is None or rows.empty:
            raise OptionDataError(
                f"securityId {security_id} absent from {segment} instrument master"
            )
        if len(rows) != 1:
            raise OptionDataError(
                f"securityId {security_id}: ambiguous duplicate rows in {segment}"
            )
        row = rows.iloc[0]

        master_instrument = self._clean_text(row["SEM_INSTRUMENT_NAME"])
        expected = self._clean_text(expected_instrument)
        if master_instrument not in {"OPTIDX", "OPTSTK"} or (
            expected and master_instrument != expected
        ):
            raise OptionDataError(
                f"securityId {security_id}: instrument {master_instrument or '<missing>'} "
                f"does not match expected {expected or 'NSE option'}"
            )

        expected_underlying = self._clean_text(underlying)
        master_underlying = self._master_underlying(row)
        trading_symbol = self._clean_text(row["SEM_TRADING_SYMBOL"])
        symbol_has_underlying = bool(
            expected_underlying
            and trading_symbol.startswith(f"{expected_underlying}-")
        )
        if not expected_underlying or (
            master_underlying and master_underlying != expected_underlying
        ):
            raise OptionDataError(
                f"securityId {security_id}: underlying identity mismatch "
                f"({master_underlying or trading_symbol!r} != {expected_underlying!r})"
            )
        if not master_underlying and not symbol_has_underlying:
            raise OptionDataError(
                f"securityId {security_id}: trading symbol does not identify "
                f"underlying {expected_underlying}"
            )

        try:
            master_expiry_ts = pd.Timestamp(row["SEM_EXPIRY_DATE"])
            master_strike = float(row["SEM_STRIKE_PRICE"])
            chain_strike = float(strike)
        except (TypeError, ValueError, OverflowError) as exc:
            raise OptionDataError(
                f"securityId {security_id}: invalid contract metadata"
            ) from exc
        if pd.isna(master_expiry_ts):
            raise OptionDataError(f"securityId {security_id}: invalid expiry metadata")
        master_expiry = master_expiry_ts.date()
        master_type = self._clean_text(row["SEM_OPTION_TYPE"])
        chain_type = self._clean_text(option_type)
        if (
            not math.isfinite(chain_strike)
            or chain_strike <= 0
            or not math.isfinite(master_strike)
        ):
            raise OptionDataError(f"securityId {security_id}: invalid strike metadata")
        if chain_type not in {"CE", "PE"}:
            raise OptionDataError(f"securityId {security_id}: invalid option type")
        if master_expiry != expiry or master_type != chain_type:
            raise OptionDataError(
                f"securityId {security_id}: chain/master contract identity mismatch"
            )
        if abs(master_strike - chain_strike) > 1e-6:
            raise OptionDataError(
                f"securityId {security_id}: chain strike {chain_strike} "
                f"!= master {master_strike}"
            )
        try:
            lot_raw = float(row["SEM_LOT_UNITS"])
            tick = self._tick_size(float(row["SEM_TICK_SIZE"]))
        except (TypeError, ValueError, OverflowError) as exc:
            raise OptionDataError(
                f"securityId {security_id}: invalid lot/tick metadata"
            ) from exc
        if (
            not math.isfinite(lot_raw)
            or lot_raw <= 0
            or not math.isclose(lot_raw, round(lot_raw), abs_tol=1e-9)
            or not math.isfinite(tick)
            or tick <= 0
        ):
            raise OptionDataError(f"securityId {security_id}: invalid lot/tick metadata")
        lot = int(round(lot_raw))
        return OptionContract(
            security_id=security_id,
            underlying=underlying,
            expiry=expiry,
            option_type=chain_type,
            strike=chain_strike,
            lot_size=lot,
            tick_size=tick,
            instrument=master_instrument,
        )


def select_expiry(
    expiries: Iterable[str | date],
    *,
    today: date | None = None,
    min_calendar_days: int = 2,
    max_calendar_days: int = 14,
) -> date:
    """Select the nearest expiry with enough time for an orderly exit."""
    min_days = _integer_threshold(
        "min_calendar_days", min_calendar_days, minimum=0
    )
    max_days = _integer_threshold(
        "max_calendar_days", max_calendar_days, minimum=0
    )
    if max_days < min_days:
        raise OptionDataError(
            "max_calendar_days must be at least min_calendar_days"
        )
    today = today or now_ist().date()
    parsed = sorted(
        pd.Timestamp(value).date()
        for value in expiries
        if value is not None and str(value).strip()
    )
    eligible = [
        expiry
        for expiry in parsed
        if min_days <= (expiry - today).days <= max_days
    ]
    if not eligible:
        raise OptionDataError(
            f"no expiry between {min_days} and {max_days} calendar days"
        )
    return eligible[0]


def parse_option_chain(
    raw: dict,
    *,
    underlying: str,
    underlying_security_id: int,
    underlying_segment: str,
    expiry: str | date,
    master: InstrumentMaster,
    timestamp: datetime | None = None,
) -> OptionChainSnapshot:
    """Parse and cross-check Dhan's option-chain response."""
    expiry_d = pd.Timestamp(expiry).date()
    timestamp = timestamp or now_ist()
    spot = float(raw.get("last_price") or 0.0)
    oc = raw.get("oc") or {}
    if not math.isfinite(spot) or spot <= 0 or not oc:
        raise OptionDataError("empty option chain or invalid spot")

    quotes: list[OptionQuote] = []
    for strike_key, pair in oc.items():
        strike = float(strike_key)
        if not math.isfinite(strike) or strike <= 0:
            raise OptionDataError(f"invalid option-chain strike {strike_key!r}")
        for dhan_side, option_type in (("ce", "CE"), ("pe", "PE")):
            leg = (pair or {}).get(dhan_side) or {}
            security_id = int(leg.get("security_id") or 0)
            if security_id <= 0:
                continue
            contract = master.contract(
                security_id,
                underlying=underlying,
                expiry=expiry_d,
                option_type=option_type,
                strike=strike,
                exchange_segment="NSE_FNO",
                expected_instrument=(
                    "OPTIDX"
                    if str(underlying_segment).strip().upper() == "IDX_I"
                    else (
                        "OPTSTK"
                        if str(underlying_segment).strip().upper() == "NSE_EQ"
                        else None
                    )
                ),
            )
            greeks = leg.get("greeks") or {}
            quotes.append(
                OptionQuote(
                    contract=contract,
                    timestamp=timestamp,
                    bid=float(leg.get("top_bid_price") or 0.0),
                    bid_quantity=int(leg.get("top_bid_quantity") or 0),
                    ask=float(leg.get("top_ask_price") or 0.0),
                    ask_quantity=int(leg.get("top_ask_quantity") or 0),
                    last=float(leg.get("last_price") or 0.0),
                    volume=int(leg.get("volume") or 0),
                    oi=int(leg.get("oi") or 0),
                    iv=float(leg.get("implied_volatility") or 0.0),
                    delta=float(greeks.get("delta") or 0.0),
                    gamma=float(greeks.get("gamma") or 0.0),
                    theta=float(greeks.get("theta") or 0.0),
                    vega=float(greeks.get("vega") or 0.0),
                )
            )
    if not quotes:
        raise OptionDataError("option chain contains no contract quotes")
    return OptionChainSnapshot(
        underlying=underlying,
        underlying_security_id=int(underlying_security_id),
        underlying_segment=underlying_segment,
        expiry=expiry_d,
        timestamp=timestamp,
        spot=spot,
        quotes=tuple(quotes),
    )


def build_directional_debit_spread(
    snapshot: OptionChainSnapshot,
    direction: str,
    *,
    lots: int = 1,
    long_abs_delta: float = 0.55,
    short_abs_delta: float = 0.30,
    max_spread_pct: float = 12.0,
    min_volume: int = 1_000,
    min_oi: int = 5_000,
    risk_budget: float | None = None,
    min_reward_risk: float = 0.35,
    signal_score: float | None = None,
    costs: OptionCostModel | None = None,
) -> DebitSpreadPlan:
    """Construct a hedge-first bull-call or bear-put paper plan."""
    lots_count = _integer_threshold("lots", lots, minimum=1)
    long_delta_target = _finite_threshold(
        "long_abs_delta",
        long_abs_delta,
        minimum=0.0,
        maximum=1.0,
        minimum_exclusive=True,
    )
    short_delta_target = _finite_threshold(
        "short_abs_delta",
        short_abs_delta,
        minimum=0.0,
        maximum=1.0,
        minimum_exclusive=True,
    )
    if short_delta_target >= long_delta_target:
        raise OptionDataError("short_abs_delta must be below long_abs_delta")
    spread_limit = _spread_threshold(max_spread_pct)
    min_volume_value = _integer_threshold("min_volume", min_volume, minimum=0)
    min_oi_value = _integer_threshold("min_oi", min_oi, minimum=0)
    min_reward_risk_value = _finite_threshold(
        "min_reward_risk", min_reward_risk, minimum=0.0
    )
    if risk_budget is not None:
        risk_budget = _finite_threshold(
            "risk_budget", risk_budget, minimum=0.0, minimum_exclusive=True
        )
    if signal_score is not None:
        signal_score = _finite_threshold("signal_score", signal_score)

    direction = direction.lower()
    if direction not in ("up", "down"):
        raise OptionDataError("direction must be up or down")
    option_type = "CE" if direction == "up" else "PE"
    candidates = [
        q
        for q in snapshot.side(option_type)
        if (
            q.volume >= min_volume_value
            and q.oi >= min_oi_value
            and q.iv > 0
        )
    ]
    if not candidates:
        raise OptionDataError(f"no liquid {option_type} candidates")

    lot_sizes = {q.contract.lot_size for q in candidates}
    if len(lot_sizes) != 1:
        raise OptionDataError("inconsistent lot sizes in option chain")
    quantity = lots_count * lot_sizes.pop()

    valid: list[OptionQuote] = []
    errors: list[str] = []
    for quote in candidates:
        try:
            quote.validate(quantity, spread_limit)
            valid.append(quote)
        except OptionDataError as exc:
            errors.append(str(exc))
    if len(valid) < 2:
        detail = errors[0] if errors else "fewer than two tradeable quotes"
        raise OptionDataError(detail)

    long_q = min(valid, key=lambda q: abs(abs(q.delta) - long_delta_target))
    if direction == "up":
        short_set = [q for q in valid if q.contract.strike > long_q.contract.strike]
    else:
        short_set = [q for q in valid if q.contract.strike < long_q.contract.strike]
    if not short_set:
        raise OptionDataError("no OTM short leg beyond selected long strike")
    short_q = min(
        short_set,
        key=lambda q: abs(abs(q.delta) - short_delta_target),
    )

    width = abs(short_q.contract.strike - long_q.contract.strike)
    debit = long_q.ask - short_q.bid
    if debit <= 0 or debit >= width:
        raise OptionDataError(
            f"invalid debit spread economics: debit {debit:.2f}, width {width:.2f}"
        )

    costs = costs or OptionCostModel()
    estimated_costs = costs.multi_leg_round_trip(
        [("buy", long_q.ask, quantity), ("sell", short_q.bid, quantity)],
        [("buy", short_q.ask, quantity), ("sell", long_q.bid, quantity)],
    )
    max_loss = debit * quantity + estimated_costs
    max_profit = (width - debit) * quantity - estimated_costs
    if max_profit <= 0:
        raise OptionDataError("spread has no positive payoff after estimated costs")
    reward_risk = max_profit / max_loss
    if reward_risk < min_reward_risk_value:
        raise OptionDataError(
            f"reward/risk {reward_risk:.2f} is below "
            f"{min_reward_risk_value:.2f}"
        )
    if risk_budget is not None and max_loss > risk_budget:
        raise OptionDataError(
            f"max loss Rs {max_loss:.2f} exceeds risk budget Rs {risk_budget:.2f}"
        )

    return DebitSpreadPlan(
        strategy="bull_call_debit" if direction == "up" else "bear_put_debit",
        direction=direction,
        timestamp=snapshot.timestamp,
        underlying=snapshot.underlying,
        spot=snapshot.spot,
        expiry=snapshot.expiry,
        long_quote=long_q,
        short_quote=short_q,
        quantity=quantity,
        entry_debit=debit,
        width=width,
        estimated_costs=estimated_costs,
        max_loss=max_loss,
        max_profit=max_profit,
        reward_risk=reward_risk,
        signal_score=signal_score,
    )


def reprice_debit_spread_plan(
    plan: DebitSpreadPlan,
    long_quote: OptionQuote,
    short_quote: OptionQuote,
    *,
    max_spread_pct: float,
    costs: OptionCostModel | None = None,
) -> DebitSpreadPlan:
    """Reprice a discovered spread from a fresher full-depth quote snapshot."""
    spread_limit = _spread_threshold(max_spread_pct)
    if (
        long_quote.contract.security_id
        != plan.long_quote.contract.security_id
        or short_quote.contract.security_id
        != plan.short_quote.contract.security_id
    ):
        raise OptionDataError("repriced security IDs do not match the planned legs")
    long_quote.validate(plan.quantity, spread_limit)
    short_quote.validate(plan.quantity, spread_limit)
    debit = long_quote.ask - short_quote.bid
    if debit <= 0 or debit >= plan.width:
        raise OptionDataError(
            f"invalid repriced debit {debit:.2f} for width {plan.width:.2f}"
        )
    costs = costs or OptionCostModel()
    estimated_costs = costs.multi_leg_round_trip(
        [
            ("buy", long_quote.ask, plan.quantity),
            ("sell", short_quote.bid, plan.quantity),
        ],
        [
            ("buy", short_quote.ask, plan.quantity),
            ("sell", long_quote.bid, plan.quantity),
        ],
    )
    max_loss = debit * plan.quantity + estimated_costs
    max_profit = (plan.width - debit) * plan.quantity - estimated_costs
    if max_profit <= 0:
        raise OptionDataError("repriced spread has no positive payoff after costs")
    return replace(
        plan,
        timestamp=max(long_quote.timestamp, short_quote.timestamp),
        long_quote=long_quote,
        short_quote=short_quote,
        entry_debit=debit,
        estimated_costs=estimated_costs,
        max_loss=max_loss,
        max_profit=max_profit,
        reward_risk=max_profit / max_loss,
    )
