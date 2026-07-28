"""Execution-aware intraday research on Dhan rolling-option panels.

The historical endpoint has no bid/ask, so these results are *research only*.
Every trade uses the next bar's open, reconstructs the same actual strike at
exit, charges all four (or eight) option executions, and supports cost stress.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from datetime import time
from typing import Callable, Iterable

import numpy as np
import pandas as pd

from .option_costs import OptionCostModel
from .option_history import HistoricalOptionBar, RollingOptionPanel


SIGNAL_TIME = time(10, 0)
ENTRY_TIME = time(10, 15)
EXIT_TIME = time(15, 15)
SESSION_MINUTES = 375.0


@dataclass(frozen=True)
class LegSpec:
    side: str
    option_type: str
    offset: int


@dataclass(frozen=True)
class HistoricalLegFill:
    side: str
    option_type: str
    entry_offset: int
    strike: float
    entry_price: float
    exit_price: float
    entry_volume: float
    entry_oi: float


@dataclass(frozen=True)
class OptionTradeResult:
    date: str
    strategy: str
    direction: str
    entry_time: str
    exit_time: str
    quantity: int
    spot_entry: float
    spot_exit: float
    gross_pnl: float
    estimated_costs: float
    net_pnl: float
    max_loss: float
    net_r: float
    data_status: str
    missing_exit_legs: tuple[str, ...]
    legs: tuple[HistoricalLegFill, ...]

    def to_dict(self) -> dict:
        out = asdict(self)
        out["legs"] = json.dumps(out["legs"], sort_keys=True)
        return out


@dataclass(frozen=True)
class CandidateHistory:
    """Candidate outcomes plus auditable signal-to-trade coverage."""

    trades: pd.DataFrame
    signal_dates: tuple[str, ...]
    entry_unavailable_dates: tuple[str, ...]

    def coverage(self, dates: set[str] | None = None) -> dict[str, float]:
        selected = set(self.signal_dates)
        unavailable = set(self.entry_unavailable_dates)
        if dates is not None:
            selected &= dates
            unavailable &= dates
        trades = self.trades
        if dates is not None and not trades.empty:
            trades = trades[trades["date"].isin(dates)]
        entered = len(selected) - len(unavailable)
        penalized = (
            int((trades["data_status"] == "MISSING_EXIT_MAX_LOSS").sum())
            if not trades.empty
            else 0
        )
        complete = max(entered - penalized, 0)
        return {
            "signals": int(len(selected)),
            "entry_unavailable": int(len(unavailable)),
            "entered": int(entered),
            "complete_fixed_exit": int(complete),
            "missing_exit_penalties": int(penalized),
            "entry_coverage": (
                float(entered / len(selected)) if selected else float("nan")
            ),
            "fixed_exit_coverage": (
                float(complete / entered) if entered else float("nan")
            ),
        }


@dataclass(frozen=True)
class Candidate:
    strategy: str
    threshold: float
    wing: int = 2
    trend_confirm: bool = False
    momentum_cap: float = 999.0

    @property
    def key(self) -> str:
        return (
            f"{self.strategy}|thr={self.threshold:.4f}|wing={self.wing}|"
            f"trend={int(self.trend_confirm)}|cap={self.momentum_cap:.4f}"
        )


def _timestamp(day: pd.Timestamp, clock: time) -> pd.Timestamp:
    return day.normalize() + pd.Timedelta(hours=clock.hour, minutes=clock.minute)


def nifty_weekly_lot_size(trade_date: pd.Timestamp) -> int:
    """Point-in-time NIFTY weekly lot schedule for the research window.

    Boundaries follow NSE/FAOP/61415 (50 -> 25), NSE/FAOP/64625
    (25 -> 75), and NSE/FAOP/70616 (75 -> 65).  The transition date is
    the first session after the last weekly expiry using the old lot.
    """
    day = pd.Timestamp(trade_date).date()
    if day < pd.Timestamp("2024-04-26").date():
        return 50
    if day <= pd.Timestamp("2024-12-19").date():
        return 25
    if day <= pd.Timestamp("2025-12-23").date():
        return 75
    return 65


def _rv_annualized(values: pd.Series) -> float:
    values = pd.to_numeric(values, errors="coerce").dropna()
    values = values[values > 0]
    if len(values) < 4:
        return float("nan")
    returns = np.diff(np.log(values.to_numpy(dtype=float)))
    return float(np.sqrt(np.sum(returns**2) * 252.0) * 100.0)


def _har_forecasts(daily_rv: pd.Series, min_train: int = 30) -> pd.Series:
    """Expanding HAR-RV forecast using only observations before each day."""
    daily_rv = daily_rv.sort_index().replace([np.inf, -np.inf], np.nan)
    rows: list[dict] = []
    values = daily_rv.to_numpy(dtype=float)
    dates = daily_rv.index
    for i in range(22, len(daily_rv)):
        prior = values[:i]
        if not np.isfinite(prior[-22:]).all() or not np.isfinite(values[i]):
            continue
        rows.append(
            {
                "target_date": dates[i],
                "rv1": prior[-1],
                "rv5": float(np.mean(prior[-5:])),
                "rv22": float(np.mean(prior[-22:])),
                "target": values[i],
            }
        )
    model_rows = pd.DataFrame(rows)
    forecasts = pd.Series(index=daily_rv.index, dtype=float, name="har_rv_ann")
    if model_rows.empty:
        return forecasts

    for i, row in model_rows.iterrows():
        train = model_rows.iloc[:i]
        if len(train) < min_train:
            # A log-space equal-weight HAR benchmark is more stable than
            # fitting four coefficients to a tiny sample.
            x = np.array([row["rv1"], row["rv5"], row["rv22"]], dtype=float)
            forecasts.loc[row["target_date"]] = float(np.exp(np.log(x).mean()))
            continue
        x_train = np.log(
            train[["rv1", "rv5", "rv22"]].clip(lower=1e-6).to_numpy(dtype=float)
        )
        y_train = np.log(train["target"].clip(lower=1e-6).to_numpy(dtype=float))
        design = np.column_stack([np.ones(len(x_train)), x_train])
        coef, *_ = np.linalg.lstsq(design, y_train, rcond=None)
        x_now = np.log(
            np.maximum(
                np.array([row["rv1"], row["rv5"], row["rv22"]], dtype=float),
                1e-6,
            )
        )
        pred = float(np.exp(np.dot(np.r_[1.0, x_now], coef)))
        forecasts.loc[row["target_date"]] = float(np.clip(pred, 1.0, 200.0))
    return forecasts


def build_daily_features(
    panel: RollingOptionPanel,
    *,
    signal_time: time = SIGNAL_TIME,
    entry_time: time = ENTRY_TIME,
    exit_time: time = EXIT_TIME,
) -> pd.DataFrame:
    """Build point-in-time features for one intraday decision per session."""
    spot = panel.spot_series()
    if spot.empty:
        return pd.DataFrame()
    grouped = spot.groupby(spot.index.normalize())
    daily_close = grouped.last()
    daily_rv = grouped.apply(_rv_annualized)
    har = _har_forecasts(daily_rv)
    # At the intraday decision only prior completed daily closes are known.
    trend_5d = (daily_close.shift(1) / daily_close.shift(6) - 1.0) * 100.0

    rows = []
    remaining_minutes = (
        exit_time.hour * 60
        + exit_time.minute
        - entry_time.hour * 60
        - entry_time.minute
    )
    scale = math.sqrt(max(remaining_minutes, 1) / (252.0 * SESSION_MINUTES))
    for day in daily_close.index:
        signal_ts = _timestamp(day, signal_time)
        entry_ts = _timestamp(day, entry_time)
        exit_ts = _timestamp(day, exit_time)
        session = spot[spot.index.normalize() == day]
        # Exit availability is future information.  Keep the signal whenever
        # its morning decision/entry data exists; the execution layer will
        # max-loss-penalize an unavailable fixed-strike exit.
        if signal_ts not in spot.index or entry_ts not in spot.index:
            continue
        first = float(session.iloc[0])
        signal_spot = float(spot.loc[signal_ts])
        if isinstance(spot.loc[signal_ts], pd.Series):
            signal_spot = float(spot.loc[signal_ts].iloc[-1])
        call_signal = panel.relative_bar("CALL", 0, signal_ts)
        put_signal = panel.relative_bar("PUT", 0, signal_ts)
        call_entry = panel.relative_bar("CALL", 0, entry_ts)
        put_entry = panel.relative_bar("PUT", 0, entry_ts)
        if not all((call_signal, put_signal, call_entry, put_entry)):
            continue
        atm_iv = float(np.mean([call_signal.iv, put_signal.iv]))
        har_rv = float(har.get(day, np.nan))
        # The entry bar's open is an execution proxy, not a value available to
        # form the signal.  Use the completed signal-bar option closes here.
        straddle_signal = call_signal.close + put_signal.close
        rows.append(
            {
                "date": day,
                "signal_ts": signal_ts,
                "entry_ts": entry_ts,
                "exit_ts": exit_ts,
                "spot_open": first,
                "spot_signal": signal_spot,
                "intraday_mom_pct": (signal_spot / first - 1.0) * 100.0,
                "trend_5d_pct": float(trend_5d.get(day, np.nan)),
                "previous_rv_ann": float(daily_rv.shift(1).get(day, np.nan)),
                "har_rv_ann": har_rv,
                "atm_iv": atm_iv,
                "straddle_signal": straddle_signal,
                "forecast_abs_move": (
                    signal_spot * har_rv / 100.0 * scale * math.sqrt(2.0 / math.pi)
                    if np.isfinite(har_rv)
                    else np.nan
                ),
                "implied_abs_move": (
                    signal_spot * atm_iv / 100.0 * scale * math.sqrt(2.0 / math.pi)
                ),
            }
        )
    features = pd.DataFrame(rows)
    if features.empty:
        return features
    features["forecast_to_straddle"] = (
        features["forecast_abs_move"] / features["straddle_signal"].replace(0, np.nan)
    )
    features["iv_to_forecast"] = (
        features["atm_iv"] / features["har_rv_ann"].replace(0, np.nan)
    )
    return features.sort_values("date").reset_index(drop=True)


def _structure_for(candidate: Candidate, row: pd.Series) -> tuple[str, list[LegSpec]] | None:
    momentum = float(row["intraday_mom_pct"])
    trend = float(row["trend_5d_pct"])
    if candidate.strategy == "kronos_long_direction":
        score = float(row.get("kronos_direction_score_pct", np.nan))
        forecast = float(row.get("terminal_q50_pct", np.nan))
        if not np.isfinite(score) or not np.isfinite(forecast):
            return None
        if score < candidate.threshold or forecast == 0:
            return None
        direction = "up" if forecast > 0 else "down"
        return (
            direction,
            [
                LegSpec(
                    "buy",
                    "CALL" if direction == "up" else "PUT",
                    0,
                )
            ],
        )

    if candidate.strategy in ("kronos_long_straddle", "kronos_rv_straddle"):
        feature = (
            "kronos_forecast_to_straddle"
            if candidate.strategy == "kronos_long_straddle"
            else "kronos_rv_to_implied"
        )
        score = float(row.get(feature, np.nan))
        if not np.isfinite(score) or score < candidate.threshold:
            return None
        return "vol_up", [
            LegSpec("buy", "CALL", 0),
            LegSpec("buy", "PUT", 0),
        ]

    if candidate.strategy == "long_momentum":
        if abs(momentum) < candidate.threshold:
            return None
        direction = "up" if momentum > 0 else "down"
        if candidate.trend_confirm and (
            not np.isfinite(trend) or np.sign(momentum) != np.sign(trend)
        ):
            return None
        return (
            direction,
            [
                LegSpec(
                    "buy",
                    "CALL" if direction == "up" else "PUT",
                    0,
                )
            ],
        )

    if candidate.strategy in ("debit_momentum", "credit_momentum"):
        if abs(momentum) < candidate.threshold:
            return None
        direction = "up" if momentum > 0 else "down"
        if candidate.trend_confirm and (
            not np.isfinite(trend) or np.sign(momentum) != np.sign(trend)
        ):
            return None
        wing = candidate.wing
        if candidate.strategy == "debit_momentum":
            legs = (
                [LegSpec("buy", "CALL", 0), LegSpec("sell", "CALL", wing)]
                if direction == "up"
                else [LegSpec("buy", "PUT", 0), LegSpec("sell", "PUT", -wing)]
            )
        else:
            legs = (
                [LegSpec("sell", "PUT", -1), LegSpec("buy", "PUT", -wing)]
                if direction == "up"
                else [LegSpec("sell", "CALL", 1), LegSpec("buy", "CALL", wing)]
            )
        return direction, legs

    if candidate.strategy == "long_straddle":
        if not np.isfinite(row["forecast_to_straddle"]):
            return None
        if float(row["forecast_to_straddle"]) < candidate.threshold:
            return None
        return "vol_up", [LegSpec("buy", "CALL", 0), LegSpec("buy", "PUT", 0)]

    if candidate.strategy == "iron_condor":
        if not np.isfinite(row["iv_to_forecast"]):
            return None
        if float(row["iv_to_forecast"]) < candidate.threshold:
            return None
        if abs(momentum) > candidate.momentum_cap:
            return None
        wing = candidate.wing
        return "neutral", [
            LegSpec("sell", "CALL", 1),
            LegSpec("buy", "CALL", wing),
            LegSpec("sell", "PUT", -1),
            LegSpec("buy", "PUT", -wing),
        ]
    raise ValueError(f"unknown candidate strategy {candidate.strategy}")


def execute_historical_structure(
    panel: RollingOptionPanel,
    *,
    trade_date: pd.Timestamp,
    strategy: str,
    direction: str,
    specs: Iterable[LegSpec],
    lot_size: int,
    cost_model: OptionCostModel,
    cost_multiplier: float = 1.0,
    min_entry_volume: float = 0.0,
    min_entry_oi: float = 0.0,
    entry_time: time = ENTRY_TIME,
    exit_time: time = EXIT_TIME,
) -> OptionTradeResult | None:
    if lot_size <= 0:
        raise ValueError("lot_size must be positive")
    if cost_multiplier <= 0:
        raise ValueError("cost_multiplier must be positive")
    entry_ts = _timestamp(trade_date, entry_time)
    exit_ts = _timestamp(trade_date, exit_time)
    specs = list(specs)
    if not specs:
        raise ValueError("an option structure must contain at least one leg")
    fills: list[HistoricalLegFill] = []
    entry_cost_legs: list[tuple[str, float, int]] = []
    exit_cost_legs: list[tuple[str, float, int]] = []
    gross = 0.0
    entry_spots: list[float] = []
    exit_spots: list[float] = []
    entries: list[tuple[LegSpec, HistoricalOptionBar]] = []

    for spec in specs:
        if spec.side not in ("buy", "sell"):
            raise ValueError(f"unsupported option side {spec.side}")
        if spec.option_type not in ("CALL", "PUT"):
            raise ValueError(f"unsupported option type {spec.option_type}")
        entry = panel.relative_bar(spec.option_type, spec.offset, entry_ts)
        if entry is None or not np.isfinite(entry.open) or entry.open <= 0:
            # This information was observable before placing the trade, so an
            # unavailable entry is a legitimate no-fill rather than an
            # outcome-dependent backtest exclusion.
            return None
        if (
            not np.isfinite(entry.strike)
            or entry.strike <= 0
            or not np.isfinite(entry.spot)
            or entry.spot <= 0
        ):
            return None
        if entry.volume < min_entry_volume or entry.oi < min_entry_oi:
            return None
        entries.append((spec, entry))
        entry_cost_legs.append((spec.side, entry.open, lot_size))
        entry_spots.append(entry.spot)

    # Calculate maximum expiry loss from the actual legs rather than inferring
    # it from whether the combined premium happens to be a debit or credit.
    # This remains correct under unusual/asynchronous leg prices.
    call_high_slope = sum(
        1.0 if spec.side == "buy" else -1.0
        for spec, _ in entries
        if spec.option_type == "CALL"
    )
    if call_high_slope < 0:
        raise ValueError("structure has unbounded naked short-call exposure")
    strikes = sorted({entry.strike for _, entry in entries})
    high_spot = max(max(strikes) * 2.0, max(entry_spots) * 2.0, 1.0)
    expiry_points = [0.0, *strikes, high_spot]

    def expiry_pnl_per_unit(spot: float) -> float:
        pnl = 0.0
        for spec, entry in entries:
            intrinsic = (
                max(spot - entry.strike, 0.0)
                if spec.option_type == "CALL"
                else max(entry.strike - spot, 0.0)
            )
            sign = 1.0 if spec.side == "buy" else -1.0
            pnl += sign * (intrinsic - entry.open)
        return pnl

    theoretical_max_loss = (
        -min(expiry_pnl_per_unit(spot) for spot in expiry_points) * lot_size
    )
    if theoretical_max_loss <= 0:
        raise ValueError("option structure has non-positive theoretical max loss")

    missing_exit_legs: list[str] = []
    exit_records: list[
        tuple[LegSpec, HistoricalOptionBar, HistoricalOptionBar | None]
    ] = []
    for spec, entry in entries:
        exit_bar = panel.fixed_strike_bar(spec.option_type, entry.strike, exit_ts)
        if (
            exit_bar is None
            or not np.isfinite(exit_bar.open)
            or exit_bar.open < 0
        ):
            exit_bar = None
            missing_exit_legs.append(
                f"{spec.side}:{spec.option_type}:{entry.strike:g}"
            )
        exit_records.append((spec, entry, exit_bar))

    # A missing fixed-strike exit is only discovered after entry.  Dropping
    # such a day censors precisely the large moves that push a contract beyond
    # the rolling ATM window.  Charge the full defined-risk loss instead.
    data_status = (
        "MISSING_EXIT_MAX_LOSS" if missing_exit_legs else "COMPLETE"
    )
    if missing_exit_legs:
        spot_at_exit = panel.spot_series().get(exit_ts, np.nan)
        if isinstance(spot_at_exit, pd.Series):
            spot_at_exit = spot_at_exit.iloc[-1]
        if not np.isfinite(spot_at_exit):
            spot_at_exit = float(np.mean(entry_spots))

        for spec, entry, exit_bar in exit_records:
            exit_side = "sell" if spec.side == "buy" else "buy"
            if exit_bar is not None:
                exit_price = exit_bar.open
                exit_spots.append(exit_bar.spot)
            else:
                # European call/put premium upper bounds provide a deliberately
                # conservative fee/slippage reserve for the unavailable exit.
                premium_bound = (
                    float(spot_at_exit)
                    if spec.option_type == "CALL"
                    else float(entry.strike)
                )
                exit_price = float("nan")
                exit_spots.append(float(spot_at_exit))
                exit_cost_legs.append(
                    (exit_side, max(entry.open, premium_bound), lot_size)
                )
            if exit_bar is not None:
                exit_cost_legs.append((exit_side, exit_bar.open, lot_size))
            fills.append(
                HistoricalLegFill(
                    side=spec.side,
                    option_type=spec.option_type,
                    entry_offset=spec.offset,
                    strike=entry.strike,
                    entry_price=entry.open,
                    exit_price=exit_price,
                    entry_volume=entry.volume,
                    entry_oi=entry.oi,
                )
            )
        gross = -theoretical_max_loss
    else:
        for spec, entry, exit_bar in exit_records:
            assert exit_bar is not None
            sign = 1.0 if spec.side == "buy" else -1.0
            gross += sign * (exit_bar.open - entry.open) * lot_size
            exit_side = "sell" if spec.side == "buy" else "buy"
            exit_cost_legs.append((exit_side, exit_bar.open, lot_size))
            fills.append(
                HistoricalLegFill(
                    side=spec.side,
                    option_type=spec.option_type,
                    entry_offset=spec.offset,
                    strike=entry.strike,
                    entry_price=entry.open,
                    exit_price=exit_bar.open,
                    entry_volume=entry.volume,
                    entry_oi=entry.oi,
                )
            )
            exit_spots.append(exit_bar.spot)

    estimated_costs = (
        cost_model.multi_leg_round_trip(entry_cost_legs, exit_cost_legs)
        * float(cost_multiplier)
    )
    net = gross - estimated_costs
    max_loss = max(theoretical_max_loss + estimated_costs, 1.0)

    return OptionTradeResult(
        date=trade_date.date().isoformat(),
        strategy=strategy,
        direction=direction,
        entry_time=entry_ts.isoformat(),
        exit_time=exit_ts.isoformat(),
        quantity=lot_size,
        spot_entry=float(np.mean(entry_spots)),
        spot_exit=float(np.mean(exit_spots)),
        gross_pnl=float(gross),
        estimated_costs=float(estimated_costs),
        net_pnl=float(net),
        max_loss=float(max_loss),
        net_r=float(net / max_loss),
        data_status=data_status,
        missing_exit_legs=tuple(missing_exit_legs),
        legs=tuple(fills),
    )


def run_candidate_history(
    panel: RollingOptionPanel,
    features: pd.DataFrame,
    candidate: Candidate,
    *,
    lot_size: int | Callable[[pd.Timestamp], int],
    cost_model: OptionCostModel | None = None,
    cost_multiplier: float = 1.0,
    min_entry_volume: float = 0.0,
    min_entry_oi: float = 0.0,
    entry_time: time = ENTRY_TIME,
    exit_time: time = EXIT_TIME,
) -> CandidateHistory:
    cost_model = cost_model or OptionCostModel()
    trades = []
    signal_dates: list[str] = []
    entry_unavailable_dates: list[str] = []
    for _, row in features.iterrows():
        structure = _structure_for(candidate, row)
        if structure is None:
            continue
        direction, specs = structure
        trade_date = pd.Timestamp(row["date"])
        date_key = trade_date.date().isoformat()
        signal_dates.append(date_key)
        trade_lot = int(lot_size(trade_date) if callable(lot_size) else lot_size)
        if trade_lot <= 0:
            raise ValueError(f"invalid lot size {trade_lot} for {trade_date.date()}")
        result = execute_historical_structure(
            panel,
            trade_date=trade_date,
            strategy=candidate.key,
            direction=direction,
            specs=specs,
            lot_size=trade_lot,
            cost_model=cost_model,
            cost_multiplier=cost_multiplier,
            min_entry_volume=min_entry_volume,
            min_entry_oi=min_entry_oi,
            entry_time=entry_time,
            exit_time=exit_time,
        )
        if result is None:
            entry_unavailable_dates.append(date_key)
            continue
        record = result.to_dict()
        record.update(
            {
                "intraday_mom_pct": float(row["intraday_mom_pct"]),
                "trend_5d_pct": float(row["trend_5d_pct"]),
                "har_rv_ann": float(row["har_rv_ann"]),
                "atm_iv": float(row["atm_iv"]),
                "forecast_to_straddle": float(row["forecast_to_straddle"]),
                "iv_to_forecast": float(row["iv_to_forecast"]),
            }
        )
        record.update(
            {
                column: float(row[column])
                for column in row.index
                if (
                    str(column).startswith("kronos_")
                    or str(column)
                    in {
                        "p_terminal_up",
                        "terminal_q10_pct",
                        "terminal_q50_pct",
                        "terminal_q90_pct",
                        "rv_q50_pct",
                        "range_q50_pct",
                    }
                )
                and pd.notna(row[column])
            }
        )
        trades.append(record)
    return CandidateHistory(
        trades=pd.DataFrame(trades),
        signal_dates=tuple(signal_dates),
        entry_unavailable_dates=tuple(entry_unavailable_dates),
    )


def run_candidate(
    panel: RollingOptionPanel,
    features: pd.DataFrame,
    candidate: Candidate,
    *,
    lot_size: int | Callable[[pd.Timestamp], int],
    cost_model: OptionCostModel | None = None,
    cost_multiplier: float = 1.0,
    min_entry_volume: float = 0.0,
    min_entry_oi: float = 0.0,
    entry_time: time = ENTRY_TIME,
    exit_time: time = EXIT_TIME,
) -> pd.DataFrame:
    """Compatibility wrapper returning the auditable candidate's trade rows."""
    return run_candidate_history(
        panel,
        features,
        candidate,
        lot_size=lot_size,
        cost_model=cost_model,
        cost_multiplier=cost_multiplier,
        min_entry_volume=min_entry_volume,
        min_entry_oi=min_entry_oi,
        entry_time=entry_time,
        exit_time=exit_time,
    ).trades


def stress_trades(trades: pd.DataFrame, cost_multiplier: float) -> pd.DataFrame:
    """Reprice an unchanged trade list under a multiplicative cost stress."""
    if trades.empty:
        return trades.copy()
    if cost_multiplier <= 0:
        raise ValueError("cost_multiplier must be positive")
    out = trades.copy()
    extra_cost = (float(cost_multiplier) - 1.0) * out["estimated_costs"]
    out["estimated_costs"] = out["estimated_costs"] * float(cost_multiplier)
    out["net_pnl"] = out["gross_pnl"] - out["estimated_costs"]
    out["max_loss"] = out["max_loss"] + extra_cost
    out["net_r"] = out["net_pnl"] / out["max_loss"].clip(lower=1e-9)
    return out


def adverse_tick_stress(
    trades: pd.DataFrame,
    *,
    tick_size: float = 0.05,
    ticks_per_execution: float = 1.0,
) -> pd.DataFrame:
    """Apply adverse tick movement to every entry and exit execution."""
    if trades.empty:
        return trades.copy()
    if tick_size <= 0 or ticks_per_execution < 0:
        raise ValueError("tick_size must be positive and ticks must be non-negative")
    out = trades.copy()

    def leg_count(value: object) -> int:
        if isinstance(value, str):
            return len(json.loads(value))
        if isinstance(value, (list, tuple)):
            return len(value)
        raise ValueError("trade legs must be JSON or a sequence")

    counts = out["legs"].map(leg_count).astype(float)
    extra = (
        2.0
        * float(ticks_per_execution)
        * float(tick_size)
        * pd.to_numeric(out["quantity"], errors="raise")
        * counts
    )
    out["estimated_costs"] = out["estimated_costs"] + extra
    out["net_pnl"] = out["gross_pnl"] - out["estimated_costs"]
    out["max_loss"] = out["max_loss"] + extra
    out["net_r"] = out["net_pnl"] / out["max_loss"].clip(lower=1e-9)
    return out


def block_bootstrap_mean_lower_bound(
    trades: pd.DataFrame,
    *,
    value_column: str = "net_r",
    confidence: float = 0.95,
    samples: int = 5_000,
    seed: int = 1729,
) -> float:
    """One-sided lower bound, resampling calendar-week clusters."""
    if trades.empty or value_column not in trades:
        return float("nan")
    if not 0.5 < confidence < 1.0 or samples < 100:
        raise ValueError("confidence must exceed 0.5 and samples must be at least 100")
    work = trades[["date", value_column]].copy()
    work[value_column] = pd.to_numeric(work[value_column], errors="coerce")
    work = work.dropna()
    if work.empty:
        return float("nan")
    work["cluster"] = pd.to_datetime(work["date"]).dt.to_period("W-SUN")
    blocks = [
        group[value_column].to_numpy(dtype=float)
        for _, group in work.groupby("cluster", sort=True)
    ]
    if len(blocks) < 5:
        return float("nan")
    rng = np.random.default_rng(seed)
    means = np.empty(int(samples), dtype=float)
    for index in range(int(samples)):
        chosen = rng.integers(0, len(blocks), size=len(blocks))
        means[index] = float(
            np.concatenate([blocks[position] for position in chosen]).mean()
        )
    return float(np.quantile(means, 1.0 - confidence))


def hac_t_stat(values: pd.Series, lags: int = 12) -> float:
    """Newey-West t-statistic for a mean with Bartlett weights."""
    array = pd.to_numeric(values, errors="coerce").dropna().to_numpy(dtype=float)
    if len(array) < 3:
        return float("nan")
    residuals = array - array.mean()
    n = len(array)
    long_run_variance = float(residuals @ residuals) / n
    for lag in range(1, min(int(lags), n - 1) + 1):
        covariance = float(residuals[lag:] @ residuals[:-lag]) / n
        long_run_variance += (
            2.0 * (1.0 - lag / (int(lags) + 1.0)) * covariance
        )
    if long_run_variance <= 0 or not np.isfinite(long_run_variance):
        return float("nan")
    return float(array.mean() / math.sqrt(long_run_variance / n))


def performance_metrics(trades: pd.DataFrame) -> dict[str, float]:
    if trades.empty:
        return {
            "trades": 0,
            "total_net": 0.0,
            "mean_net": float("nan"),
            "mean_r": float("nan"),
            "win_rate": float("nan"),
            "profit_factor": float("nan"),
            "t_stat": float("nan"),
            "daily_hac_t_stat": float("nan"),
            "max_drawdown": float("nan"),
        }
    pnl = trades["net_pnl"].to_numpy(dtype=float)
    r = trades["net_r"].to_numpy(dtype=float)
    gains = pnl[pnl > 0].sum()
    losses = -pnl[pnl < 0].sum()
    t_stat = (
        float(np.mean(r) / (np.std(r, ddof=1) / math.sqrt(len(r))))
        if len(r) > 2 and np.std(r, ddof=1) > 0
        else float("nan")
    )
    equity = np.cumsum(pnl)
    running_max = np.maximum.accumulate(np.r_[0.0, equity])
    drawdowns = np.r_[0.0, equity] - running_max
    daily_r = (
        trades.assign(
            _date=pd.to_datetime(trades["date"]).dt.normalize(),
            _net_r=pd.to_numeric(trades["net_r"], errors="coerce"),
        )
        .groupby("_date", sort=True)["_net_r"]
        .mean()
    )
    return {
        "trades": int(len(trades)),
        "total_net": float(pnl.sum()),
        "mean_net": float(pnl.mean()),
        "mean_r": float(r.mean()),
        "win_rate": float((pnl > 0).mean()),
        "profit_factor": float(gains / losses) if losses > 0 else float("inf"),
        "t_stat": t_stat,
        "daily_hac_t_stat": hac_t_stat(daily_r),
        "max_drawdown": float(drawdowns.min()),
    }


def default_candidate_grid() -> list[Candidate]:
    candidates: list[Candidate] = []
    for threshold in (0.10, 0.20, 0.30, 0.40):
        for wing in (2, 3):
            for trend in (False, True):
                candidates.append(
                    Candidate("debit_momentum", threshold, wing, trend)
                )
    for threshold in (0.10, 0.20, 0.30, 0.40):
        for wing in (2, 3):
            for trend in (False, True):
                candidates.append(
                    Candidate("credit_momentum", threshold, wing, trend)
                )
    for threshold in (0.60, 0.80, 1.00, 1.20):
        candidates.append(Candidate("long_straddle", threshold))
    for threshold in (1.00, 1.20, 1.50, 2.00):
        for cap in (0.10, 0.20, 0.30):
            candidates.append(Candidate("iron_condor", threshold, 3, False, cap))
    return candidates


def long_premium_candidate_grid() -> list[Candidate]:
    """Frozen candidate set containing option purchases only."""
    candidates = [
        Candidate("long_momentum", threshold, wing=0, trend_confirm=trend)
        for threshold in (0.10, 0.20, 0.30, 0.40)
        for trend in (False, True)
    ]
    candidates.extend(
        Candidate("long_straddle", threshold, wing=0)
        for threshold in (0.60, 0.80, 1.00, 1.20)
    )
    return candidates


def kronos_long_premium_candidate_grid() -> list[Candidate]:
    """Frozen one-hour candidate set containing option purchases only."""
    candidates = [
        Candidate("kronos_long_direction", threshold, wing=0)
        for threshold in (0.05, 0.10, 0.20, 0.30)
    ]
    candidates.extend(
        Candidate("kronos_long_straddle", threshold, wing=0)
        for threshold in (0.60, 0.80, 1.00, 1.20)
    )
    candidates.extend(
        Candidate("kronos_rv_straddle", threshold, wing=0)
        for threshold in (1.00, 1.20, 1.50)
    )
    return candidates


def chronological_splits(
    features: pd.DataFrame, train_fraction: float = 0.60, validation_fraction: float = 0.20
) -> dict[str, set[str]]:
    dates = sorted(pd.Timestamp(value).date().isoformat() for value in features["date"].unique())
    n = len(dates)
    train_end = max(1, int(n * train_fraction))
    validation_end = max(train_end + 1, int(n * (train_fraction + validation_fraction)))
    return {
        "train": set(dates[:train_end]),
        "validation": set(dates[train_end:validation_end]),
        "test": set(dates[validation_end:]),
    }


def evaluate_grid(
    panel: RollingOptionPanel,
    features: pd.DataFrame,
    *,
    lot_size: int | Callable[[pd.Timestamp], int],
    candidates: Iterable[Candidate] | None = None,
    min_train_trades: int = 20,
    min_validation_trades: int = 8,
    cost_model: OptionCostModel | None = None,
) -> tuple[pd.DataFrame, Candidate | None, dict[str, pd.DataFrame]]:
    """Select on train/validation only; return an untouched test result."""
    candidates = list(candidates or default_candidate_grid())
    cost_model = cost_model or OptionCostModel()
    splits = chronological_splits(features)
    rows = []
    trade_cache: dict[str, pd.DataFrame] = {}

    for candidate in candidates:
        history = run_candidate_history(
            panel,
            features,
            candidate,
            lot_size=lot_size,
            cost_model=cost_model,
            cost_multiplier=1.0,
        )
        base = history.trades
        stressed = stress_trades(base, 1.5)
        trade_cache[candidate.key] = base
        metrics = {}
        # Do not even calculate candidate-level test metrics.  Only the one
        # rule selected from train/validation is allowed to touch the lockbox.
        for split in ("train", "validation"):
            dates = splits[split]
            subset = base[base["date"].isin(dates)] if not base.empty else base
            stress_subset = (
                stressed[stressed["date"].isin(dates)] if not stressed.empty else stressed
            )
            m = performance_metrics(subset)
            sm = performance_metrics(stress_subset)
            for key, value in m.items():
                metrics[f"{split}_{key}"] = value
            metrics[f"{split}_stress15_total_net"] = sm["total_net"]
            metrics[f"{split}_stress15_mean_r"] = sm["mean_r"]
            for key, value in history.coverage(dates).items():
                metrics[f"{split}_{key}"] = value
        rows.append({"candidate": candidate.key, **metrics})

    table = pd.DataFrame(rows)
    if table.empty:
        return table, None, {}
    eligible = table[
        (table["train_trades"] >= min_train_trades)
        & (table["validation_trades"] >= min_validation_trades)
        & (table["train_entry_coverage"] >= 0.95)
        & (table["validation_entry_coverage"] >= 0.95)
        & (table["train_fixed_exit_coverage"] >= 1.0)
        & (table["validation_fixed_exit_coverage"] >= 1.0)
        & (table["train_stress15_mean_r"] > 0)
        & (table["validation_stress15_mean_r"] > 0)
    ].copy()
    if eligible.empty:
        return table.sort_values("validation_mean_r", ascending=False), None, {}

    # Lower-confidence-bound style score, with the validation set carrying
    # more weight than the training sample.  The locked test is never used.
    eligible["selection_score"] = (
        0.25 * eligible["train_stress15_mean_r"]
        + 0.75 * eligible["validation_stress15_mean_r"]
    )
    winner_key = eligible.sort_values("selection_score", ascending=False).iloc[0][
        "candidate"
    ]
    winner = next(candidate for candidate in candidates if candidate.key == winner_key)
    winner_trades = trade_cache[winner_key]
    split_trades = {
        split: winner_trades[winner_trades["date"].isin(dates)].copy()
        for split, dates in splits.items()
    }
    return table.sort_values("validation_mean_r", ascending=False), winner, split_trades


def walk_forward_evaluate(
    panel: RollingOptionPanel,
    features: pd.DataFrame,
    *,
    lot_size: int | Callable[[pd.Timestamp], int],
    candidates: Iterable[Candidate] | None = None,
    warmup_sessions: int = 160,
    validation_sessions: int = 50,
    test_sessions: int = 50,
    min_train_trades: int = 25,
    min_validation_trades: int = 6,
    min_entry_volume: float = 0.0,
    min_entry_oi: float = 0.0,
    cost_model: OptionCostModel | None = None,
    entry_time: time = ENTRY_TIME,
    exit_time: time = EXIT_TIME,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Nested expanding walk-forward selection with non-overlapping tests.

    At each fold, all dates before the test block are split into an expanding
    training set and a recent validation set.  Candidate test P&L is never read
    until a single winner has been selected at 1.5x costs.
    """
    candidates = list(candidates or default_candidate_grid())
    cost_model = cost_model or OptionCostModel()
    dates = sorted(
        pd.Timestamp(value).date().isoformat() for value in features["date"].unique()
    )
    if len(dates) < warmup_sessions + 1:
        return pd.DataFrame(), pd.DataFrame()

    history_cache: dict[str, CandidateHistory] = {}
    stress_cache: dict[str, pd.DataFrame] = {}
    for candidate in candidates:
        history = run_candidate_history(
            panel,
            features,
            candidate,
            lot_size=lot_size,
            cost_model=cost_model,
            min_entry_volume=min_entry_volume,
            min_entry_oi=min_entry_oi,
            entry_time=entry_time,
            exit_time=exit_time,
        )
        history_cache[candidate.key] = history
        stress_cache[candidate.key] = stress_trades(history.trades, 1.5)

    fold_rows: list[dict] = []
    oos_pieces: list[pd.DataFrame] = []
    fold_number = 0
    for test_start in range(warmup_sessions, len(dates), test_sessions):
        test_end = min(test_start + test_sessions, len(dates))
        if test_end <= test_start:
            continue
        past = dates[:test_start]
        if len(past) <= validation_sessions:
            continue
        train_dates = set(past[:-validation_sessions])
        validation_dates = set(past[-validation_sessions:])
        test_dates = set(dates[test_start:test_end])

        selection_rows = []
        for candidate in candidates:
            history = history_cache[candidate.key]
            base = history.trades
            stressed = stress_cache[candidate.key]
            train = base[base["date"].isin(train_dates)] if not base.empty else base
            validation = (
                base[base["date"].isin(validation_dates)] if not base.empty else base
            )
            train_stress = (
                stressed[stressed["date"].isin(train_dates)]
                if not stressed.empty
                else stressed
            )
            validation_stress = (
                stressed[stressed["date"].isin(validation_dates)]
                if not stressed.empty
                else stressed
            )
            train_m = performance_metrics(train)
            validation_m = performance_metrics(validation)
            train_sm = performance_metrics(train_stress)
            validation_sm = performance_metrics(validation_stress)
            train_coverage = history.coverage(train_dates)
            validation_coverage = history.coverage(validation_dates)
            if (
                train_m["trades"] < min_train_trades
                or validation_m["trades"] < min_validation_trades
                or train_coverage["entry_coverage"] < 0.95
                or validation_coverage["entry_coverage"] < 0.95
                or train_coverage["fixed_exit_coverage"] < 1.0
                or validation_coverage["fixed_exit_coverage"] < 1.0
                or train_sm["mean_r"] <= 0
                or validation_sm["mean_r"] <= 0
            ):
                continue
            score = (
                0.25 * train_sm["mean_r"] + 0.75 * validation_sm["mean_r"]
            )
            selection_rows.append(
                {
                    "candidate": candidate.key,
                    "selection_score": score,
                    "train_trades": train_m["trades"],
                    "train_stress15_total": train_sm["total_net"],
                    "validation_trades": validation_m["trades"],
                    "validation_stress15_total": validation_sm["total_net"],
                    "train_fixed_exit_coverage": train_coverage[
                        "fixed_exit_coverage"
                    ],
                    "train_missing_exit_penalties": train_coverage[
                        "missing_exit_penalties"
                    ],
                    "validation_fixed_exit_coverage": validation_coverage[
                        "fixed_exit_coverage"
                    ],
                    "validation_missing_exit_penalties": validation_coverage[
                        "missing_exit_penalties"
                    ],
                }
            )

        fold_number += 1
        base_record = {
            "fold": fold_number,
            "train_start": min(train_dates),
            "train_end": max(train_dates),
            "validation_start": min(validation_dates),
            "validation_end": max(validation_dates),
            "test_start": min(test_dates),
            "test_end": max(test_dates),
        }
        if not selection_rows:
            fold_rows.append(
                {**base_record, "winner": None, "status": "NO_ELIGIBLE_RULE"}
            )
            continue
        winner_row = max(selection_rows, key=lambda row: row["selection_score"])
        winner_key = str(winner_row["candidate"])
        winner_history = history_cache[winner_key]
        test = winner_history.trades
        test = test[test["date"].isin(test_dates)].copy() if not test.empty else test
        test15 = stress_trades(test, 1.5)
        test20 = stress_trades(test, 2.0)
        metrics = performance_metrics(test)
        metrics15 = performance_metrics(test15)
        metrics20 = performance_metrics(test20)
        test_coverage = winner_history.coverage(test_dates)
        fold_rows.append(
            {
                **base_record,
                **winner_row,
                "winner": winner_key,
                "status": "SELECTED",
                **{f"test_{key}": value for key, value in metrics.items()},
                "test_stress15_total": metrics15["total_net"],
                "test_stress15_mean_r": metrics15["mean_r"],
                "test_stress20_total": metrics20["total_net"],
                "test_stress20_mean_r": metrics20["mean_r"],
                **{
                    f"test_{key}": value
                    for key, value in test_coverage.items()
                },
            }
        )
        if not test.empty:
            test["fold"] = fold_number
            test["selected_candidate"] = winner_key
            oos_pieces.append(test)

    oos = pd.concat(oos_pieces, ignore_index=True) if oos_pieces else pd.DataFrame()
    return pd.DataFrame(fold_rows), oos
