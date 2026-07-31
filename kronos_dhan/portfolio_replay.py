"""Pure, capacity-aware replay of frozen historical option candidates.

The replay consumes already labelled candidate trades.  It does not fetch
market data, choose contracts, size orders, or call a broker.  Admission uses
only fields known by ``entry_time``; the frozen future ``net_r`` is used solely
after admission to build realised equity and drawdown.

At a shared entry timestamp candidates are considered by:

1. higher calibrated EV,
2. higher calibrated probability,
3. lower selection rank, and
4. lexical candidate id as a deterministic final tie-break.

There is deliberately no minimum-trade quota.  A replay can accept zero trades
when its probability/EV/rank gates reject every candidate.
"""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral
from typing import Any

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = frozenset(
    {
        "candidate_id",
        "symbol",
        "decision_time",
        "entry_time",
        "exit_time",
        "net_r",
        "calibrated_probability",
        "calibrated_ev_r",
        "selection_rank",
        "risk_rupees",
    }
)

_OPTIONAL_COST_COLUMNS = (
    "base_transaction_cost_rupees",
    "base_slippage_rupees",
)
FROZEN_SAME_SYMBOL_REENTRY_COOLDOWN_MINUTES = 60


@dataclass(frozen=True)
class PortfolioReplayConfig:
    """Capacity, gate, and cost-stress assumptions for one replay.

    Daily limits are based on the entry session.  Position limits are exact
    timestamp overlaps: a position whose exit equals a new entry timestamp is
    already closed and does not consume capacity.

    ``net_r`` is assumed to be net of the supplied base costs.  Multipliers
    above one subtract only the incremental cost/slippage from that base result.
    """

    initial_equity_rupees: float = 1_000_000.0
    max_simultaneous_positions: int = 5
    max_positions_per_symbol: int = 1
    max_daily_trades: int | None = 10
    max_daily_risk_rupees: float | None = None
    same_symbol_reentry_cooldown_minutes: int = (
        FROZEN_SAME_SYMBOL_REENTRY_COOLDOWN_MINUTES
    )
    min_calibrated_probability: float | None = None
    min_calibrated_ev_r: float | None = None
    max_selection_rank: float | None = None
    transaction_cost_multiplier: float = 1.0
    slippage_multiplier: float = 1.0
    priority_columns: tuple[str, ...] = (
        "calibrated_ev_r",
        "calibrated_probability",
        "selection_rank",
    )
    priority_ascending: tuple[bool, ...] = (False, False, True)

    def __post_init__(self) -> None:
        if not np.isfinite(self.initial_equity_rupees) or self.initial_equity_rupees <= 0:
            raise ValueError("initial_equity_rupees must be finite and positive")
        if (
            not isinstance(self.max_simultaneous_positions, Integral)
            or isinstance(self.max_simultaneous_positions, bool)
            or self.max_simultaneous_positions < 1
        ):
            raise ValueError("max_simultaneous_positions must be a positive integer")
        if (
            not isinstance(self.max_positions_per_symbol, Integral)
            or isinstance(self.max_positions_per_symbol, bool)
            or self.max_positions_per_symbol < 1
        ):
            raise ValueError("max_positions_per_symbol must be a positive integer")
        if self.max_daily_trades is not None and (
            not isinstance(self.max_daily_trades, Integral)
            or isinstance(self.max_daily_trades, bool)
            or self.max_daily_trades < 1
        ):
            raise ValueError("max_daily_trades must be None or a positive integer")
        if self.max_daily_risk_rupees is not None and (
            not np.isfinite(self.max_daily_risk_rupees)
            or self.max_daily_risk_rupees <= 0
        ):
            raise ValueError("max_daily_risk_rupees must be None or finite and positive")
        if (
            not isinstance(
                self.same_symbol_reentry_cooldown_minutes, Integral
            )
            or isinstance(
                self.same_symbol_reentry_cooldown_minutes, bool
            )
            or self.same_symbol_reentry_cooldown_minutes
            != FROZEN_SAME_SYMBOL_REENTRY_COOLDOWN_MINUTES
        ):
            raise ValueError(
                "same_symbol_reentry_cooldown_minutes is frozen at 60"
            )
        if self.min_calibrated_probability is not None and not (
            0.0 <= self.min_calibrated_probability <= 1.0
        ):
            raise ValueError("min_calibrated_probability must be between zero and one")
        if self.min_calibrated_ev_r is not None and not np.isfinite(
            self.min_calibrated_ev_r
        ):
            raise ValueError("min_calibrated_ev_r must be finite")
        if self.max_selection_rank is not None and (
            not np.isfinite(self.max_selection_rank) or self.max_selection_rank <= 0
        ):
            raise ValueError("max_selection_rank must be finite and positive")
        if (
            not np.isfinite(self.transaction_cost_multiplier)
            or self.transaction_cost_multiplier < 1.0
        ):
            raise ValueError("transaction_cost_multiplier must be at least one")
        if not np.isfinite(self.slippage_multiplier) or self.slippage_multiplier < 1.0:
            raise ValueError("slippage_multiplier must be at least one")
        if len(self.priority_columns) != len(self.priority_ascending):
            raise ValueError("priority_columns and priority_ascending must have equal length")
        if not self.priority_columns or len(set(self.priority_columns)) != len(
            self.priority_columns
        ):
            raise ValueError("priority_columns must be non-empty and unique")
        unknown = set(self.priority_columns).difference(
            {"calibrated_probability", "calibrated_ev_r", "selection_rank"}
        )
        if unknown:
            raise ValueError(
                "priority may use only causal probability/EV/rank fields; "
                f"unknown columns: {sorted(unknown)}"
            )


@dataclass(frozen=True)
class PortfolioReplayResult:
    """Auditable outputs from :func:`replay_candidate_portfolio`."""

    decisions: pd.DataFrame
    accepted: pd.DataFrame
    rejected: pd.DataFrame
    equity_curve: pd.DataFrame
    daily_metrics: pd.DataFrame
    rejection_summary: pd.DataFrame
    summary: dict[str, Any]


def _normalise_candidates(candidates: pd.DataFrame) -> pd.DataFrame:
    missing = REQUIRED_COLUMNS.difference(candidates.columns)
    if missing:
        raise ValueError(f"missing portfolio replay columns: {sorted(missing)}")

    frame = candidates.copy()
    if frame["candidate_id"].isna().any() or frame["symbol"].isna().any():
        raise ValueError("candidate_id and symbol cannot be null")
    frame["candidate_id"] = frame["candidate_id"].astype(str)
    frame["symbol"] = frame["symbol"].astype(str)
    if (frame["candidate_id"].str.len() == 0).any():
        raise ValueError("candidate_id cannot be empty")
    if (frame["symbol"].str.len() == 0).any():
        raise ValueError("symbol cannot be empty")
    if frame["candidate_id"].duplicated().any():
        duplicates = sorted(frame.loc[frame["candidate_id"].duplicated(), "candidate_id"])
        raise ValueError(f"candidate_id must be unique; duplicates: {duplicates[:5]}")

    for column in ("decision_time", "entry_time", "exit_time"):
        frame[column] = pd.to_datetime(frame[column], errors="raise")
        if frame[column].isna().any():
            raise ValueError(f"{column} cannot contain NaT")
    if (frame["decision_time"] > frame["entry_time"]).any():
        raise ValueError("decision_time must be at or before entry_time")
    if (frame["entry_time"] >= frame["exit_time"]).any():
        raise ValueError("exit_time must be strictly after entry_time")

    numeric = (
        "net_r",
        "calibrated_probability",
        "calibrated_ev_r",
        "selection_rank",
        "risk_rupees",
    )
    for column in numeric:
        frame[column] = pd.to_numeric(frame[column], errors="raise").astype(float)
        if not np.isfinite(frame[column].to_numpy(dtype=float)).all():
            raise ValueError(f"{column} must contain only finite values")
    if not frame["calibrated_probability"].between(0.0, 1.0).all():
        raise ValueError("calibrated_probability must be between zero and one")
    if (frame["selection_rank"] <= 0).any():
        raise ValueError("selection_rank must be positive")
    if (frame["risk_rupees"] <= 0).any():
        raise ValueError("risk_rupees must be positive")

    for column in _OPTIONAL_COST_COLUMNS:
        if column not in frame:
            frame[column] = 0.0
        frame[column] = pd.to_numeric(frame[column], errors="raise").astype(float)
        if (
            not np.isfinite(frame[column].to_numpy(dtype=float)).all()
            or (frame[column] < 0).any()
        ):
            raise ValueError(f"{column} must contain finite non-negative values")

    return frame


def _add_cost_stress_fields(
    frame: pd.DataFrame,
    config: PortfolioReplayConfig,
) -> pd.DataFrame:
    out = frame.copy()
    out["base_net_pnl_rupees"] = out["net_r"] * out["risk_rupees"]
    out["implied_gross_pnl_rupees"] = (
        out["base_net_pnl_rupees"]
        + out["base_transaction_cost_rupees"]
        + out["base_slippage_rupees"]
    )
    out["transaction_cost_multiplier"] = config.transaction_cost_multiplier
    out["slippage_multiplier"] = config.slippage_multiplier
    out["stressed_transaction_cost_rupees"] = (
        out["base_transaction_cost_rupees"] * config.transaction_cost_multiplier
    )
    out["stressed_slippage_rupees"] = (
        out["base_slippage_rupees"] * config.slippage_multiplier
    )
    out["cost_stress_increment_rupees"] = (
        out["stressed_transaction_cost_rupees"]
        - out["base_transaction_cost_rupees"]
        + out["stressed_slippage_rupees"]
        - out["base_slippage_rupees"]
    )
    out["counterfactual_stressed_net_pnl_rupees"] = (
        out["base_net_pnl_rupees"] - out["cost_stress_increment_rupees"]
    )
    out["counterfactual_stressed_net_r"] = (
        out["counterfactual_stressed_net_pnl_rupees"] / out["risk_rupees"]
    )
    return out


def _gate_reason(row: pd.Series, config: PortfolioReplayConfig) -> str | None:
    if (
        config.min_calibrated_probability is not None
        and row["calibrated_probability"] < config.min_calibrated_probability
    ):
        return "below_probability_gate"
    if (
        config.min_calibrated_ev_r is not None
        and row["calibrated_ev_r"] < config.min_calibrated_ev_r
    ):
        return "below_ev_gate"
    if (
        config.max_selection_rank is not None
        and row["selection_rank"] > config.max_selection_rank
    ):
        return "outside_rank_gate"
    return None


def _build_equity_curve(
    accepted: pd.DataFrame,
    initial_equity: float,
) -> pd.DataFrame:
    columns = [
        "realization_order",
        "candidate_id",
        "symbol",
        "exit_time",
        "base_net_pnl_rupees",
        "stressed_net_pnl_rupees",
        "stressed_net_r",
        "cumulative_stressed_pnl_rupees",
        "equity_rupees",
        "running_peak_rupees",
        "drawdown_rupees",
        "drawdown_pct",
    ]
    if accepted.empty:
        return pd.DataFrame(columns=columns)

    curve = accepted.sort_values(
        ["exit_time", "candidate_id"], kind="mergesort"
    ).reset_index(drop=True)
    curve["realization_order"] = np.arange(1, len(curve) + 1)
    curve["cumulative_stressed_pnl_rupees"] = curve[
        "stressed_net_pnl_rupees"
    ].cumsum()
    curve["equity_rupees"] = (
        initial_equity + curve["cumulative_stressed_pnl_rupees"]
    )
    peaks = np.maximum.accumulate(
        np.r_[initial_equity, curve["equity_rupees"].to_numpy(dtype=float)]
    )[1:]
    curve["running_peak_rupees"] = peaks
    curve["drawdown_rupees"] = peaks - curve["equity_rupees"]
    curve["drawdown_pct"] = np.divide(
        curve["drawdown_rupees"],
        peaks,
        out=np.zeros(len(curve), dtype=float),
        where=peaks != 0,
    )
    return curve[columns]


def _build_daily_metrics(
    decisions: pd.DataFrame,
    accepted: pd.DataFrame,
    equity_curve: pd.DataFrame,
    initial_equity: float,
) -> pd.DataFrame:
    columns = [
        "date",
        "candidates_considered",
        "accepted_entries",
        "rejected_candidates",
        "risk_committed_rupees",
        "realized_exits",
        "winning_exits",
        "win_rate",
        "base_net_pnl_rupees",
        "stressed_net_pnl_rupees",
        "stressed_net_r",
        "ending_equity_rupees",
        "ending_drawdown_rupees",
        "ending_drawdown_pct",
        "max_drawdown_to_date_rupees",
        "max_drawdown_to_date_pct",
        "open_positions_at_close",
    ]
    if decisions.empty:
        return pd.DataFrame(columns=columns)

    entry_dates = set(pd.DatetimeIndex(decisions["entry_time"]).normalize())
    exit_dates = set(pd.DatetimeIndex(accepted["exit_time"]).normalize())
    dates = sorted(entry_dates | exit_dates)
    rows: list[dict[str, Any]] = []
    equity = float(initial_equity)
    running_peak = float(initial_equity)
    maximum_drawdown = 0.0
    maximum_drawdown_pct = 0.0

    for day in dates:
        considered = decisions[
            pd.DatetimeIndex(decisions["entry_time"]).normalize() == day
        ]
        entries = accepted[
            pd.DatetimeIndex(accepted["entry_time"]).normalize() == day
        ]
        exits = accepted[
            pd.DatetimeIndex(accepted["exit_time"]).normalize() == day
        ].sort_values(["exit_time", "candidate_id"], kind="mergesort")

        for pnl in exits["stressed_net_pnl_rupees"].to_numpy(dtype=float):
            equity += float(pnl)
            running_peak = max(running_peak, equity)
            drawdown = running_peak - equity
            drawdown_pct = drawdown / running_peak if running_peak else 0.0
            maximum_drawdown = max(maximum_drawdown, drawdown)
            maximum_drawdown_pct = max(maximum_drawdown_pct, drawdown_pct)

        ending_drawdown = running_peak - equity
        ending_drawdown_pct = ending_drawdown / running_peak if running_peak else 0.0
        open_at_close = accepted[
            (pd.DatetimeIndex(accepted["entry_time"]).normalize() <= day)
            & (pd.DatetimeIndex(accepted["exit_time"]).normalize() > day)
        ]
        realized_exits = len(exits)
        wins = int((exits["stressed_net_pnl_rupees"] > 0).sum())
        rows.append(
            {
                "date": day,
                "candidates_considered": int(len(considered)),
                "accepted_entries": int(len(entries)),
                "rejected_candidates": int((~considered["accepted"]).sum()),
                "risk_committed_rupees": float(entries["risk_rupees"].sum()),
                "realized_exits": int(realized_exits),
                "winning_exits": wins,
                "win_rate": (
                    float(wins / realized_exits) if realized_exits else float("nan")
                ),
                "base_net_pnl_rupees": float(exits["base_net_pnl_rupees"].sum()),
                "stressed_net_pnl_rupees": float(
                    exits["stressed_net_pnl_rupees"].sum()
                ),
                "stressed_net_r": float(exits["stressed_net_r"].sum()),
                "ending_equity_rupees": equity,
                "ending_drawdown_rupees": ending_drawdown,
                "ending_drawdown_pct": ending_drawdown_pct,
                "max_drawdown_to_date_rupees": maximum_drawdown,
                "max_drawdown_to_date_pct": maximum_drawdown_pct,
                "open_positions_at_close": int(len(open_at_close)),
            }
        )
    return pd.DataFrame(rows, columns=columns)


def _profit_factor(pnl: pd.Series) -> float:
    wins = float(pnl[pnl > 0].sum())
    losses = float(-pnl[pnl < 0].sum())
    if losses > 0:
        return wins / losses
    if wins > 0:
        return float("inf")
    return float("nan")


def replay_candidate_portfolio(
    candidates: pd.DataFrame,
    *,
    config: PortfolioReplayConfig | None = None,
    include_daily_metrics: bool = True,
) -> PortfolioReplayResult:
    """Replay frozen candidates subject to gates and portfolio capacity.

    Capacity is allocated in causal entry-time order.  At a shared timestamp,
    only configured probability/EV/rank fields determine priority; future
    ``net_r`` never participates.  Rejected rows keep counterfactual outcome
    fields for attribution, but contribute neither P&L nor risk to the replay.

    Validation-grid searches may set ``include_daily_metrics=False`` because
    they only need accepted trades and the exit-ordered equity curve.  This
    skips the comparatively expensive calendar-day report without changing a
    single admission decision or performance value used for policy selection.
    """

    config = config or PortfolioReplayConfig()
    frame = _add_cost_stress_fields(_normalise_candidates(candidates), config)
    sort_columns = [
        "entry_time",
        *config.priority_columns,
        "candidate_id",
    ]
    sort_ascending = [
        True,
        *config.priority_ascending,
        True,
    ]
    ordered = frame.sort_values(
        sort_columns,
        ascending=sort_ascending,
        kind="mergesort",
    ).reset_index(drop=True)

    active: list[dict[str, Any]] = []
    daily_trades: dict[pd.Timestamp, int] = {}
    daily_risk: dict[pd.Timestamp, float] = {}
    priority_at_timestamp: dict[pd.Timestamp, int] = {}
    last_accepted_exit_by_symbol: dict[str, pd.Timestamp] = {}
    audit_rows: list[dict[str, Any]] = []

    for replay_index, row in ordered.iterrows():
        entry_time = row["entry_time"]
        entry_date = entry_time.normalize()
        active = [position for position in active if position["exit_time"] > entry_time]
        active_before = len(active)
        symbol_active_before = sum(
            position["symbol"] == row["symbol"] for position in active
        )
        previous_symbol_exit = last_accepted_exit_by_symbol.get(
            row["symbol"]
        )
        symbol_cooldown_until = (
            previous_symbol_exit
            + pd.Timedelta(
                minutes=config.same_symbol_reentry_cooldown_minutes
            )
            if previous_symbol_exit is not None
            else pd.NaT
        )
        accepted_today = daily_trades.get(entry_date, 0)
        risk_today = daily_risk.get(entry_date, 0.0)
        priority = priority_at_timestamp.get(entry_time, 0) + 1
        priority_at_timestamp[entry_time] = priority

        reason = _gate_reason(row, config)
        if reason is None and (
            config.max_daily_trades is not None
            and accepted_today >= config.max_daily_trades
        ):
            reason = "daily_trade_cap"
        if reason is None and (
            config.max_daily_risk_rupees is not None
            and risk_today + row["risk_rupees"]
            > config.max_daily_risk_rupees + 1e-9
        ):
            reason = "daily_risk_cap"
        if reason is None and symbol_active_before >= config.max_positions_per_symbol:
            reason = "per_symbol_position_cap"
        if (
            reason is None
            and pd.notna(symbol_cooldown_until)
            and entry_time < symbol_cooldown_until
        ):
            reason = "same_symbol_reentry_cooldown"
        if reason is None and active_before >= config.max_simultaneous_positions:
            reason = "simultaneous_position_cap"

        is_accepted = reason is None
        if is_accepted:
            reason = "accepted"
            daily_trades[entry_date] = accepted_today + 1
            daily_risk[entry_date] = risk_today + float(row["risk_rupees"])
            active.append(
                {
                    "candidate_id": row["candidate_id"],
                    "symbol": row["symbol"],
                    "exit_time": row["exit_time"],
                }
            )
            last_accepted_exit_by_symbol[row["symbol"]] = row[
                "exit_time"
            ]

        output = row.to_dict()
        output.update(
            {
                "replay_order": int(replay_index + 1),
                "priority_at_entry_time": int(priority),
                "accepted": bool(is_accepted),
                "decision_reason": reason,
                "active_positions_before": int(active_before),
                "same_symbol_positions_before": int(symbol_active_before),
                "previous_same_symbol_accepted_exit_time": (
                    previous_symbol_exit
                    if previous_symbol_exit is not None
                    else pd.NaT
                ),
                "same_symbol_reentry_eligible_time": (
                    symbol_cooldown_until
                ),
                "same_symbol_reentry_cooldown_minutes": int(
                    config.same_symbol_reentry_cooldown_minutes
                ),
                "daily_accepted_before": int(accepted_today),
                "daily_risk_before_rupees": float(risk_today),
                "daily_risk_after_rupees": (
                    float(risk_today + row["risk_rupees"])
                    if is_accepted
                    else float(risk_today)
                ),
                "stressed_net_pnl_rupees": (
                    float(row["counterfactual_stressed_net_pnl_rupees"])
                    if is_accepted
                    else float("nan")
                ),
                "stressed_net_r": (
                    float(row["counterfactual_stressed_net_r"])
                    if is_accepted
                    else float("nan")
                ),
            }
        )
        audit_rows.append(output)

    if audit_rows:
        decisions = pd.DataFrame(audit_rows)
    else:
        decisions = ordered.copy()
        empty_columns: dict[str, object] = {
            "replay_order": pd.Series(dtype="int64"),
            "priority_at_entry_time": pd.Series(dtype="int64"),
            "accepted": pd.Series(dtype="bool"),
            "decision_reason": pd.Series(dtype="object"),
            "active_positions_before": pd.Series(dtype="int64"),
            "same_symbol_positions_before": pd.Series(dtype="int64"),
            "previous_same_symbol_accepted_exit_time": pd.Series(
                dtype="datetime64[ns]"
            ),
            "same_symbol_reentry_eligible_time": pd.Series(
                dtype="datetime64[ns]"
            ),
            "same_symbol_reentry_cooldown_minutes": pd.Series(
                dtype="int64"
            ),
            "daily_accepted_before": pd.Series(dtype="int64"),
            "daily_risk_before_rupees": pd.Series(dtype="float64"),
            "daily_risk_after_rupees": pd.Series(dtype="float64"),
            "stressed_net_pnl_rupees": pd.Series(dtype="float64"),
            "stressed_net_r": pd.Series(dtype="float64"),
        }
        for column, values in empty_columns.items():
            decisions[column] = values
    accepted = decisions[decisions["accepted"]].copy().reset_index(drop=True)
    rejected = decisions[~decisions["accepted"]].copy().reset_index(drop=True)
    equity_curve = _build_equity_curve(accepted, config.initial_equity_rupees)
    daily_metrics = _build_daily_metrics(
        (
            decisions
            if include_daily_metrics
            else decisions.iloc[0:0]
        ),
        accepted if include_daily_metrics else accepted.iloc[0:0],
        equity_curve if include_daily_metrics else equity_curve.iloc[0:0],
        config.initial_equity_rupees,
    )
    rejection_summary = (
        rejected.groupby("decision_reason", sort=True)
        .size()
        .rename("count")
        .reset_index()
    )

    pnl = accepted["stressed_net_pnl_rupees"]
    final_equity = (
        float(equity_curve["equity_rupees"].iloc[-1])
        if not equity_curve.empty
        else float(config.initial_equity_rupees)
    )
    summary: dict[str, Any] = {
        "candidate_count": int(len(decisions)),
        "accepted_count": int(len(accepted)),
        "rejected_count": int(len(rejected)),
        "acceptance_rate": (
            float(len(accepted) / len(decisions)) if len(decisions) else float("nan")
        ),
        "initial_equity_rupees": float(config.initial_equity_rupees),
        "final_equity_rupees": final_equity,
        "total_stressed_net_pnl_rupees": float(pnl.sum()),
        "total_stressed_net_r": float(accepted["stressed_net_r"].sum()),
        "return_pct": (
            (final_equity / config.initial_equity_rupees - 1.0) * 100.0
        ),
        "win_rate": (
            float((pnl > 0).mean()) if not accepted.empty else float("nan")
        ),
        "profit_factor": _profit_factor(pnl),
        "max_drawdown_rupees": (
            float(equity_curve["drawdown_rupees"].max())
            if not equity_curve.empty
            else 0.0
        ),
        "max_drawdown_pct": (
            float(equity_curve["drawdown_pct"].max())
            if not equity_curve.empty
            else 0.0
        ),
        "total_risk_committed_rupees": float(accepted["risk_rupees"].sum()),
        "max_simultaneous_positions_observed": (
            int(accepted["active_positions_before"].max() + 1)
            if not accepted.empty
            else 0
        ),
        "transaction_cost_multiplier": float(config.transaction_cost_multiplier),
        "slippage_multiplier": float(config.slippage_multiplier),
        "same_symbol_reentry_cooldown_minutes": int(
            config.same_symbol_reentry_cooldown_minutes
        ),
        "same_symbol_reentry_cooldown_rejections": int(
            decisions["decision_reason"]
            .eq("same_symbol_reentry_cooldown")
            .sum()
        ),
    }
    return PortfolioReplayResult(
        decisions=decisions,
        accepted=accepted,
        rejected=rejected,
        equity_curve=equity_curve,
        daily_metrics=daily_metrics,
        rejection_summary=rejection_summary,
        summary=summary,
    )
