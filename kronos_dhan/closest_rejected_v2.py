"""Causal forced-fallback replay for V2 closest-rejected research.

The selector consumes V1 outer-test diagnostics, but future option outcomes do
not participate in admission or ordering.  Outcome columns are attached only
after exactly one executable rejection has been selected per checkpoint.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from .historical_mover_replay import (
    SETUP_GATES,
    probability_rr_schedule,
)
from .portfolio_replay import (
    PortfolioReplayConfig,
    PortfolioReplayResult,
    replay_candidate_portfolio,
)


V2_VERSION = "closest_rejected_checkpoint_v2"
PARENT_V1_COMMIT = "81d27e06610880149b7ecbdb1a801076d40f9d1a"
PARENT_FREEZE_ID = "c481976f42fd267e740cb99a"

_TARGET_SUFFIXES = (
    "resolved",
    "exit_time",
    "base_net_r",
    "net_1p5x_r",
    "net_2x_r",
    "tick_stress_net_r",
)
_SETUP_PRIORITY = {
    "higher_low": 0,
    "lower_high": 0,
    "vwap_continuation": 1,
    "vwap_reclaim": 1,
    "vwap_reject": 1,
    "opening_retest": 2,
    "opening_drive": 2,
    "direct_mover_continuation": 3,
    "mover_baseline": 3,
}
_MONEYNESS_PRIORITY = {"ITM1": 0, "ATM": 1}


@dataclass(frozen=True)
class ClosestRejectedV2Config:
    """Pre-registered V2 fallback and reporting parameters."""

    probability_threshold: float = 0.50
    proxy_expected_cost_r: float = 0.075
    rr_schedule: str = "adaptive_55_65_75"
    minimum_required_daily_trades: int = 3
    bootstrap_samples: int = 2_000
    bootstrap_seed: int = 173

    def __post_init__(self) -> None:
        if not 0.0 <= self.probability_threshold <= 1.0:
            raise ValueError("probability_threshold must be in [0, 1]")
        if (
            not np.isfinite(self.proxy_expected_cost_r)
            or self.proxy_expected_cost_r < 0.0
        ):
            raise ValueError(
                "proxy_expected_cost_r must be finite and non-negative"
            )
        probability_rr_schedule(self.rr_schedule)
        if (
            isinstance(self.minimum_required_daily_trades, bool)
            or self.minimum_required_daily_trades < 1
        ):
            raise ValueError(
                "minimum_required_daily_trades must be positive"
            )
        if self.bootstrap_samples < 100:
            raise ValueError("bootstrap_samples must be at least 100")


@dataclass(frozen=True)
class ClosestRejectedV2Result:
    selection_audit: pd.DataFrame
    selected: pd.DataFrame
    portfolio: PortfolioReplayResult
    accepted: pd.DataFrame
    rejected: pd.DataFrame
    cadence_by_session: pd.DataFrame
    bootstrap_ci: pd.DataFrame
    cost_stress: pd.DataFrame
    breakdowns: Mapping[str, pd.DataFrame]
    summary: Mapping[str, Any]


def _required_columns() -> set[str]:
    required = {
        "evaluation_fold",
        "split_role",
        "date",
        "checkpoint",
        "option_candidate_id",
        "symbol",
        "decision_time",
        "entry_time",
        "setup",
        "moneyness_variant",
        "merge_status",
        "checkpoint_join_status",
        "score_status",
        "probability",
        "probability_lower",
        "direction_aligned",
        "forecast_stale_at_setup_entry",
        "checkpoint_score_expired_at_setup",
        "signal_complete_time_source_conflict",
        "label__policy_data_eligible",
        "label__data_has_entry_minute",
        "label__data_has_pre_entry_bar",
        "label__data_pre_entry_fresh",
        "label__data_entry_delay_ok",
        "label__liquidity_ok",
        "label__risk_ok",
        "label__risk_structure_stop_ok",
        "label__risk_lot_size_ok",
        "eligible_for_model_selection",
        "failure_reason",
        "risk_per_lot_rupees",
        "signal_complete_time",
        "label__feature_selection_rank",
        "label__feature_volume_ratio",
        "portfolio_accepted",
    }
    for target in (1, 2, 3, 4):
        required.update(
            f"label__target_{target}r_{suffix}"
            for suffix in _TARGET_SUFFIXES
        )
    return required


def _target_values(
    frame: pd.DataFrame,
    targets: pd.Series,
    suffix: str,
    *,
    kind: str = "numeric",
) -> pd.Series:
    if kind == "datetime":
        out = pd.Series(pd.NaT, index=frame.index, dtype="datetime64[ns]")
    elif kind == "bool":
        out = pd.Series(False, index=frame.index, dtype=bool)
    else:
        out = pd.Series(np.nan, index=frame.index, dtype=float)
    for target in (1, 2, 3, 4):
        mask = targets.eq(float(target))
        source = frame[f"label__target_{target}r_{suffix}"]
        if kind == "datetime":
            out.loc[mask] = pd.to_datetime(source.loc[mask], errors="coerce")
        elif kind == "bool":
            out.loc[mask] = source.loc[mask].fillna(False).astype(bool)
        else:
            out.loc[mask] = pd.to_numeric(source.loc[mask], errors="coerce")
    return out


def _hard_gate_reasons(frame: pd.DataFrame) -> pd.Series:
    reason = pd.Series("executable", index=frame.index, dtype=object)

    def reject(mask: pd.Series, value: str) -> None:
        reason.loc[reason.eq("executable") & mask.fillna(True)] = value

    reject(~frame["split_role"].eq("test"), "not_outer_test")
    reject(~frame["merge_status"].eq("both"), "exact_option_label_missing")
    reject(
        ~frame["checkpoint_join_status"].eq("matched"),
        "checkpoint_candidate_not_matched",
    )
    reject(~frame["score_status"].eq("scored"), "direction_model_unscored")
    reject(
        frame["forecast_stale_at_setup_entry"].fillna(True).astype(bool),
        "forecast_stale_at_setup_entry",
    )
    reject(
        frame["checkpoint_score_expired_at_setup"]
        .fillna(True)
        .astype(bool),
        "checkpoint_score_expired_at_setup",
    )
    reject(
        frame["signal_complete_time_source_conflict"]
        .fillna(True)
        .astype(bool),
        "signal_completion_provenance_conflict",
    )
    reject(
        ~frame["direction_aligned"].fillna(False).astype(bool),
        "direction_not_aligned",
    )
    setup = frame["setup"].fillna("").astype(str).str.lower()
    reject(~setup.isin(SETUP_GATES["all_aligned"]), "setup_not_forceable")
    entry_checks = (
        "label__policy_data_eligible",
        "label__data_has_entry_minute",
        "label__data_has_pre_entry_bar",
        "label__data_pre_entry_fresh",
        "label__data_entry_delay_ok",
        "label__liquidity_ok",
        "label__risk_ok",
        "label__risk_structure_stop_ok",
        "label__risk_lot_size_ok",
    )
    for column in entry_checks:
        reject(
            ~frame[column].fillna(False).astype(bool),
            "entry_gate_" + column.removeprefix("label__"),
        )
    return reason


def prepare_closest_rejected_candidates(
    rows: pd.DataFrame,
    *,
    config: ClosestRejectedV2Config | None = None,
) -> pd.DataFrame:
    """Build the causal V2 selection audit without ranking on outcomes."""

    config = config or ClosestRejectedV2Config()
    missing = _required_columns().difference(rows.columns)
    if missing:
        raise ValueError(f"V2 input lacks required columns: {sorted(missing)}")
    out = rows.copy()
    labelled_ids = out.loc[
        out["option_candidate_id"].notna(), "option_candidate_id"
    ].astype(str)
    if labelled_ids.duplicated().any():
        raise ValueError("option_candidate_id must be unique")

    out["date"] = pd.to_datetime(out["date"], errors="coerce").dt.normalize()
    out["decision_time"] = pd.to_datetime(
        out["decision_time"], errors="coerce"
    )
    out["entry_time"] = pd.to_datetime(out["entry_time"], errors="coerce")
    out["signal_complete_time"] = pd.to_datetime(
        out.get("signal_complete_time", out["entry_time"]), errors="coerce"
    )
    out["directional_probability_lower"] = pd.to_numeric(
        out["probability_lower"], errors="coerce"
    )
    out["directional_probability_point"] = pd.to_numeric(
        out["probability"], errors="coerce"
    )
    out["risk_rupees"] = pd.to_numeric(
        out["risk_per_lot_rupees"], errors="coerce"
    )
    out["hard_gate_reason"] = _hard_gate_reasons(out)

    p = out["directional_probability_lower"]
    invalid_probability = ~p.between(0.0, 1.0)
    out.loc[
        out["hard_gate_reason"].eq("executable") & invalid_probability,
        "hard_gate_reason",
    ] = "directional_probability_invalid"
    invalid_causal_fields = (
        out["date"].isna()
        | out["checkpoint"].isna()
        | out["symbol"].isna()
        | out["decision_time"].isna()
        | out["entry_time"].isna()
        | ~np.isfinite(out["risk_rupees"])
        | out["risk_rupees"].le(0.0)
    )
    out.loc[
        out["hard_gate_reason"].eq("executable") & invalid_causal_fields,
        "hard_gate_reason",
    ] = "causal_entry_or_risk_invalid"

    schedule = probability_rr_schedule(config.rr_schedule)
    out["target_r"] = schedule.targets_for(p)
    out["target_resolved"] = _target_values(
        out, out["target_r"], "resolved", kind="bool"
    )
    out["target_exit_time"] = _target_values(
        out, out["target_r"], "exit_time", kind="datetime"
    )
    out["counterfactual_base_net_r"] = _target_values(
        out, out["target_r"], "base_net_r"
    )
    out["counterfactual_1p5x_net_r"] = _target_values(
        out, out["target_r"], "net_1p5x_r"
    )
    out["counterfactual_2x_net_r"] = _target_values(
        out, out["target_r"], "net_2x_r"
    )
    out["counterfactual_tick_stress_net_r"] = _target_values(
        out, out["target_r"], "tick_stress_net_r"
    )
    counterfactual_available = (
        out["eligible_for_model_selection"].fillna(False).astype(bool)
        & out["target_resolved"]
        & out["target_exit_time"].notna()
        & out["entry_time"].notna()
        & out["target_exit_time"].gt(out["entry_time"])
        & np.isfinite(out["counterfactual_base_net_r"])
        & np.isfinite(out["counterfactual_1p5x_net_r"])
        & np.isfinite(out["counterfactual_2x_net_r"])
        & np.isfinite(out["counterfactual_tick_stress_net_r"])
    )
    out["counterfactual_available"] = counterfactual_available
    invalid_outcome_path = (
        ~out["target_resolved"]
        | out["target_exit_time"].isna()
        | out["entry_time"].isna()
        | out["target_exit_time"].le(out["entry_time"])
        | ~np.isfinite(out["counterfactual_base_net_r"])
        | ~np.isfinite(out["counterfactual_1p5x_net_r"])
        | ~np.isfinite(out["counterfactual_2x_net_r"])
        | ~np.isfinite(out["counterfactual_tick_stress_net_r"])
    )
    out["counterfactual_reason"] = np.where(
        counterfactual_available,
        "counterfactual_available",
        np.where(
            ~out["eligible_for_model_selection"].fillna(False).astype(bool),
            "option_label_"
            + out["failure_reason"]
            .fillna("unknown")
            .astype(str)
            .str.lower()
            .str.replace(r"[^a-z0-9]+", "_", regex=True)
            .str.strip("_"),
            np.where(
                invalid_outcome_path,
                "resolved_option_path_invalid",
                "counterfactual_unavailable",
            ),
        ),
    )
    out["hard_executable"] = out["hard_gate_reason"].eq("executable")

    out["probability_shortfall"] = np.maximum(
        0.0, float(config.probability_threshold) - p
    )
    out["normalized_probability_shortfall"] = (
        out["probability_shortfall"]
        / max(float(config.probability_threshold), 1e-12)
    )
    out["proxy_ev_r"] = (
        p * out["target_r"]
        - (1.0 - p)
        - float(config.proxy_expected_cost_r)
    )
    out["proxy_ev_shortfall"] = np.maximum(0.0, -out["proxy_ev_r"])
    out["closest_rejection_distance"] = (
        out["normalized_probability_shortfall"]
        + out["proxy_ev_shortfall"]
    )
    out["original_selection_rank"] = pd.to_numeric(
        out.get("label__feature_selection_rank", np.nan), errors="coerce"
    ).fillna(np.inf)
    out["causal_volume_ratio"] = pd.to_numeric(
        out.get("label__feature_volume_ratio", np.nan), errors="coerce"
    ).fillna(-np.inf)
    setup = out["setup"].fillna("").astype(str).str.lower()
    out["setup_preference"] = setup.map(_SETUP_PRIORITY).fillna(99).astype(int)
    moneyness = out["moneyness_variant"].fillna("").astype(str).str.upper()
    out["moneyness_preference"] = (
        moneyness.map(_MONEYNESS_PRIORITY).fillna(99).astype(int)
    )
    out["v1_checkpoint_has_accepted_trade"] = (
        out["portfolio_accepted"]
        .fillna(False)
        .astype(bool)
        .groupby([out["evaluation_fold"], out["date"], out["checkpoint"]])
        .transform("any")
    )
    out["fallback_pool_eligible"] = (
        out["hard_executable"] & ~out["v1_checkpoint_has_accepted_trade"]
    )

    group_columns = ["evaluation_fold", "date", "checkpoint"]
    pool = out[out["fallback_pool_eligible"]].copy()
    pool = pool.sort_values(
        [
            *group_columns,
            "normalized_probability_shortfall",
            "proxy_ev_shortfall",
            "directional_probability_lower",
            "directional_probability_point",
            "original_selection_rank",
            "setup_preference",
            "causal_volume_ratio",
            "signal_complete_time",
            "moneyness_preference",
            "option_candidate_id",
        ],
        ascending=[
            True,
            True,
            True,
            True,
            True,
            False,
            False,
            True,
            True,
            False,
            True,
            True,
            True,
        ],
        kind="mergesort",
    )
    pool["fallback_rank"] = pool.groupby(group_columns).cumcount() + 1
    rank_map = pool.set_index("option_candidate_id")["fallback_rank"]
    out["fallback_rank"] = out["option_candidate_id"].map(rank_map)
    out["fallback_selected"] = out["fallback_rank"].eq(1)
    return out


def _portfolio_candidates(
    selected: pd.DataFrame,
    *,
    horizon_label: str,
) -> pd.DataFrame:
    candidate_id = (
        "v2|"
        + str(horizon_label)
        + "|"
        + selected["evaluation_fold"].astype("Int64").astype(str)
        + "|"
        + selected["option_candidate_id"].astype(str)
    )
    return pd.DataFrame(
        {
            "candidate_id": candidate_id,
            "source_option_candidate_id": selected[
                "option_candidate_id"
            ].astype(str),
            "symbol": selected["symbol"].astype(str),
            "decision_time": selected["decision_time"],
            "entry_time": selected["entry_time"],
            "exit_time": selected["target_exit_time"],
            "net_r": selected["counterfactual_base_net_r"],
            # PortfolioReplay requires these causal priority names. In V2 they
            # are explicitly directional/proxy values, never option-calibrated.
            "calibrated_probability": selected[
                "directional_probability_lower"
            ],
            "calibrated_ev_r": selected["proxy_ev_r"],
            "selection_rank": selected["fallback_rank"],
            "risk_rupees": selected["risk_rupees"],
            "base_transaction_cost_rupees": 0.0,
            "base_slippage_rupees": 0.0,
            "evaluation_fold": selected["evaluation_fold"].to_numpy(),
            "date": selected["date"].to_numpy(),
            "checkpoint": selected["checkpoint"].to_numpy(),
            "setup": selected["setup"].to_numpy(),
            "moneyness_variant": selected["moneyness_variant"].to_numpy(),
            "target_r": selected["target_r"].to_numpy(),
            "closest_rejection_distance": selected[
                "closest_rejection_distance"
            ].to_numpy(),
            "directional_probability_point": selected[
                "directional_probability_point"
            ].to_numpy(),
            "probability_source": "directional_probability_lower",
            "counterfactual_base_net_r": selected[
                "counterfactual_base_net_r"
            ].to_numpy(),
            "counterfactual_1p5x_net_r": selected[
                "counterfactual_1p5x_net_r"
            ].to_numpy(),
            "counterfactual_2x_net_r": selected[
                "counterfactual_2x_net_r"
            ].to_numpy(),
            "counterfactual_tick_stress_net_r": selected[
                "counterfactual_tick_stress_net_r"
            ].to_numpy(),
        }
    )


def _cost_stress(accepted: pd.DataFrame) -> pd.DataFrame:
    scenarios = {
        "base": "counterfactual_base_net_r",
        "cost_1p5x": "counterfactual_1p5x_net_r",
        "cost_2x": "counterfactual_2x_net_r",
        "tick_stress": "counterfactual_tick_stress_net_r",
    }
    records: list[dict[str, Any]] = []
    for scenario, column in scenarios.items():
        values = pd.to_numeric(accepted.get(column), errors="coerce")
        risk = pd.to_numeric(accepted.get("risk_rupees"), errors="coerce")
        valid = values.notna() & risk.notna()
        pnl = values.loc[valid] * risk.loc[valid]
        records.append(
            {
                "scenario": scenario,
                "trades": int(valid.sum()),
                "total_net_r": float(values.loc[valid].sum()),
                "mean_net_r": (
                    float(values.loc[valid].mean()) if valid.any() else np.nan
                ),
                "total_net_pnl_rupees": float(pnl.sum()),
                "win_rate": (
                    float(values.loc[valid].gt(0.0).mean())
                    if valid.any()
                    else np.nan
                ),
            }
        )
    return pd.DataFrame(records)


def _breakdown(accepted: pd.DataFrame, column: str) -> pd.DataFrame:
    columns = [
        column,
        "trades",
        "total_net_r",
        "mean_net_r",
        "total_net_pnl_rupees",
        "win_rate",
    ]
    if accepted.empty:
        return pd.DataFrame(columns=columns)
    rows: list[dict[str, Any]] = []
    for value, group in accepted.groupby(column, dropna=False, sort=True):
        r = pd.to_numeric(group["stressed_net_r"], errors="coerce")
        pnl = pd.to_numeric(
            group["stressed_net_pnl_rupees"], errors="coerce"
        )
        rows.append(
            {
                column: value,
                "trades": int(len(group)),
                "total_net_r": float(r.sum()),
                "mean_net_r": float(r.mean()),
                "total_net_pnl_rupees": float(pnl.sum()),
                "win_rate": float(r.gt(0.0).mean()),
            }
        )
    return pd.DataFrame(rows, columns=columns)


def _session_block_bootstrap_ci(
    accepted: pd.DataFrame,
    *,
    all_sessions: Sequence[object],
    samples: int,
    seed: int,
    confidence: float = 0.95,
) -> pd.DataFrame:
    """Vectorized equivalent of the V1 whole-session bootstrap."""

    metrics = (
        "mean_session_net_r",
        "mean_session_pnl_rupees",
        "mean_trade_net_r",
        "win_rate",
    )
    columns = [
        "metric",
        "estimate",
        "ci_low",
        "ci_high",
        "confidence",
        "bootstrap_samples",
        "sessions",
        "trades",
        "status",
    ]
    sessions = pd.DatetimeIndex(pd.to_datetime(list(all_sessions))).normalize().unique()
    sessions = sessions.sort_values()
    session_index = pd.Index(sessions)
    work = accepted.copy()
    if not work.empty:
        work["__session"] = pd.to_datetime(work["entry_time"]).dt.normalize()
        unknown = pd.Index(work["__session"].dropna().unique()).difference(session_index)
        if len(unknown):
            sessions = pd.DatetimeIndex(sorted(set(sessions) | set(unknown)))
            session_index = pd.Index(sessions)
    n_sessions = len(sessions)
    if work.empty:
        estimates = {
            "mean_session_net_r": 0.0 if n_sessions else np.nan,
            "mean_session_pnl_rupees": 0.0 if n_sessions else np.nan,
            "mean_trade_net_r": np.nan,
            "win_rate": np.nan,
        }
        return pd.DataFrame(
            [
                {
                    "metric": metric,
                    "estimate": estimates[metric],
                    "ci_low": estimates[metric],
                    "ci_high": estimates[metric],
                    "confidence": confidence,
                    "bootstrap_samples": 0,
                    "sessions": n_sessions,
                    "trades": 0,
                    "status": "no_trades",
                }
                for metric in metrics
            ],
            columns=columns,
        )

    grouped = work.groupby("__session").agg(
        session_r=("stressed_net_r", "sum"),
        session_pnl=("stressed_net_pnl_rupees", "sum"),
        trade_count=("stressed_net_r", "size"),
        win_count=("stressed_net_r", lambda values: values.gt(0.0).sum()),
    )
    aggregate = grouped.reindex(session_index, fill_value=0.0).astype(float)
    values = aggregate.to_numpy(dtype=float)
    estimates = {
        "mean_session_net_r": float(values[:, 0].mean()),
        "mean_session_pnl_rupees": float(values[:, 1].mean()),
        "mean_trade_net_r": float(values[:, 0].sum() / values[:, 2].sum()),
        "win_rate": float(values[:, 3].sum() / values[:, 2].sum()),
    }
    if n_sessions < 2:
        return pd.DataFrame(
            [
                {
                    "metric": metric,
                    "estimate": estimates[metric],
                    "ci_low": np.nan,
                    "ci_high": np.nan,
                    "confidence": confidence,
                    "bootstrap_samples": 0,
                    "sessions": n_sessions,
                    "trades": len(work),
                    "status": "insufficient_sessions",
                }
                for metric in metrics
            ],
            columns=columns,
        )

    rng = np.random.default_rng(seed)
    positions = rng.integers(0, n_sessions, size=(samples, n_sessions))
    sampled = values[positions]
    trade_counts = sampled[:, :, 2].sum(axis=1)
    distributions = {
        "mean_session_net_r": sampled[:, :, 0].mean(axis=1),
        "mean_session_pnl_rupees": sampled[:, :, 1].mean(axis=1),
        "mean_trade_net_r": np.divide(
            sampled[:, :, 0].sum(axis=1),
            trade_counts,
            out=np.full(samples, np.nan),
            where=trade_counts > 0,
        ),
        "win_rate": np.divide(
            sampled[:, :, 3].sum(axis=1),
            trade_counts,
            out=np.full(samples, np.nan),
            where=trade_counts > 0,
        ),
    }
    alpha = (1.0 - confidence) / 2.0
    return pd.DataFrame(
        [
            {
                "metric": metric,
                "estimate": estimates[metric],
                "ci_low": float(np.nanquantile(distributions[metric], alpha)),
                "ci_high": float(np.nanquantile(distributions[metric], 1.0 - alpha)),
                "confidence": confidence,
                "bootstrap_samples": samples,
                "sessions": n_sessions,
                "trades": len(work),
                "status": "ok",
            }
            for metric in metrics
        ],
        columns=columns,
    )


def run_closest_rejected_v2(
    rows: pd.DataFrame,
    *,
    horizon_label: str,
    config: ClosestRejectedV2Config | None = None,
    portfolio_config: PortfolioReplayConfig | None = None,
) -> ClosestRejectedV2Result:
    """Select and replay one closest executable rejection per checkpoint."""

    config = config or ClosestRejectedV2Config()
    portfolio_config = portfolio_config or PortfolioReplayConfig()
    audit = prepare_closest_rejected_candidates(rows, config=config)
    selected = audit[audit["fallback_selected"]].copy()
    measurable_selected = selected[
        selected["counterfactual_available"]
    ].copy()
    replay_rows = _portfolio_candidates(
        measurable_selected, horizon_label=horizon_label
    )
    portfolio = replay_candidate_portfolio(
        replay_rows, config=portfolio_config
    )
    decisions = portfolio.decisions.copy()
    accepted = portfolio.accepted.copy()
    rejected = portfolio.rejected.copy()

    all_sessions = pd.DatetimeIndex(
        pd.to_datetime(audit["date"], errors="coerce").dropna().unique()
    ).sort_values()
    accepted_counts = (
        accepted.assign(
            __date=pd.to_datetime(accepted["entry_time"]).dt.normalize()
        )
        .groupby("__date")
        .size()
        if not accepted.empty
        else pd.Series(dtype=int)
    )
    cadence = pd.DataFrame({"date": all_sessions})
    cadence["accepted_trades"] = (
        cadence["date"].map(accepted_counts).fillna(0).astype(int)
    )
    cadence["minimum_required_trades"] = int(
        config.minimum_required_daily_trades
    )
    cadence["cadence_met"] = cadence["accepted_trades"].ge(
        config.minimum_required_daily_trades
    )
    bootstrap = _session_block_bootstrap_ci(
        accepted,
        all_sessions=all_sessions,
        samples=config.bootstrap_samples,
        seed=config.bootstrap_seed,
    )
    cost_stress = _cost_stress(accepted)
    breakdowns = {
        column: _breakdown(accepted, column)
        for column in (
            "checkpoint",
            "setup",
            "moneyness_variant",
            "target_r",
            "evaluation_fold",
        )
    }
    group_columns = ["evaluation_fold", "date", "checkpoint"]
    all_groups = audit[group_columns].drop_duplicates()
    executable_groups = audit.loc[
        audit["hard_executable"], group_columns
    ].drop_duplicates()
    blocked_by_v1 = audit.loc[
        audit["v1_checkpoint_has_accepted_trade"], group_columns
    ].drop_duplicates()
    hard_reasons = (
        audit.groupby("hard_gate_reason", dropna=False)
        .size()
        .sort_values(ascending=False)
        .to_dict()
    )
    base_stress = cost_stress.set_index("scenario")
    bootstrap_session = bootstrap.set_index("metric")
    base_total_pnl = (
        float(base_stress.at["base", "total_net_pnl_rupees"])
        if "base" in base_stress.index
        else np.nan
    )
    tick_total_pnl = (
        float(base_stress.at["tick_stress", "total_net_pnl_rupees"])
        if "tick_stress" in base_stress.index
        else np.nan
    )
    ci_low = (
        float(bootstrap_session.at["mean_session_net_r", "ci_low"])
        if "mean_session_net_r" in bootstrap_session.index
        else np.nan
    )
    summary: dict[str, Any] = {
        "status": "historical_research_only",
        "experiment_version": V2_VERSION,
        "horizon_label": str(horizon_label),
        "parent_v1_commit": PARENT_V1_COMMIT,
        "parent_freeze_id": PARENT_FREEZE_ID,
        "selection_spec": "docs/V2_CLOSEST_REJECTED_SPEC.md",
        "input_rows": int(len(audit)),
        "sessions": int(len(all_sessions)),
        "checkpoint_groups": int(len(all_groups)),
        "checkpoint_groups_with_executable_candidate": int(
            len(executable_groups)
        ),
        "checkpoint_groups_blocked_by_existing_v1_trade": int(
            len(blocked_by_v1)
        ),
        "hard_executable_rows": int(audit["hard_executable"].sum()),
        "fallback_signals": int(len(selected)),
        "fallback_signals_with_counterfactual": int(
            len(measurable_selected)
        ),
        "fallback_signal_counterfactual_coverage": (
            float(len(measurable_selected) / len(selected))
            if len(selected)
            else np.nan
        ),
        "portfolio": dict(portfolio.summary),
        "cost_stress": cost_stress.to_dict(orient="records"),
        "bootstrap_mean_session_net_r_ci_low": ci_low,
        "sessions_meeting_three_trade_cadence": int(
            cadence["cadence_met"].sum()
        ),
        "three_trade_cadence_coverage": (
            float(cadence["cadence_met"].mean()) if len(cadence) else np.nan
        ),
        "zero_trade_sessions": int(cadence["accepted_trades"].eq(0).sum()),
        "hard_gate_reason_counts": {
            str(key): int(value) for key, value in hard_reasons.items()
        },
        "base_total_net_pnl_rupees": base_total_pnl,
        "tick_stress_total_net_pnl_rupees": tick_total_pnl,
        "exploratory_positive_result": bool(
            np.isfinite(base_total_pnl)
            and base_total_pnl > 0.0
            and np.isfinite(tick_total_pnl)
            and tick_total_pnl > 0.0
            and np.isfinite(ci_low)
            and ci_low > 0.0
        ),
        "promotion_verdict": (
            "REJECT_REQUIRES_UNTOUCHED_CONFIRMATION"
            if bool(
                np.isfinite(base_total_pnl)
                and base_total_pnl > 0.0
                and np.isfinite(tick_total_pnl)
                and tick_total_pnl > 0.0
                and np.isfinite(ci_low)
                and ci_low > 0.0
            )
            else "REJECT"
        ),
        "profitability_claim": "not_confirmed",
        "directional_probability_used_as_option_hit_probability": False,
        "future_outcome_used_for_selection": False,
        "live_trading_authorized": False,
        "order_endpoints_authorized": False,
        "live_or_broker_api_used": False,
    }
    return ClosestRejectedV2Result(
        selection_audit=audit,
        selected=selected,
        portfolio=portfolio,
        accepted=accepted,
        rejected=rejected,
        cadence_by_session=cadence,
        bootstrap_ci=bootstrap,
        cost_stress=cost_stress,
        breakdowns=breakdowns,
        summary=summary,
    )


def compact_selection_audit(frame: pd.DataFrame) -> pd.DataFrame:
    """Return the bounded, human-auditable V2 selection surface."""

    columns = [
        "evaluation_fold",
        "date",
        "checkpoint",
        "option_candidate_id",
        "symbol",
        "setup",
        "moneyness_variant",
        "decision_time",
        "signal_complete_time",
        "entry_time",
        "hard_gate_reason",
        "hard_executable",
        "v1_checkpoint_has_accepted_trade",
        "directional_probability_lower",
        "directional_probability_point",
        "target_r",
        "proxy_ev_r",
        "probability_shortfall",
        "proxy_ev_shortfall",
        "closest_rejection_distance",
        "original_selection_rank",
        "setup_preference",
        "causal_volume_ratio",
        "moneyness_preference",
        "fallback_pool_eligible",
        "fallback_rank",
        "fallback_selected",
        "counterfactual_available",
        "counterfactual_reason",
        "target_exit_time",
        "risk_rupees",
        "counterfactual_base_net_r",
        "counterfactual_1p5x_net_r",
        "counterfactual_2x_net_r",
        "counterfactual_tick_stress_net_r",
    ]
    return frame[[column for column in columns if column in frame]].copy()
