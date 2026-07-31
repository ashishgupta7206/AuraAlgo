"""Nested historical integration of mover predictions and option labels.

This module is intentionally offline.  It joins previously generated,
out-of-sample directional probabilities to selection-neutral fixed-strike
option counterfactuals, chooses a complete policy on validation rows, freezes
that policy on outer-test rows, and finally applies portfolio capacity.

Future option outcomes never rank candidates.  They are consulted only after a
causal policy signal has been formed.  An unavailable counterfactual remains an
explicit unresolved signal; it is not silently dropped or replaced with the
next-ranked stock.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import hashlib
import itertools
import json
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, norm, skew
from sklearn.isotonic import IsotonicRegression

from .portfolio_replay import (
    PortfolioReplayConfig,
    PortfolioReplayResult,
    replay_candidate_portfolio,
)


COST_SCENARIO_COLUMNS = {
    "base": "base_net_r",
    "1p5x": "net_1p5x_r",
    "2x": "net_2x_r",
    "tick_stress": "tick_stress_net_r",
}

CHECKPOINT_SCORE_TTL_MINUTES = 60

CAPACITY_REASONS = {
    "daily_trade_cap",
    "daily_risk_cap",
    "per_symbol_position_cap",
    "simultaneous_position_cap",
}


@dataclass(frozen=True)
class ProbabilityRRSchedule:
    """Predeclared monotone probability bands mapped to target R.

    Every tuple is ``(exclusive_upper_probability, target_r)`` except the last
    upper bound, 1.0, which is inclusive.  Targets must be non-increasing as
    probability rises: weak qualified probabilities therefore never receive a
    smaller reward target than stronger probabilities.
    """

    name: str
    bands: tuple[tuple[float, int], ...]

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("RR schedule name cannot be empty")
        if len(self.bands) < 2:
            raise ValueError("RR schedule must have at least two bands")
        bounds = [float(bound) for bound, _ in self.bands]
        targets = [int(target) for _, target in self.bands]
        if any(not np.isfinite(bound) or not 0 < bound <= 1 for bound in bounds):
            raise ValueError("RR probability bounds must be finite in (0, 1]")
        if any(left >= right for left, right in zip(bounds, bounds[1:])):
            raise ValueError("RR probability bounds must be strictly increasing")
        if bounds[-1] != 1.0:
            raise ValueError("last RR probability bound must equal 1.0")
        if any(target not in (1, 2, 3, 4) for target in targets):
            raise ValueError("RR targets must be one of 1, 2, 3, 4")
        if any(left < right for left, right in zip(targets, targets[1:])):
            raise ValueError(
                "RR targets must be monotonically non-increasing with probability"
            )
        if len(set(targets)) < 2:
            raise ValueError("RR schedule must vary target R across probability")

    @property
    def targets(self) -> tuple[int, ...]:
        return tuple(sorted({target for _, target in self.bands}))

    def targets_for(self, probability: pd.Series) -> pd.Series:
        values = pd.to_numeric(probability, errors="coerce").to_numpy(dtype=float)
        result = np.full(len(values), np.nan, dtype=float)
        lower = 0.0
        for number, (upper, target) in enumerate(self.bands):
            if number == len(self.bands) - 1:
                mask = (values >= lower) & (values <= float(upper))
            else:
                mask = (values >= lower) & (values < float(upper))
            result[mask] = int(target)
            lower = float(upper)
        return pd.Series(result, index=probability.index, dtype=float)

    def target_for(self, probability: float) -> int:
        output = self.targets_for(pd.Series([probability])).iloc[0]
        if not np.isfinite(output):
            raise ValueError("probability must be finite in [0, 1]")
        return int(output)


# Small, auditable family.  These are hypotheses counted in the trial
# inventory, not values learned from the outer test.
RR_SCHEDULES: dict[str, ProbabilityRRSchedule] = {
    "adaptive_55_65_75": ProbabilityRRSchedule(
        "adaptive_55_65_75",
        ((0.55, 4), (0.65, 3), (0.75, 2), (1.0, 1)),
    ),
    "adaptive_60_70_80": ProbabilityRRSchedule(
        "adaptive_60_70_80",
        ((0.60, 4), (0.70, 3), (0.80, 2), (1.0, 1)),
    ),
    "compressed_55_70": ProbabilityRRSchedule(
        "compressed_55_70",
        ((0.55, 3), (0.70, 2), (1.0, 1)),
    ),
}

SETUP_GATES: dict[str, frozenset[str]] = {
    "all_aligned": frozenset(
        {
            "higher_low",
            "lower_high",
            "opening_retest",
            "opening_drive",
            "vwap_continuation",
            "vwap_reclaim",
            "vwap_reject",
            "direct_mover_continuation",
            "mover_baseline",
        }
    ),
    "pullback_structure": frozenset({"higher_low", "lower_high"}),
    "opening": frozenset({"opening_retest", "opening_drive"}),
    "vwap": frozenset(
        {"vwap_continuation", "vwap_reclaim", "vwap_reject"}
    ),
    "direct_mover_continuation": frozenset(
        {"direct_mover_continuation", "mover_baseline"}
    ),
}


def probability_rr_schedule(name: str) -> ProbabilityRRSchedule:
    try:
        return RR_SCHEDULES[str(name)]
    except KeyError as exc:
        raise ValueError(
            f"unknown RR schedule {name!r}; expected {sorted(RR_SCHEDULES)}"
        ) from exc


@dataclass(frozen=True)
class MoverReplayPolicy:
    """One fully specified validation candidate."""

    probability_threshold: float
    top_k: int
    minimum_ev_r: float
    expected_cost_r: float
    rr_schedule: str = "adaptive_55_65_75"
    setup_gate: str = "all_aligned"
    cost_scenario: str = "base"
    probability_column: str = "probability_lower"
    moneyness_variant: str = "ATM"

    def __post_init__(self) -> None:
        if not 0 <= self.probability_threshold <= 1:
            raise ValueError("probability_threshold must be in [0, 1]")
        if isinstance(self.top_k, bool) or self.top_k < 1:
            raise ValueError("top_k must be a positive integer")
        if not np.isfinite(self.minimum_ev_r):
            raise ValueError("minimum_ev_r must be finite")
        if not np.isfinite(self.expected_cost_r) or self.expected_cost_r < 0:
            raise ValueError("expected_cost_r must be finite and non-negative")
        probability_rr_schedule(self.rr_schedule)
        if self.setup_gate not in SETUP_GATES:
            raise ValueError(
                f"unknown setup_gate {self.setup_gate!r}; "
                f"expected {sorted(SETUP_GATES)}"
            )
        if self.cost_scenario not in COST_SCENARIO_COLUMNS:
            raise ValueError(
                f"unsupported cost_scenario {self.cost_scenario!r}"
            )
        if not self.probability_column:
            raise ValueError("probability_column cannot be empty")
        if str(self.moneyness_variant).upper() not in {"ATM", "ITM1"}:
            raise ValueError("moneyness_variant must be ATM or ITM1")

    @property
    def policy_id(self) -> str:
        payload = {
            "cost": self.cost_scenario,
            "ev_cost_r": float(self.expected_cost_r),
            "min_ev_r": float(self.minimum_ev_r),
            "p_column": self.probability_column,
            "p_threshold": float(self.probability_threshold),
            "rr_schedule": self.rr_schedule,
            "setup_gate": self.setup_gate,
            "top_k": int(self.top_k),
            "moneyness_variant": str(self.moneyness_variant).upper(),
        }
        digest = hashlib.sha256(
            json.dumps(payload, sort_keys=True).encode("utf-8")
        ).hexdigest()[:12]
        return f"mover_policy_{digest}"


@dataclass(frozen=True)
class PolicySearchConfig:
    """Validation-only selection rules."""

    minimum_validation_trades: int = 1
    minimum_validation_sessions: int = 1
    minimum_counterfactual_coverage: float = 0.95
    minimum_mean_session_net_r: float = 0.0
    allow_abstain: bool = True
    target_calibration_fraction: float = 0.5
    minimum_target_calibration_rows: int = 50
    minimum_target_calibration_sessions: int = 10
    minimum_target_class_count: int = 5
    minimum_policy_selection_sessions: int = 10
    target_calibration_shrinkage: float = 25.0

    def __post_init__(self) -> None:
        if self.minimum_validation_trades < 1:
            raise ValueError("minimum_validation_trades must be positive")
        if self.minimum_validation_sessions < 1:
            raise ValueError("minimum_validation_sessions must be positive")
        if not 0 < self.minimum_counterfactual_coverage <= 1:
            raise ValueError(
                "minimum_counterfactual_coverage must be in (0, 1]"
            )
        if not np.isfinite(self.minimum_mean_session_net_r):
            raise ValueError("minimum_mean_session_net_r must be finite")
        if not 0 < self.target_calibration_fraction < 1:
            raise ValueError("target_calibration_fraction must be in (0, 1)")
        if self.minimum_target_calibration_rows < 1:
            raise ValueError("minimum_target_calibration_rows must be positive")
        if self.minimum_target_calibration_sessions < 1:
            raise ValueError(
                "minimum_target_calibration_sessions must be positive"
            )
        if self.minimum_target_class_count < 1:
            raise ValueError("minimum_target_class_count must be positive")
        if self.minimum_policy_selection_sessions < 1:
            raise ValueError(
                "minimum_policy_selection_sessions must be positive"
            )
        if (
            not np.isfinite(self.target_calibration_shrinkage)
            or self.target_calibration_shrinkage < 0
        ):
            raise ValueError(
                "target_calibration_shrinkage must be finite and non-negative"
            )


@dataclass(frozen=True)
class PromotionGateConfig:
    """Frozen historical-to-shadow promotion thresholds.

    Passing these gates can promote only to a no-order shadow evaluation.  It
    never authorises live trading or an order endpoint.
    """

    minimum_signal_counterfactual_coverage: float = 0.95
    minimum_bootstrap_mean_session_net_r_ci_low: float = 0.0
    minimum_deflated_sharpe_probability: float = 0.95
    maximum_drawdown_pct: float = 10.0
    minimum_outer_test_trades: int = 100
    minimum_outer_test_traded_sessions: int = 30
    minimum_outer_test_sessions: int = 30
    minimum_cadence_session_coverage: float = 1.0
    minimum_selected_fold_fraction: float = 1.0

    def __post_init__(self) -> None:
        for name in (
            "minimum_signal_counterfactual_coverage",
            "minimum_deflated_sharpe_probability",
            "minimum_cadence_session_coverage",
            "minimum_selected_fold_fraction",
        ):
            value = float(getattr(self, name))
            if not 0 < value <= 1:
                raise ValueError(f"{name} must be in (0, 1]")
        if self.minimum_bootstrap_mean_session_net_r_ci_low < 0:
            raise ValueError(
                "minimum bootstrap CI lower bound must be non-negative"
            )
        if self.maximum_drawdown_pct <= 0:
            raise ValueError("maximum_drawdown_pct must be positive")
        for name in (
            "minimum_outer_test_trades",
            "minimum_outer_test_traded_sessions",
            "minimum_outer_test_sessions",
        ):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")


DEFAULT_PROMOTION_GATE_CONFIG = PromotionGateConfig()


@dataclass(frozen=True)
class MonotoneOptionHitCalibrator:
    """Frozen one-dimensional isotonic map with base-rate shrinkage."""

    x_thresholds: tuple[float, ...]
    y_thresholds: tuple[float, ...]
    base_rate: float
    isotonic_weight: float

    def predict(self, values: pd.Series) -> pd.Series:
        numeric = pd.to_numeric(values, errors="coerce")
        output = pd.Series(np.nan, index=values.index, dtype=float)
        valid = numeric.between(0.0, 1.0)
        if not bool(valid.any()):
            return output
        x = numeric.loc[valid].to_numpy(dtype=float)
        isotonic = np.interp(
            x,
            np.asarray(self.x_thresholds, dtype=float),
            np.asarray(self.y_thresholds, dtype=float),
        )
        probability = (
            float(self.isotonic_weight) * isotonic
            + (1.0 - float(self.isotonic_weight)) * float(self.base_rate)
        )
        output.loc[valid] = np.clip(probability, 0.0, 1.0)
        return output


@dataclass(frozen=True)
class OptionHitCalibrationBank:
    """Frozen calibrators keyed by directional score, setup gate, and target."""

    models: dict[tuple[str, str, str, int], MonotoneOptionHitCalibrator]
    sources: dict[tuple[str, str, str, int], str]

    def apply(
        self,
        rows: pd.DataFrame,
        *,
        probability_column: str,
        setup_gate: str,
        moneyness_variant: str,
    ) -> pd.DataFrame:
        out = rows.copy()
        directional = pd.to_numeric(
            out.get(
                probability_column,
                pd.Series(np.nan, index=out.index),
            ),
            errors="coerce",
        )
        available = pd.Series(True, index=out.index, dtype=bool)
        for target in (1, 2, 3, 4):
            key = (
                probability_column,
                setup_gate,
                str(moneyness_variant).upper(),
                target,
            )
            model = self.models.get(key)
            output_column = f"option_p_hit_{target}r"
            source_column = f"option_p_hit_{target}r_source"
            if model is None:
                out[output_column] = np.nan
                out[source_column] = "unavailable"
                available[:] = False
            else:
                out[output_column] = model.predict(directional)
                out[source_column] = self.sources.get(key, "unknown")
                available &= out[output_column].notna()
        out["option_hit_calibration_available_all_targets"] = available
        return out


@dataclass(frozen=True)
class HistoricalMoverReplayResult:
    merged: pd.DataFrame
    policy_leaderboard: pd.DataFrame
    fold_policies: pd.DataFrame
    test_diagnostics: pd.DataFrame
    test_selected: pd.DataFrame
    test_accepted: pd.DataFrame
    test_rejected: pd.DataFrame
    setup_counterfactuals: pd.DataFrame
    all_candidate_selection_attribution: pd.DataFrame
    portfolio: PortfolioReplayResult
    stage_diagnostics: pd.DataFrame
    reason_diagnostics: pd.DataFrame
    breakdowns: dict[str, pd.DataFrame]
    bootstrap_ci: pd.DataFrame
    cost_stress_diagnostics: pd.DataFrame
    validation_partition_audit: pd.DataFrame
    option_hit_calibration_audit: pd.DataFrame
    option_hit_calibration_evaluation: pd.DataFrame
    trade_cadence_by_session: pd.DataFrame
    promotion_gates: pd.DataFrame
    global_trial_inventory: dict[str, Any]
    search_adjusted_sharpe: dict[str, Any]
    summary: dict[str, Any]


def make_policy_grid(
    *,
    probability_thresholds: Sequence[float],
    top_ks: Sequence[int],
    minimum_evs: Sequence[float],
    expected_cost_rs: Sequence[float],
    rr_schedules: Sequence[str],
    setup_gates: Sequence[str],
    cost_scenarios: Sequence[str],
    probability_columns: Sequence[str] = ("probability_lower",),
    moneyness_variants: Sequence[str] = ("ATM",),
) -> tuple[MoverReplayPolicy, ...]:
    """Create a deterministic, duplicate-free predeclared policy grid."""

    policies = {
        policy.policy_id: policy
        for values in itertools.product(
            probability_thresholds,
            top_ks,
            minimum_evs,
            expected_cost_rs,
            rr_schedules,
            setup_gates,
            cost_scenarios,
            probability_columns,
            moneyness_variants,
        )
        for policy in (
            MoverReplayPolicy(
                probability_threshold=float(values[0]),
                top_k=int(values[1]),
                minimum_ev_r=float(values[2]),
                expected_cost_r=float(values[3]),
                rr_schedule=str(values[4]),
                setup_gate=str(values[5]),
                cost_scenario=str(values[6]),
                probability_column=str(values[7]),
                moneyness_variant=str(values[8]).upper(),
            ),
        )
    }
    return tuple(policies[key] for key in sorted(policies))


def _canonical_payload_sha256(payload: object) -> str:
    return hashlib.sha256(
        json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()


def downstream_policy_grid_inventory(
    policies: Sequence[MoverReplayPolicy],
) -> dict[str, Any]:
    records = [
        {"policy_id": policy.policy_id, **asdict(policy)}
        for policy in sorted(policies, key=lambda item: item.policy_id)
    ]
    if not records:
        raise ValueError("downstream policy inventory cannot be empty")
    policy_ids = [str(record["policy_id"]) for record in records]
    if len(policy_ids) != len(set(policy_ids)):
        raise ValueError("downstream policy inventory contains duplicate IDs")
    return {
        "schema": 1,
        "unique_downstream_policy_variants": int(len(records)),
        "policies": records,
        "policy_grid_sha256": _canonical_payload_sha256(records),
        "counting_rule": (
            "one downstream hypothesis per unique complete policy_id; "
            "fold evaluations do not create new policy variants"
        ),
    }


def combine_global_trial_inventory(
    *,
    directional_inventory: dict[str, Any],
    policies: Sequence[MoverReplayPolicy],
    selected_directional_horizon: str,
    outer_folds: Sequence[int],
    prediction_sha256: str,
    option_label_sha256: str,
) -> dict[str, Any]:
    """Combine unique sequential choices into conservative search paths."""

    upstream = dict(directional_inventory)
    declared_upstream_hash = str(upstream.pop("inventory_sha256", ""))
    calculated_upstream_hash = _canonical_payload_sha256(upstream)
    if (
        not declared_upstream_hash
        or declared_upstream_hash != calculated_upstream_hash
        or directional_inventory.get("status") != "complete_research_only"
        or directional_inventory.get(
            "fair_kronos_evaluation_cutoff_verified"
        )
        is not True
        or directional_inventory.get("evaluation_start_date")
        != "2024-07-01"
    ):
        raise ValueError(
            "directional trial inventory hash/status/fair-cutoff mismatch"
        )
    upstream_count = int(
        directional_inventory.get("unique_upstream_variant_count", 0)
    )
    variants = directional_inventory.get("variants", [])
    if upstream_count < 1 or upstream_count != len(variants):
        raise ValueError("directional trial variant count is inconsistent")
    variant_keys = {
        (
            str(row.get("label_name")),
            int(row.get("horizon_minutes")),
            str(row.get("candidate")),
            str(row.get("tier")),
            str(row.get("backend")),
        )
        for row in variants
    }
    if len(variant_keys) != upstream_count:
        raise ValueError("directional trial variants are not unique")
    searched_labels = {
        str(row.get("label_name"))
        for row in directional_inventory.get(
            "labels_and_horizons_searched", []
        )
    }
    if selected_directional_horizon not in searched_labels:
        raise ValueError(
            "selected replay horizon is absent from directional inventory"
        )
    downstream = downstream_policy_grid_inventory(policies)
    downstream_count = int(
        downstream["unique_downstream_policy_variants"]
    )
    folds = sorted({int(value) for value in outer_folds})
    if not folds:
        raise ValueError("global trial inventory needs outer folds")
    combined = {
        "schema": 1,
        "status": "verified",
        "directional_inventory_sha256": declared_upstream_hash,
        "directional_evaluation_fingerprint": directional_inventory.get(
            "evaluation_fingerprint"
        ),
        "fair_evaluation_start_date": directional_inventory.get(
            "evaluation_start_date"
        ),
        "selected_directional_horizon": selected_directional_horizon,
        "upstream_unique_variant_count": upstream_count,
        "upstream_variant_fold_evaluations": int(
            directional_inventory.get("variant_fold_evaluations", 0)
        ),
        "upstream_labels_and_horizons_searched": (
            directional_inventory.get("labels_and_horizons_searched", [])
        ),
        "upstream_backends_requested": directional_inventory.get(
            "backends_requested", []
        ),
        "upstream_feature_tiers_searched": directional_inventory.get(
            "feature_tiers_searched", []
        ),
        "downstream_unique_policy_variants": downstream_count,
        "downstream_policy_grid_sha256": downstream[
            "policy_grid_sha256"
        ],
        "outer_folds": folds,
        "prediction_sha256": str(prediction_sha256),
        "option_label_sha256": str(option_label_sha256),
        "combined_search_path_count": int(
            upstream_count * downstream_count
        ),
        "multiplicity_counting_rule": (
            "Cartesian product of unique upstream directional hypotheses and "
            "unique downstream complete policies; repeated outer-fold "
            "evaluations are recorded but are not counted again as distinct "
            "hypotheses"
        ),
    }
    combined["inventory_sha256"] = _canonical_payload_sha256(combined)
    return combined


def validate_global_trial_inventory(
    inventory: dict[str, Any] | None,
    *,
    policies: Sequence[MoverReplayPolicy],
    outer_folds: Sequence[int],
) -> tuple[dict[str, Any], bool, str | None]:
    if inventory is None:
        return {}, False, "global_trial_inventory_missing"
    work = dict(inventory)
    declared_hash = str(work.pop("inventory_sha256", ""))
    if not declared_hash or declared_hash != _canonical_payload_sha256(work):
        return dict(inventory), False, "global_trial_inventory_hash_mismatch"
    if inventory.get("status") != "verified":
        return dict(inventory), False, "global_trial_inventory_not_verified"
    downstream = downstream_policy_grid_inventory(policies)
    if inventory.get("downstream_policy_grid_sha256") != downstream.get(
        "policy_grid_sha256"
    ):
        return dict(inventory), False, "downstream_policy_grid_hash_mismatch"
    downstream_count = int(
        inventory.get("downstream_unique_policy_variants", 0)
    )
    upstream_count = int(
        inventory.get("upstream_unique_variant_count", 0)
    )
    combined_count = int(inventory.get("combined_search_path_count", 0))
    if (
        downstream_count
        != downstream["unique_downstream_policy_variants"]
        or upstream_count < 1
        or combined_count != upstream_count * downstream_count
    ):
        return dict(inventory), False, "global_trial_count_mismatch"
    expected_folds = sorted({int(value) for value in outer_folds})
    observed_folds = sorted(
        {int(value) for value in inventory.get("outer_folds", [])}
    )
    if observed_folds != expected_folds:
        return dict(inventory), False, "global_trial_outer_fold_mismatch"
    if inventory.get("fair_evaluation_start_date") != "2024-07-01":
        return dict(inventory), False, "global_trial_fair_cutoff_mismatch"
    return dict(inventory), True, None


def _prefixed(frame: pd.DataFrame, prefix: str, join_columns: Sequence[str]) -> pd.DataFrame:
    rename = {
        column: f"{prefix}__{column}"
        for column in frame.columns
        if column not in join_columns
    }
    return frame.rename(columns=rename)


def _series(
    frame: pd.DataFrame,
    column: str,
    *,
    source: str,
    default: object = np.nan,
) -> pd.Series:
    prefixed = f"{source}__{column}"
    if prefixed in frame:
        return frame[prefixed]
    if column in frame:
        return frame[column]
    return pd.Series(default, index=frame.index)


def merge_direction_predictions_and_option_labels(
    predictions: pd.DataFrame,
    labels: pd.DataFrame,
    *,
    join_columns: Sequence[str] = ("candidate_id",),
    fold_column: str = "evaluation_fold",
    split_column: str = "split_role",
) -> pd.DataFrame:
    """Outer-join prediction and option artifacts with an auditable schema.

    Prediction rows must be unique at ``fold/split/join_columns``.  Option
    ``candidate_id`` values must be unique, though a broader join key such as
    ``episode_id`` may intentionally map one stock prediction to several setup
    labels.
    """

    join_columns = tuple(join_columns)
    if not join_columns:
        raise ValueError("join_columns cannot be empty")
    prediction_required = {
        *join_columns,
        fold_column,
        split_column,
        "score_status",
        "probability",
        "probability_lower",
        "horizon_minutes",
        "decision_time",
        "date",
        "checkpoint",
        "symbol",
    }
    label_required = {
        *join_columns,
        "candidate_id",
        "symbol",
        "setup",
        "entry_time",
        "risk_per_lot_rupees",
        "eligible_for_model_selection",
        "failure_reason",
    }
    missing_prediction = prediction_required.difference(predictions.columns)
    missing_label = label_required.difference(labels.columns)
    if missing_prediction:
        raise ValueError(
            f"direction prediction artifact missing: {sorted(missing_prediction)}"
        )
    if missing_label:
        raise ValueError(
            f"option label artifact missing: {sorted(missing_label)}"
        )
    horizon = pd.to_numeric(
        predictions["horizon_minutes"], errors="coerce"
    )
    if (
        horizon.isna().any()
        or horizon.le(0).any()
        or not np.allclose(
            horizon.to_numpy(dtype=float),
            np.round(horizon.to_numpy(dtype=float)),
        )
    ):
        raise ValueError(
            "direction prediction horizon_minutes must be positive integers"
        )

    prediction_grain = [fold_column, split_column, *join_columns]
    if predictions.duplicated(prediction_grain).any():
        raise ValueError(
            "direction predictions are not unique at fold/split/join grain"
        )
    cross_role = predictions.groupby(
        [fold_column, *join_columns], dropna=False
    )[split_column].nunique()
    if cross_role.gt(1).any():
        raise ValueError(
            "a prediction candidate appears in multiple split roles within "
            "the same evaluation fold"
        )
    if labels["candidate_id"].isna().any() or labels["candidate_id"].duplicated().any():
        raise ValueError("option-label candidate_id must be non-null and unique")

    prediction = predictions.copy()
    option = labels.copy()
    prediction["__prediction_candidate_id"] = (
        prediction["candidate_id"].astype(str)
        if "candidate_id" in prediction
        else prediction[list(join_columns)].astype(str).agg("|".join, axis=1)
    )
    option["__option_candidate_id"] = option["candidate_id"].astype(str)
    merged = _prefixed(prediction, "prediction", join_columns).merge(
        _prefixed(option, "label", join_columns),
        on=list(join_columns),
        how="outer",
        indicator="merge_status",
        sort=False,
    )
    merged["merge_status"] = merged["merge_status"].astype(str)

    prediction_symbol = _series(merged, "symbol", source="prediction")
    label_symbol = _series(merged, "symbol", source="label")
    both_symbols = prediction_symbol.notna() & label_symbol.notna()
    mismatch = (
        prediction_symbol.astype(str).str.upper()
        != label_symbol.astype(str).str.upper()
    ) & both_symbols
    if mismatch.any():
        raise ValueError("prediction/option symbol mismatch on joined rows")

    merged["prediction_candidate_id"] = _series(
        merged, "__prediction_candidate_id", source="prediction"
    )
    merged["option_candidate_id"] = _series(
        merged, "__option_candidate_id", source="label"
    )
    merged["symbol"] = label_symbol.combine_first(prediction_symbol)
    for output, source_column in (
        ("evaluation_fold", fold_column),
        ("split_role", split_column),
        ("score_status", "score_status"),
        ("probability", "probability"),
        ("probability_lower", "probability_lower"),
        ("horizon_minutes", "horizon_minutes"),
        ("decision_time", "decision_time"),
        ("date", "date"),
        ("checkpoint", "checkpoint"),
    ):
        merged[output] = _series(
            merged, source_column, source="prediction"
        )
    for output in (
        "setup",
        "moneyness_variant",
        "entry_time",
        "risk_per_lot_rupees",
        "eligible_for_model_selection",
        "failure_reason",
        "direction_aligned",
    ):
        merged[output] = _series(merged, output, source="label")
    # The immutable historical label store records alignment as
    # policy_direction_eligible/source_event_direction rather than always
    # materialising a direction_aligned column.  Canonicalise either schema so
    # opposing-direction diagnostics cannot accidentally enter through a null.
    declared_policy_alignment = _series(
        merged, "policy_direction_eligible", source="label"
    )
    merged["direction_aligned"] = merged["direction_aligned"].combine_first(
        declared_policy_alignment
    )
    source_direction = _series(
        merged, "source_event_direction", source="label"
    ).astype("string").str.lower()
    expected_direction = _series(
        merged, "expected_direction", source="label"
    ).combine_first(
        _series(merged, "direction", source="label")
    ).astype("string").str.lower()
    inferred_alignment = (
        source_direction.isin(["call", "put"])
        & expected_direction.isin(["call", "put"])
        & source_direction.eq(expected_direction)
    )
    inferable = (
        merged["direction_aligned"].isna()
        & source_direction.isin(["call", "put"])
        & expected_direction.isin(["call", "put"])
    )
    if bool(inferable.any()):
        merged.loc[inferable, "direction_aligned"] = (
            inferred_alignment.loc[inferable].to_numpy(dtype=bool)
        )

    merged["decision_time"] = pd.to_datetime(
        merged["decision_time"], errors="coerce"
    )
    merged["entry_time"] = pd.to_datetime(
        merged["entry_time"], errors="coerce"
    )
    merged["horizon_minutes"] = pd.to_numeric(
        merged["horizon_minutes"], errors="coerce"
    ).astype("Int64")
    merged["forecast_valid_until"] = (
        merged["decision_time"]
        + pd.to_timedelta(
            merged["horizon_minutes"].astype(float),
            unit="m",
        )
    )
    merged["forecast_age_minutes_at_entry"] = (
        merged["entry_time"] - merged["decision_time"]
    ).dt.total_seconds() / 60.0
    merged["forecast_stale_at_setup_entry"] = (
        merged["entry_time"].notna()
        & merged["forecast_valid_until"].notna()
        & merged["entry_time"].gt(merged["forecast_valid_until"])
    )
    merged["source_prediction_score_status"] = merged[
        "score_status"
    ].copy()
    merged.loc[
        merged["forecast_stale_at_setup_entry"],
        "score_status",
    ] = "forecast_stale_at_setup_entry"
    merged["date"] = pd.to_datetime(merged["date"], errors="coerce").dt.normalize()
    merged["split_role"] = merged["split_role"].astype("string").str.lower()
    merged["symbol"] = merged["symbol"].astype("string").str.upper()
    merged["checkpoint"] = merged["checkpoint"].astype("string")
    merged["setup"] = merged["setup"].astype("string")
    merged["moneyness_variant"] = (
        merged["moneyness_variant"]
        .fillna("ATM")
        .astype("string")
        .str.upper()
    )

    both = merged["merge_status"].eq("both")
    duplicate_grain = [
        "evaluation_fold",
        "split_role",
        "option_candidate_id",
    ]
    if merged.loc[both].duplicated(duplicate_grain).any():
        raise ValueError(
            "joined option candidates are not unique within fold/split"
        )
    return merged


def _canonical_signal_completion(
    labels: pd.DataFrame,
    *,
    default_signal_bar_minutes: int = 5,
) -> pd.DataFrame:
    """Materialise the causal instant at which a completed setup was known."""

    if (
        isinstance(default_signal_bar_minutes, bool)
        or int(default_signal_bar_minutes) != default_signal_bar_minutes
        or default_signal_bar_minutes <= 0
    ):
        raise ValueError("default_signal_bar_minutes must be a positive integer")
    work = labels.copy()
    completion = pd.Series(pd.NaT, index=work.index, dtype="datetime64[ns]")
    source = pd.Series(pd.NA, index=work.index, dtype="string")
    candidates: list[pd.Series] = []
    for column in (
        "signal_complete_time",
        "underlying_entry_time",
        "eligible_from",
    ):
        if column not in work:
            continue
        values = pd.to_datetime(work[column], errors="coerce")
        candidates.append(values)
        use = completion.isna() & values.notna()
        completion.loc[use] = values.loc[use]
        source.loc[use] = column

    if "signal_time" in work:
        signal_time = pd.to_datetime(work["signal_time"], errors="coerce")
        if "signal_bar_minutes" in work:
            bar_minutes = pd.to_numeric(
                work["signal_bar_minutes"], errors="coerce"
            )
            valid_bar_minutes = (
                bar_minutes.notna()
                & np.isfinite(bar_minutes.to_numpy(dtype=float))
                & bar_minutes.gt(0)
            )
            fallback = pd.Series(pd.NaT, index=work.index, dtype="datetime64[ns]")
            fallback.loc[valid_bar_minutes] = (
                signal_time.loc[valid_bar_minutes]
                + pd.to_timedelta(
                    bar_minutes.loc[valid_bar_minutes],
                    unit="m",
                )
            )
            fallback_source = "signal_time_plus_explicit_bar_minutes"
        else:
            fallback = signal_time + pd.Timedelta(
                minutes=int(default_signal_bar_minutes)
            )
            fallback_source = (
                f"signal_time_plus_frozen_{int(default_signal_bar_minutes)}m"
            )
        candidates.append(fallback)
        use = completion.isna() & fallback.notna()
        completion.loc[use] = fallback.loc[use]
        source.loc[use] = fallback_source

    conflict = pd.Series(False, index=work.index, dtype=bool)
    if len(candidates) > 1:
        candidate_frame = pd.concat(candidates, axis=1)
        observed = candidate_frame.notna().sum(axis=1).gt(1)
        earliest = candidate_frame.min(axis=1)
        latest = candidate_frame.max(axis=1)
        conflict = observed & earliest.ne(latest)

    work["signal_complete_time"] = completion
    work["signal_complete_time_source"] = source.fillna("unavailable")
    work["signal_complete_time_source_conflict"] = conflict
    work["checkpoint_label_join_status"] = np.where(
        completion.notna(),
        "awaiting_causal_checkpoint_match",
        "signal_complete_time_unavailable",
    )
    return work


def merge_checkpoint_predictions_and_option_labels(
    predictions: pd.DataFrame,
    labels: pd.DataFrame,
    *,
    fold_column: str = "evaluation_fold",
    split_column: str = "split_role",
    score_ttl_minutes: int = CHECKPOINT_SCORE_TTL_MINUTES,
    default_signal_bar_minutes: int = 5,
) -> pd.DataFrame:
    """Causally attach each setup to its latest accumulated checkpoint score.

    A setup can see only a score whose checkpoint ``decision_time`` is no
    later than the completed signal candle.  That score expires at the earlier
    of the next checkpoint for the same stock-session episode and 60 minutes.
    Exact expiry boundaries remain eligible.
    """

    if (
        isinstance(score_ttl_minutes, bool)
        or int(score_ttl_minutes) != score_ttl_minutes
        or score_ttl_minutes != CHECKPOINT_SCORE_TTL_MINUTES
    ):
        raise ValueError(
            "checkpoint score TTL is frozen at exactly 60 minutes"
        )
    prediction_required = {
        "checkpoint_candidate_id",
        "episode_id",
        "symbol",
        fold_column,
        split_column,
        "decision_time",
        "score_status",
        "probability",
        "probability_lower",
        "horizon_minutes",
        "date",
        "checkpoint",
    }
    label_required = {
        "episode_id",
        "candidate_id",
        "symbol",
        "setup",
        "entry_time",
        "risk_per_lot_rupees",
        "eligible_for_model_selection",
        "failure_reason",
    }
    missing_prediction = prediction_required.difference(predictions.columns)
    missing_label = label_required.difference(labels.columns)
    if missing_prediction:
        raise ValueError(
            "checkpoint direction prediction artifact missing: "
            f"{sorted(missing_prediction)}"
        )
    if missing_label:
        raise ValueError(
            f"option label artifact missing: {sorted(missing_label)}"
        )

    prediction = predictions.copy()
    option = _canonical_signal_completion(
        labels,
        default_signal_bar_minutes=default_signal_bar_minutes,
    )
    if (
        prediction["checkpoint_candidate_id"].isna().any()
        or prediction["checkpoint_candidate_id"].astype(str).eq("").any()
    ):
        raise ValueError("checkpoint_candidate_id must be non-null")
    prediction_grain = [
        fold_column,
        split_column,
        "checkpoint_candidate_id",
    ]
    if prediction.duplicated(prediction_grain).any():
        raise ValueError(
            "checkpoint predictions are not unique at fold/split/candidate "
            "grain"
        )
    cross_role = prediction.groupby(
        [fold_column, "checkpoint_candidate_id"], dropna=False
    )[split_column].nunique()
    if cross_role.gt(1).any():
        raise ValueError(
            "a checkpoint candidate appears in multiple split roles within "
            "the same evaluation fold"
        )
    if option["candidate_id"].isna().any() or option[
        "candidate_id"
    ].duplicated().any():
        raise ValueError("option-label candidate_id must be non-null and unique")

    prediction["episode_id"] = prediction["episode_id"].astype(str)
    prediction["symbol"] = prediction["symbol"].astype(str).str.upper()
    prediction["decision_time"] = pd.to_datetime(
        prediction["decision_time"], errors="coerce"
    )
    if prediction["decision_time"].isna().any():
        raise ValueError("checkpoint predictions contain invalid decision_time")
    option["episode_id"] = option["episode_id"].astype(str)
    option["symbol"] = option["symbol"].astype(str).str.upper()
    option["signal_complete_time"] = pd.to_datetime(
        option["signal_complete_time"], errors="coerce"
    )

    checkpoint_group = [
        fold_column,
        split_column,
        "episode_id",
        "symbol",
    ]
    checkpoint_clock_grain = [*checkpoint_group, "decision_time"]
    if prediction.duplicated(checkpoint_clock_grain).any():
        raise ValueError(
            "more than one checkpoint score exists for the same "
            "fold/split/episode/symbol/decision_time"
        )
    prediction = prediction.sort_values(
        [*checkpoint_group, "decision_time", "checkpoint_candidate_id"],
        kind="stable",
    ).reset_index(drop=True)
    prediction["next_checkpoint_time"] = prediction.groupby(
        checkpoint_group,
        dropna=False,
        sort=False,
    )["decision_time"].shift(-1)
    ttl_expiry = prediction["decision_time"] + pd.Timedelta(
        minutes=CHECKPOINT_SCORE_TTL_MINUTES
    )
    prediction["checkpoint_score_valid_until"] = ttl_expiry
    has_earlier_next = (
        prediction["next_checkpoint_time"].notna()
        & prediction["next_checkpoint_time"].lt(ttl_expiry)
    )
    prediction.loc[
        has_earlier_next, "checkpoint_score_valid_until"
    ] = prediction.loc[has_earlier_next, "next_checkpoint_time"]

    label_groups = {
        key: group
        for key, group in option.groupby(
            ["episode_id", "symbol"], dropna=False, sort=False
        )
    }
    matched_rows: list[dict[str, Any]] = []
    used_prediction_positions: set[int] = set()
    for _, group in prediction.groupby(
        checkpoint_group,
        dropna=False,
        sort=False,
    ):
        episode_id = str(group["episode_id"].iloc[0])
        symbol = str(group["symbol"].iloc[0])
        setup_rows = label_groups.get((episode_id, symbol))
        if setup_rows is None or setup_rows.empty:
            continue
        ordered = group.sort_values("decision_time", kind="stable")
        times = ordered["decision_time"].to_numpy(dtype="datetime64[ns]")
        positions = ordered.index.to_numpy(dtype=int)
        for label_row in setup_rows.itertuples(index=False):
            completed = pd.Timestamp(label_row.signal_complete_time)
            if pd.isna(completed):
                continue
            match_position = int(
                np.searchsorted(
                    times,
                    np.datetime64(completed),
                    side="right",
                )
                - 1
            )
            if match_position < 0:
                continue
            source_position = int(positions[match_position])
            source_row = prediction.loc[source_position].to_dict()
            source_row["candidate_id"] = str(label_row.candidate_id)
            source_row["matched_checkpoint_candidate_id"] = str(
                source_row["checkpoint_candidate_id"]
            )
            source_row["matched_checkpoint_time"] = source_row[
                "decision_time"
            ]
            source_row["checkpoint_join_status"] = "matched"
            matched_rows.append(source_row)
            used_prediction_positions.add(source_position)

    synthetic_rows = matched_rows
    unused = prediction.loc[
        ~prediction.index.isin(used_prediction_positions)
    ].copy()
    if not unused.empty:
        fold_identity = (
            unused[fold_column]
            .astype("string")
            .fillna("unscored")
        )
        split_identity = (
            unused[split_column]
            .astype("string")
            .fillna("unscored")
        )
        checkpoint_identity = unused[
            "checkpoint_candidate_id"
        ].astype("string")
        unused["candidate_id"] = (
            "__checkpoint_without_setup__|"
            + fold_identity
            + "|"
            + split_identity
            + "|"
            + checkpoint_identity
        )
        if (
            unused["candidate_id"].isna().any()
            or unused["candidate_id"].duplicated().any()
        ):
            raise ValueError(
                "unmatched checkpoint audit ids are null or duplicated"
            )
        unused["matched_checkpoint_candidate_id"] = unused[
            "checkpoint_candidate_id"
        ].astype(str)
        unused["matched_checkpoint_time"] = unused["decision_time"]
        unused["checkpoint_join_status"] = "prediction_without_setup_match"
        synthetic_rows.extend(unused.to_dict(orient="records"))
    synthetic_prediction = pd.DataFrame(synthetic_rows)
    if synthetic_prediction.empty:
        # Retain the normal schema so the outer join still emits every option
        # setup as a fail-closed label-only audit row.
        synthetic_prediction = prediction.iloc[0:0].copy()
        synthetic_prediction["candidate_id"] = pd.Series(dtype="string")
        synthetic_prediction["matched_checkpoint_candidate_id"] = pd.Series(
            dtype="string"
        )
        synthetic_prediction["matched_checkpoint_time"] = pd.Series(
            dtype="datetime64[ns]"
        )
        synthetic_prediction["checkpoint_join_status"] = pd.Series(
            dtype="string"
        )

    merged = merge_direction_predictions_and_option_labels(
        synthetic_prediction,
        option,
        join_columns=("candidate_id",),
        fold_column=fold_column,
        split_column=split_column,
    )
    merged["matched_checkpoint_candidate_id"] = _series(
        merged,
        "matched_checkpoint_candidate_id",
        source="prediction",
    )
    merged["matched_checkpoint_time"] = pd.to_datetime(
        _series(
            merged,
            "matched_checkpoint_time",
            source="prediction",
        ),
        errors="coerce",
    )
    merged["next_checkpoint_time"] = pd.to_datetime(
        _series(
            merged,
            "next_checkpoint_time",
            source="prediction",
        ),
        errors="coerce",
    )
    merged["checkpoint_score_valid_until"] = pd.to_datetime(
        _series(
            merged,
            "checkpoint_score_valid_until",
            source="prediction",
        ),
        errors="coerce",
    )
    merged["signal_complete_time"] = pd.to_datetime(
        _series(
            merged,
            "signal_complete_time",
            source="label",
        ),
        errors="coerce",
    )
    merged["signal_complete_time_source"] = _series(
        merged,
        "signal_complete_time_source",
        source="label",
        default="unavailable",
    ).astype("string")
    merged["signal_complete_time_source_conflict"] = _series(
        merged,
        "signal_complete_time_source_conflict",
        source="label",
        default=False,
    ).fillna(False).astype(bool)
    matched_status = _series(
        merged,
        "checkpoint_join_status",
        source="prediction",
    )
    unmatched_status = _series(
        merged,
        "checkpoint_label_join_status",
        source="label",
        default="prediction_without_setup_match",
    )
    merged["checkpoint_join_status"] = matched_status.combine_first(
        unmatched_status
    ).astype("string")
    label_only_with_completion = (
        merged["merge_status"].eq("right_only")
        & merged["signal_complete_time"].notna()
    )
    merged.loc[
        label_only_with_completion, "checkpoint_join_status"
    ] = "no_causal_checkpoint_at_or_before_signal_completion"
    merged["checkpoint_score_age_minutes"] = (
        merged["signal_complete_time"]
        - merged["matched_checkpoint_time"]
    ).dt.total_seconds() / 60.0
    invalid_negative_age = merged["checkpoint_score_age_minutes"].lt(0)
    if bool(invalid_negative_age.fillna(False).any()):
        raise ValueError(
            "causal checkpoint join selected a score after signal completion"
        )
    expired = (
        merged["merge_status"].eq("both")
        & merged["signal_complete_time"].notna()
        & merged["checkpoint_score_valid_until"].notna()
        & merged["signal_complete_time"].gt(
            merged["checkpoint_score_valid_until"]
        )
    )
    merged["checkpoint_score_expired_at_setup"] = expired
    has_prediction = merged["merge_status"].isin(["both", "left_only"])
    merged.loc[has_prediction, "score_status"] = merged.loc[
        has_prediction, "source_prediction_score_status"
    ]
    merged.loc[expired, "score_status"] = (
        "checkpoint_score_expired_at_setup"
    )
    # Keep the established downstream fail-closed flag, while documenting
    # that checkpoint-grain validity is measured at signal completion.
    merged["forecast_valid_until"] = merged[
        "checkpoint_score_valid_until"
    ]
    merged["forecast_age_minutes_at_entry"] = merged[
        "checkpoint_score_age_minutes"
    ]
    merged["forecast_stale_at_setup_entry"] = expired
    merged["score_ttl_minutes"] = CHECKPOINT_SCORE_TTL_MINUTES
    return merged


def split_validation_for_option_calibration(
    validation: pd.DataFrame,
    *,
    search_config: PolicySearchConfig,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Chronologically split outer validation into calibration then selection.

    The split unit is a complete NSE session.  No row from the later
    policy-selection block can influence an option-hit calibrator.
    """

    work = validation.copy()
    session = pd.to_datetime(work["date"], errors="coerce").dt.normalize()
    sessions = pd.DatetimeIndex(session.dropna().unique()).sort_values()
    total_sessions = int(len(sessions))
    desired_calibration_sessions = max(
        int(np.floor(total_sessions * search_config.target_calibration_fraction)),
        int(search_config.minimum_target_calibration_sessions),
    )
    maximum_calibration_sessions = (
        total_sessions - search_config.minimum_policy_selection_sessions
    )
    split_status = "ok"
    failure_reason: str | None = None
    if (
        total_sessions
        < search_config.minimum_target_calibration_sessions
        + search_config.minimum_policy_selection_sessions
    ):
        split_status = "insufficient_sessions"
        failure_reason = (
            "validation_sessions_below_calibration_plus_policy_minimum"
        )
        calibration_sessions = max(
            0,
            min(
                total_sessions,
                search_config.minimum_target_calibration_sessions,
            ),
        )
    else:
        calibration_sessions = min(
            desired_calibration_sessions,
            maximum_calibration_sessions,
        )
    calibration_dates = set(sessions[:calibration_sessions])
    selection_dates = set(sessions[calibration_sessions:])
    calibration_mask = session.isin(calibration_dates)
    selection_mask = session.isin(selection_dates)
    subrole = pd.Series("unassigned_missing_date", index=work.index, dtype=object)
    subrole.loc[calibration_mask] = "target_calibration"
    subrole.loc[selection_mask] = "policy_selection"
    audit_columns = [
        "evaluation_fold",
        "option_candidate_id",
        "prediction_candidate_id",
        "date",
        "checkpoint",
        "symbol",
        "setup",
        "moneyness_variant",
        "merge_status",
        "score_status",
        "source_prediction_score_status",
        "horizon_minutes",
        "forecast_valid_until",
        "forecast_age_minutes_at_entry",
        "forecast_stale_at_setup_entry",
        "probability",
        "probability_lower",
        "eligible_for_model_selection",
        "direction_aligned",
    ]
    audit_columns.extend(
        column
        for target in (1, 2, 3, 4)
        for column in (
            _target_label_column(target, "resolved"),
            _target_label_column(target, "hit"),
        )
    )
    audit = work[
        [column for column in audit_columns if column in work]
    ].copy()
    audit["validation_subrole"] = subrole
    audit["partition_status"] = split_status
    audit["partition_failure_reason"] = failure_reason
    details = {
        "status": split_status,
        "failure_reason": failure_reason,
        "validation_sessions": total_sessions,
        "target_calibration_sessions": int(len(calibration_dates)),
        "policy_selection_sessions": int(len(selection_dates)),
        "target_calibration_start": (
            min(calibration_dates) if calibration_dates else pd.NaT
        ),
        "target_calibration_end": (
            max(calibration_dates) if calibration_dates else pd.NaT
        ),
        "policy_selection_start": (
            min(selection_dates) if selection_dates else pd.NaT
        ),
        "policy_selection_end": (
            max(selection_dates) if selection_dates else pd.NaT
        ),
    }
    return (
        work.loc[calibration_mask].copy(),
        work.loc[selection_mask].copy(),
        audit,
        details,
    )


def _calibration_subset(
    rows: pd.DataFrame,
    *,
    probability_column: str,
    setup_gate: str,
    moneyness_variant: str,
    target_r: int,
) -> pd.DataFrame:
    setup = rows["setup"].fillna("").astype(str).str.lower()
    direction_aligned = rows["direction_aligned"].fillna(False).astype(bool)
    score = pd.to_numeric(rows[probability_column], errors="coerce")
    hit_column = _target_label_column(target_r, "hit")
    resolved_column = _target_label_column(target_r, "resolved")
    hit = pd.to_numeric(rows[hit_column], errors="coerce")
    resolved = rows[resolved_column].fillna(False).astype(bool)
    label_eligible = rows["eligible_for_model_selection"].fillna(False).astype(bool)
    eligible = (
        rows["merge_status"].eq("both")
        & rows["score_status"].eq("scored")
        & score.between(0.0, 1.0)
        & hit.isin([0.0, 1.0])
        & resolved
        & label_eligible
        & direction_aligned
        & ~setup.eq("exhaustion_reversal")
        & setup.isin(SETUP_GATES[setup_gate])
        & rows["moneyness_variant"].eq(str(moneyness_variant).upper())
        & rows["date"].notna()
    )
    return pd.DataFrame(
        {
            "score": score.loc[eligible].astype(float),
            "hit": hit.loc[eligible].astype(int),
            "date": pd.to_datetime(
                rows.loc[eligible, "date"], errors="coerce"
            ).dt.normalize(),
        },
        index=rows.index[eligible],
    )


def _fit_monotone_option_hit_calibrator(
    training: pd.DataFrame,
    *,
    search_config: PolicySearchConfig,
) -> tuple[MonotoneOptionHitCalibrator | None, dict[str, Any]]:
    rows = int(len(training))
    sessions = int(training["date"].nunique()) if rows else 0
    hits = int(training["hit"].sum()) if rows else 0
    misses = int(rows - hits)
    reason: str | None = None
    if rows < search_config.minimum_target_calibration_rows:
        reason = "insufficient_rows"
    elif sessions < search_config.minimum_target_calibration_sessions:
        reason = "insufficient_sessions"
    elif min(hits, misses) < search_config.minimum_target_class_count:
        reason = "insufficient_hit_or_miss_class"
    if reason is not None:
        return None, {
            "training_rows": rows,
            "training_sessions": sessions,
            "hits": hits,
            "misses": misses,
            "raw_hit_rate": hits / rows if rows else np.nan,
            "fit_failure_reason": reason,
            "x_thresholds_json": "[]",
            "y_thresholds_json": "[]",
            "isotonic_weight": np.nan,
            "smoothed_base_rate": (
                (hits + 1.0) / (rows + 2.0) if rows else np.nan
            ),
        }
    score = training["score"].to_numpy(dtype=float)
    hit = training["hit"].to_numpy(dtype=float)
    isotonic = IsotonicRegression(
        out_of_bounds="clip",
        y_min=0.0,
        y_max=1.0,
    )
    isotonic.fit(score, hit)
    x_thresholds = tuple(
        float(value) for value in isotonic.X_thresholds_
    )
    y_thresholds = tuple(
        float(value) for value in isotonic.y_thresholds_
    )
    base_rate = float((hits + 1.0) / (rows + 2.0))
    isotonic_weight = float(
        rows / (rows + search_config.target_calibration_shrinkage)
    )
    model = MonotoneOptionHitCalibrator(
        x_thresholds=x_thresholds,
        y_thresholds=y_thresholds,
        base_rate=base_rate,
        isotonic_weight=isotonic_weight,
    )
    return model, {
        "training_rows": rows,
        "training_sessions": sessions,
        "hits": hits,
        "misses": misses,
        "raw_hit_rate": hits / rows,
        "fit_failure_reason": None,
        "x_thresholds_json": json.dumps(x_thresholds),
        "y_thresholds_json": json.dumps(y_thresholds),
        "isotonic_weight": isotonic_weight,
        "smoothed_base_rate": base_rate,
    }


def fit_option_hit_calibration_bank(
    target_calibration: pd.DataFrame,
    *,
    policies: Sequence[MoverReplayPolicy],
    search_config: PolicySearchConfig,
    evaluation_fold: int,
) -> tuple[OptionHitCalibrationBank, pd.DataFrame]:
    """Fit frozen target-specific maps on the early validation block only."""

    probability_columns = sorted(
        {policy.probability_column for policy in policies}
    )
    requested_gates = sorted({policy.setup_gate for policy in policies})
    requested_moneyness = sorted(
        {str(policy.moneyness_variant).upper() for policy in policies}
    )
    models: dict[
        tuple[str, str, str, int], MonotoneOptionHitCalibrator
    ] = {}
    sources: dict[tuple[str, str, str, int], str] = {}
    records: list[dict[str, Any]] = []
    calibration_start = (
        pd.to_datetime(target_calibration["date"], errors="coerce")
        .dropna()
        .min()
    )
    calibration_end = (
        pd.to_datetime(target_calibration["date"], errors="coerce")
        .dropna()
        .max()
    )
    for probability_column in probability_columns:
        if probability_column not in target_calibration:
            for moneyness_variant in requested_moneyness:
                for setup_gate in requested_gates:
                    for target in (1, 2, 3, 4):
                        records.append(
                            {
                                "evaluation_fold": int(evaluation_fold),
                                "probability_column": probability_column,
                                "setup_gate": setup_gate,
                                "moneyness_variant": moneyness_variant,
                                "target_r": target,
                                "status": "unavailable",
                                "calibration_scope": "none",
                                "fit_failure_reason": (
                                    "probability_column_missing"
                                ),
                                "training_rows": 0,
                                "training_sessions": 0,
                                "hits": 0,
                                "misses": 0,
                                "raw_hit_rate": np.nan,
                                "smoothed_base_rate": np.nan,
                                "isotonic_weight": np.nan,
                                "x_thresholds_json": "[]",
                                "y_thresholds_json": "[]",
                                "calibration_start": calibration_start,
                                "calibration_end": calibration_end,
                            }
                        )
            continue
        for moneyness_variant in requested_moneyness:
            for target in (1, 2, 3, 4):
                hit_column = _target_label_column(target, "hit")
                resolved_column = _target_label_column(target, "resolved")
                if (
                    hit_column not in target_calibration
                    or resolved_column not in target_calibration
                ):
                    global_model = None
                    global_stats = {
                        "training_rows": 0,
                        "training_sessions": 0,
                        "hits": 0,
                        "misses": 0,
                        "raw_hit_rate": np.nan,
                        "fit_failure_reason": "target_hit_label_missing",
                        "x_thresholds_json": "[]",
                        "y_thresholds_json": "[]",
                        "isotonic_weight": np.nan,
                        "smoothed_base_rate": np.nan,
                    }
                else:
                    global_training = _calibration_subset(
                        target_calibration,
                        probability_column=probability_column,
                        setup_gate="all_aligned",
                        moneyness_variant=moneyness_variant,
                        target_r=target,
                    )
                    global_model, global_stats = (
                        _fit_monotone_option_hit_calibrator(
                            global_training,
                            search_config=search_config,
                        )
                    )
                for setup_gate in requested_gates:
                    key = (
                        probability_column,
                        setup_gate,
                        moneyness_variant,
                        target,
                    )
                    if setup_gate == "all_aligned":
                        selected_model = global_model
                        selected_stats = global_stats
                        status = (
                            "fitted_all_aligned"
                            if global_model is not None
                            else "unavailable"
                        )
                        scope = (
                            "all_aligned"
                            if global_model is not None
                            else "none"
                        )
                        fallback_trigger_reason = None
                        requested_scope_rows = global_stats[
                            "training_rows"
                        ]
                        requested_scope_sessions = global_stats[
                            "training_sessions"
                        ]
                    elif (
                        hit_column in target_calibration
                        and resolved_column in target_calibration
                    ):
                        setup_training = _calibration_subset(
                            target_calibration,
                            probability_column=probability_column,
                            setup_gate=setup_gate,
                            moneyness_variant=moneyness_variant,
                            target_r=target,
                        )
                        setup_model, setup_stats = (
                            _fit_monotone_option_hit_calibrator(
                                setup_training,
                                search_config=search_config,
                            )
                        )
                        if setup_model is not None:
                            selected_model = setup_model
                            selected_stats = setup_stats
                            status = "fitted_setup_specific"
                            scope = setup_gate
                            fallback_trigger_reason = None
                        elif global_model is not None:
                            selected_model = global_model
                            # Persist the coefficients/statistics of the model
                            # actually applied, while retaining why the
                            # requested narrower scope had to fall back.
                            selected_stats = global_stats
                            status = "fallback_all_aligned"
                            scope = "all_aligned"
                            fallback_trigger_reason = setup_stats[
                                "fit_failure_reason"
                            ]
                        else:
                            selected_model = None
                            selected_stats = setup_stats
                            status = "unavailable"
                            scope = "none"
                            fallback_trigger_reason = setup_stats[
                                "fit_failure_reason"
                            ]
                        requested_scope_rows = setup_stats[
                            "training_rows"
                        ]
                        requested_scope_sessions = setup_stats[
                            "training_sessions"
                        ]
                    else:
                        selected_model = None
                        selected_stats = global_stats
                        status = "unavailable"
                        scope = "none"
                        fallback_trigger_reason = (
                            "target_hit_label_missing"
                        )
                        requested_scope_rows = 0
                        requested_scope_sessions = 0
                    if selected_model is not None:
                        models[key] = selected_model
                        sources[key] = status
                    record = {
                        "evaluation_fold": int(evaluation_fold),
                        "probability_column": probability_column,
                        "setup_gate": setup_gate,
                        "moneyness_variant": moneyness_variant,
                        "target_r": target,
                        "status": status,
                        "calibration_scope": scope,
                        "fallback_trigger_reason": fallback_trigger_reason,
                        "requested_scope_training_rows": (
                            requested_scope_rows
                        ),
                        "requested_scope_training_sessions": (
                            requested_scope_sessions
                        ),
                        **selected_stats,
                        "calibration_start": calibration_start,
                        "calibration_end": calibration_end,
                    }
                    records.append(record)
    return (
        OptionHitCalibrationBank(models=models, sources=sources),
        pd.DataFrame(records),
    )


def evaluate_option_hit_calibration(
    rows: pd.DataFrame,
    *,
    calibration_bank: OptionHitCalibrationBank,
    policies: Sequence[MoverReplayPolicy],
    evaluation_fold: int,
    evaluation_role: str,
) -> pd.DataFrame:
    """Evaluate frozen hit maps without feeding metrics back into selection."""

    combinations = sorted(
        {
            (
                policy.probability_column,
                policy.setup_gate,
                str(policy.moneyness_variant).upper(),
            )
            for policy in policies
        }
    )
    records: list[dict[str, Any]] = []
    for probability_column, setup_gate, moneyness_variant in combinations:
        applied = calibration_bank.apply(
            rows,
            probability_column=probability_column,
            setup_gate=setup_gate,
            moneyness_variant=moneyness_variant,
        )
        setup = applied["setup"].fillna("").astype(str).str.lower()
        directional = pd.to_numeric(
            applied.get(
                probability_column,
                pd.Series(np.nan, index=applied.index),
            ),
            errors="coerce",
        )
        scope = (
            applied["merge_status"].eq("both")
            & applied["score_status"].eq("scored")
            & directional.between(0.0, 1.0)
            & applied["eligible_for_model_selection"]
            .fillna(False)
            .astype(bool)
            & applied["direction_aligned"].fillna(False).astype(bool)
            & ~setup.eq("exhaustion_reversal")
            & setup.isin(SETUP_GATES[setup_gate])
            & applied["moneyness_variant"].eq(moneyness_variant)
        )
        scope_rows = int(scope.sum())
        for target in (1, 2, 3, 4):
            hit_column = _target_label_column(target, "hit")
            resolved_column = _target_label_column(target, "resolved")
            probability = pd.to_numeric(
                applied[f"option_p_hit_{target}r"],
                errors="coerce",
            )
            if (
                hit_column not in applied
                or resolved_column not in applied
            ):
                outcome = pd.Series(np.nan, index=applied.index)
                resolved = pd.Series(False, index=applied.index)
            else:
                outcome = pd.to_numeric(
                    applied[hit_column], errors="coerce"
                )
                resolved = (
                    applied[resolved_column].fillna(False).astype(bool)
                )
            outcome_available = (
                scope & resolved & outcome.isin([0.0, 1.0])
            )
            evaluable = (
                outcome_available & probability.between(0.0, 1.0)
            )
            y = outcome.loc[evaluable].to_numpy(dtype=float)
            p = probability.loc[evaluable].to_numpy(dtype=float)
            if len(y):
                clipped = np.clip(p, 1e-9, 1.0 - 1e-9)
                brier = float(np.mean((p - y) ** 2))
                log_loss = float(
                    -np.mean(
                        y * np.log(clipped)
                        + (1.0 - y) * np.log(1.0 - clipped)
                    )
                )
                bins = np.minimum((p * 10).astype(int), 9)
                ece = 0.0
                for bin_number in np.unique(bins):
                    in_bin = bins == bin_number
                    ece += float(
                        np.mean(in_bin)
                        * abs(np.mean(p[in_bin]) - np.mean(y[in_bin]))
                    )
                hit_rate = float(np.mean(y))
                mean_probability = float(np.mean(p))
            else:
                brier = np.nan
                log_loss = np.nan
                ece = np.nan
                hit_rate = np.nan
                mean_probability = np.nan
            source_values = applied.loc[
                scope,
                f"option_p_hit_{target}r_source",
            ].dropna()
            records.append(
                {
                    "evaluation_fold": int(evaluation_fold),
                    "evaluation_role": str(evaluation_role),
                    "probability_column": probability_column,
                    "setup_gate": setup_gate,
                    "moneyness_variant": moneyness_variant,
                    "target_r": target,
                    "calibration_source": (
                        str(source_values.iloc[0])
                        if len(source_values)
                        else "unavailable"
                    ),
                    "scope_rows": scope_rows,
                    "outcome_available_rows": int(
                        outcome_available.sum()
                    ),
                    "calibrated_probability_rows": int(
                        (scope & probability.notna()).sum()
                    ),
                    "evaluable_rows": int(evaluable.sum()),
                    "sessions": int(
                        applied.loc[evaluable, "date"].nunique()
                    ),
                    "outcome_coverage": (
                        float(outcome_available.sum() / scope_rows)
                        if scope_rows
                        else np.nan
                    ),
                    "calibrated_probability_coverage": (
                        float(
                            (scope & probability.notna()).sum()
                            / scope_rows
                        )
                        if scope_rows
                        else np.nan
                    ),
                    "hit_rate": hit_rate,
                    "mean_calibrated_probability": mean_probability,
                    "mean_probability_minus_hit_rate": (
                        mean_probability - hit_rate
                        if np.isfinite(mean_probability)
                        and np.isfinite(hit_rate)
                        else np.nan
                    ),
                    "brier_score": brier,
                    "log_loss": log_loss,
                    "ece_10_equal_width": ece,
                    "status": (
                        "ok" if len(y) else "no_evaluable_rows"
                    ),
                }
            )
    return pd.DataFrame(records)


def _target_label_column(target_r: int, suffix: str) -> str:
    return f"label__target_{int(target_r)}r_{suffix}"


def _dynamic_target_values(
    frame: pd.DataFrame,
    target_r: pd.Series,
    *,
    suffix: str,
    kind: str = "numeric",
) -> pd.Series:
    """Select one precomputed target label per row from a causal target series."""

    targets = sorted(
        {
            int(value)
            for value in pd.to_numeric(target_r, errors="coerce").dropna()
        }
    )
    missing = {
        _target_label_column(target, suffix)
        for target in targets
    }.difference(frame.columns)
    if missing:
        raise ValueError(
            f"option labels lack dynamic target fields: {sorted(missing)}"
        )
    if kind == "datetime":
        output = pd.Series(pd.NaT, index=frame.index, dtype="datetime64[ns]")
    elif kind == "bool":
        output = pd.Series(False, index=frame.index, dtype=bool)
    else:
        output = pd.Series(np.nan, index=frame.index, dtype=float)
    for target in targets:
        mask = target_r.eq(target)
        source = frame[_target_label_column(target, suffix)]
        if kind == "datetime":
            output.loc[mask] = pd.to_datetime(source.loc[mask], errors="coerce")
        elif kind == "bool":
            output.loc[mask] = source.loc[mask].fillna(False).astype(bool)
        else:
            output.loc[mask] = pd.to_numeric(source.loc[mask], errors="coerce")
    return output


def _stock_ranks(
    frame: pd.DataFrame,
    *,
    probability_threshold: float,
    minimum_ev_r: float,
) -> pd.Series:
    rankable = (
        frame["score_status"].eq("scored")
        & frame["probability_for_policy"].notna()
        & frame["calibrated_probability"].notna()
        & frame["calibrated_ev_r"].notna()
        & frame["probability_for_policy"].ge(probability_threshold)
        & frame["calibrated_ev_r"].ge(minimum_ev_r)
        & frame["date"].notna()
        & frame["checkpoint"].notna()
        & frame["symbol"].notna()
    )
    if not rankable.any():
        return pd.Series(np.nan, index=frame.index, dtype=float)
    stocks = (
        frame.loc[
            rankable,
            [
                "date",
                "checkpoint",
                "symbol",
                "calibrated_ev_r",
                "calibrated_probability",
            ],
        ]
        .groupby(["date", "checkpoint", "symbol"], as_index=False)
        .agg(
            calibrated_ev_r=("calibrated_ev_r", "max"),
            calibrated_probability=("calibrated_probability", "max"),
        )
        .sort_values(
            [
                "date",
                "checkpoint",
                "calibrated_ev_r",
                "calibrated_probability",
                "symbol",
            ],
            ascending=[True, True, False, False, True],
            kind="mergesort",
        )
    )
    stocks["selection_rank"] = (
        stocks.groupby(["date", "checkpoint"]).cumcount() + 1
    )
    rank_map = stocks.set_index(
        ["date", "checkpoint", "symbol"]
    )["selection_rank"]
    keys = pd.MultiIndex.from_frame(
        frame[["date", "checkpoint", "symbol"]]
    )
    return pd.Series(rank_map.reindex(keys).to_numpy(), index=frame.index)


def prepare_policy_rows(
    rows: pd.DataFrame,
    policy: MoverReplayPolicy,
    *,
    calibration_bank: OptionHitCalibrationBank | None = None,
) -> pd.DataFrame:
    """Apply one policy without consulting realised option outcomes for rank."""

    if policy.probability_column not in rows:
        raise ValueError(
            f"prediction artifact lacks {policy.probability_column!r}"
        )
    out = (
        calibration_bank.apply(
            rows,
            probability_column=policy.probability_column,
            setup_gate=policy.setup_gate,
            moneyness_variant=policy.moneyness_variant,
        )
        if calibration_bank is not None
        else rows.copy()
    )
    out["directional_probability_for_policy"] = pd.to_numeric(
        out[policy.probability_column], errors="coerce"
    )
    required_probability_columns = {
        f"option_p_hit_{target}r" for target in (1, 2, 3, 4)
    }
    missing_probability_columns = required_probability_columns.difference(
        out.columns
    )
    if missing_probability_columns:
        raise ValueError(
            "rows lack frozen option-hit calibration fields: "
            f"{sorted(missing_probability_columns)}"
        )
    # The RR band is conditioned on the calibrated probability of clearing the
    # first target.  The EV/rank probability is then the independently
    # calibrated hit probability for the selected 1R-4R target.  The raw
    # directional score is never substituted for either quantity.
    out["probability_for_policy"] = pd.to_numeric(
        out["option_p_hit_1r"], errors="coerce"
    )
    anchor_probability = out["probability_for_policy"]
    all_target_calibration_available = out.get(
        "option_hit_calibration_available_all_targets",
        pd.concat(
            [
                pd.to_numeric(
                    out[f"option_p_hit_{target}r"], errors="coerce"
                ).notna()
                for target in (1, 2, 3, 4)
            ],
            axis=1,
        ).all(axis=1),
    ).fillna(False).astype(bool)
    schedule = probability_rr_schedule(policy.rr_schedule)
    out["target_r"] = schedule.targets_for(anchor_probability)
    out["calibrated_probability"] = pd.Series(
        np.nan, index=out.index, dtype=float
    )
    out["option_hit_calibration_source"] = pd.Series(
        "unavailable", index=out.index, dtype=object
    )
    for target in (1, 2, 3, 4):
        target_mask = out["target_r"].eq(target)
        out.loc[target_mask, "calibrated_probability"] = pd.to_numeric(
            out.loc[target_mask, f"option_p_hit_{target}r"],
            errors="coerce",
        )
        source_column = f"option_p_hit_{target}r_source"
        if source_column in out:
            out.loc[target_mask, "option_hit_calibration_source"] = (
                out.loc[target_mask, source_column].fillna("unavailable")
            )
    target_probability = out["calibrated_probability"]
    out["calibrated_ev_r"] = (
        target_probability * out["target_r"]
        - (1.0 - target_probability)
        - float(policy.expected_cost_r)
    )
    out["selection_rank"] = _stock_ranks(
        out,
        probability_threshold=policy.probability_threshold,
        minimum_ev_r=policy.minimum_ev_r,
    )

    model_reason = pd.Series("policy_pass", index=out.index, dtype=object)
    model_reason.loc[~out["merge_status"].isin(["both", "left_only"])] = (
        "prediction_missing"
    )
    model_reason.loc[~out["score_status"].eq("scored")] = "model_unscored"
    directional = out["directional_probability_for_policy"]
    model_reason.loc[directional.isna()] = "directional_probability_unavailable"
    model_reason.loc[
        model_reason.eq("policy_pass") & ~directional.between(0.0, 1.0)
    ] = "directional_probability_out_of_bounds"
    model_reason.loc[
        model_reason.eq("policy_pass")
        & (
            ~all_target_calibration_available
            |
            anchor_probability.isna()
            | target_probability.isna()
            | out["target_r"].isna()
        )
    ] = "option_hit_calibration_unavailable"
    setup = out["setup"].fillna("").astype(str).str.lower()
    aligned_false = out["direction_aligned"].eq(False)
    model_reason.loc[
        model_reason.eq("policy_pass")
        & (aligned_false | setup.eq("exhaustion_reversal"))
    ] = "opposing_direction_diagnostic"
    model_reason.loc[
        model_reason.eq("policy_pass")
        & ~setup.isin(SETUP_GATES[policy.setup_gate])
    ] = "outside_setup_gate"
    model_reason.loc[
        model_reason.eq("policy_pass")
        & ~out["moneyness_variant"].eq(
            str(policy.moneyness_variant).upper()
        )
    ] = "outside_moneyness_variant"
    model_reason.loc[
        model_reason.eq("policy_pass")
        & anchor_probability.lt(policy.probability_threshold)
    ] = "below_probability_gate"
    model_reason.loc[
        model_reason.eq("policy_pass")
        & out["calibrated_ev_r"].lt(policy.minimum_ev_r)
    ] = "below_ev_gate"
    model_reason.loc[
        model_reason.eq("policy_pass")
        & out["selection_rank"].gt(policy.top_k)
    ] = "outside_top_k"
    out["policy_gate_reason"] = model_reason
    out["policy_signal"] = model_reason.eq("policy_pass")

    risk_column = "label__risk_per_lot_rupees"
    scenario_suffix = COST_SCENARIO_COLUMNS[policy.cost_scenario]
    required_label_columns = {risk_column}
    for target in schedule.targets:
        required_label_columns.update(
            {
                _target_label_column(target, "resolved"),
                _target_label_column(target, "exit_time"),
                _target_label_column(target, scenario_suffix),
                _target_label_column(target, "base_net_r"),
                _target_label_column(target, "net_1p5x_r"),
                _target_label_column(target, "net_2x_r"),
                _target_label_column(target, "tick_stress_net_r"),
            }
        )
    missing = required_label_columns.difference(out.columns)
    if missing:
        raise ValueError(
            f"option labels lack RR schedule fields: {sorted(missing)}"
        )

    resolved = _dynamic_target_values(
        out, out["target_r"], suffix="resolved", kind="bool"
    )
    risk = pd.to_numeric(out[risk_column], errors="coerce")
    net_r = _dynamic_target_values(
        out, out["target_r"], suffix=scenario_suffix
    )
    exit_time = _dynamic_target_values(
        out, out["target_r"], suffix="exit_time", kind="datetime"
    )
    label_eligible = out["eligible_for_model_selection"].fillna(False).astype(bool)
    counterfactual_reason = pd.Series(
        "counterfactual_available", index=out.index, dtype=object
    )
    counterfactual_reason.loc[out["merge_status"].eq("left_only")] = (
        "option_label_missing"
    )
    failure = out["failure_reason"].fillna("UNKNOWN").astype(str).str.lower()
    counterfactual_reason.loc[
        out["merge_status"].eq("both") & ~label_eligible
    ] = "option_label_" + failure
    counterfactual_reason.loc[
        counterfactual_reason.eq("counterfactual_available") & ~resolved
    ] = "target_unresolved"
    counterfactual_reason.loc[
        counterfactual_reason.eq("counterfactual_available")
        & (
            out["entry_time"].isna()
            | exit_time.isna()
            | ~np.isfinite(risk)
            | risk.le(0)
            | ~np.isfinite(net_r)
        )
    ] = "counterfactual_fields_invalid"
    out["counterfactual_reason"] = counterfactual_reason
    out["counterfactual_available"] = counterfactual_reason.eq(
        "counterfactual_available"
    )
    out["replay_eligible"] = (
        out["policy_signal"] & out["counterfactual_available"]
    )
    out["counterfactual_net_r"] = net_r
    out["risk_rupees"] = risk
    out["target_exit_time"] = exit_time
    out["rr_schedule"] = policy.rr_schedule
    out["setup_gate"] = policy.setup_gate
    out["moneyness_policy"] = str(policy.moneyness_variant).upper()
    out["cost_scenario"] = policy.cost_scenario
    out["policy_id"] = policy.policy_id
    out["counterfactual_base_net_r"] = _dynamic_target_values(
        out, out["target_r"], suffix="base_net_r"
    )
    out["counterfactual_1p5x_net_r"] = _dynamic_target_values(
        out, out["target_r"], suffix="net_1p5x_r"
    )
    out["counterfactual_2x_net_r"] = _dynamic_target_values(
        out, out["target_r"], suffix="net_2x_r"
    )
    out["counterfactual_tick_stress_net_r"] = _dynamic_target_values(
        out, out["target_r"], suffix="tick_stress_net_r"
    )
    out["final_reason"] = np.where(
        ~out["policy_signal"],
        out["policy_gate_reason"],
        np.where(
            ~out["counterfactual_available"],
            out["counterfactual_reason"],
            "pending_capacity",
        ),
    )
    return out


def _prepared_for_top_k(
    base: pd.DataFrame,
    policy: MoverReplayPolicy,
) -> pd.DataFrame:
    """Derive a smaller top-k policy from an otherwise identical preparation."""

    out = base.copy()
    top_k_mutable = out["policy_gate_reason"].isin(
        ["policy_pass", "outside_top_k"]
    )
    out.loc[top_k_mutable, "policy_gate_reason"] = "policy_pass"
    out.loc[
        top_k_mutable & out["selection_rank"].gt(policy.top_k),
        "policy_gate_reason",
    ] = "outside_top_k"
    out["policy_signal"] = out["policy_gate_reason"].eq("policy_pass")
    out["replay_eligible"] = (
        out["policy_signal"] & out["counterfactual_available"]
    )
    out["policy_id"] = policy.policy_id
    out["final_reason"] = np.where(
        ~out["policy_signal"],
        out["policy_gate_reason"],
        np.where(
            ~out["counterfactual_available"],
            out["counterfactual_reason"],
            "pending_capacity",
        ),
    )
    return out


def _capacity_only_config(
    config: PortfolioReplayConfig,
) -> PortfolioReplayConfig:
    return replace(
        config,
        min_calibrated_probability=None,
        min_calibrated_ev_r=None,
        max_selection_rank=None,
        transaction_cost_multiplier=1.0,
        slippage_multiplier=1.0,
    )


def _replay_frame(prepared: pd.DataFrame) -> pd.DataFrame:
    eligible = prepared[prepared["replay_eligible"]].copy()
    candidate_id = (
        eligible["evaluation_fold"].astype("Int64").astype(str)
        + "|"
        + eligible["split_role"].astype(str)
        + "|"
        + eligible["option_candidate_id"].astype(str)
    )
    return pd.DataFrame(
        {
            "candidate_id": candidate_id,
            "source_option_candidate_id": eligible[
                "option_candidate_id"
            ].astype(str),
            "symbol": eligible["symbol"].astype(str),
            "decision_time": eligible["decision_time"],
            "entry_time": eligible["entry_time"],
            "exit_time": eligible["target_exit_time"],
            "net_r": eligible["counterfactual_net_r"],
            "calibrated_probability": eligible[
                "calibrated_probability"
            ],
            "calibrated_ev_r": eligible["calibrated_ev_r"],
            "selection_rank": eligible["selection_rank"],
            "risk_rupees": eligible["risk_rupees"],
            # The chosen label column is already net under the policy's frozen
            # cost scenario.  Alternate cost outcomes remain alongside it for
            # post-selection stress diagnostics.
            "base_transaction_cost_rupees": 0.0,
            "base_slippage_rupees": 0.0,
            "evaluation_fold": eligible["evaluation_fold"].to_numpy(),
            "date": eligible["date"].to_numpy(),
            "checkpoint": eligible["checkpoint"].to_numpy(),
            "setup": eligible["setup"].to_numpy(),
            "moneyness_variant": eligible["moneyness_variant"].to_numpy(),
            "policy_id": eligible["policy_id"].to_numpy(),
            "rr_schedule": eligible["rr_schedule"].to_numpy(),
            "setup_gate": eligible["setup_gate"].to_numpy(),
            "moneyness_policy": eligible["moneyness_policy"].to_numpy(),
            "cost_scenario": eligible["cost_scenario"].to_numpy(),
            "target_r": eligible["target_r"].to_numpy(),
            "counterfactual_base_net_r": eligible[
                "counterfactual_base_net_r"
            ].to_numpy(),
            "counterfactual_1p5x_net_r": eligible[
                "counterfactual_1p5x_net_r"
            ].to_numpy(),
            "counterfactual_2x_net_r": eligible[
                "counterfactual_2x_net_r"
            ].to_numpy(),
            "counterfactual_tick_stress_net_r": eligible[
                "counterfactual_tick_stress_net_r"
            ].to_numpy(),
        }
    )


def _policy_metrics(
    prepared: pd.DataFrame,
    replay: PortfolioReplayResult,
    policy: MoverReplayPolicy,
    search: PolicySearchConfig,
) -> dict[str, Any]:
    scored = prepared["score_status"].eq("scored")
    option_calibrated = (
        prepared["probability_for_policy"].notna()
        & prepared["calibrated_probability"].notna()
    )
    calibration_denominator = int(scored.sum())
    calibration_numerator = int((scored & option_calibrated).sum())
    signal_count = int(prepared["policy_signal"].sum())
    available_count = int(
        (prepared["policy_signal"] & prepared["counterfactual_available"]).sum()
    )
    coverage = available_count / signal_count if signal_count else float("nan")
    accepted = replay.accepted
    validation_dates = pd.DatetimeIndex(
        pd.to_datetime(prepared["date"], errors="coerce").dropna().unique()
    ).sort_values()
    if accepted.empty:
        session_r = pd.Series(dtype=float)
        sessions = 0
    else:
        session_r = accepted.groupby(
            pd.to_datetime(accepted["entry_time"]).dt.normalize()
        )["stressed_net_r"].sum()
        sessions = int(len(session_r))
    full_session_r = session_r.reindex(validation_dates, fill_value=0.0)
    mean_session_r = (
        float(full_session_r.mean()) if len(full_session_r) else 0.0
    )
    standard_deviation = float(full_session_r.std(ddof=1))
    validation_sharpe = (
        float(full_session_r.mean() / standard_deviation)
        if len(full_session_r) >= 2 and standard_deviation > 0
        else np.nan
    )
    qualified = (
        signal_count > 0
        and np.isfinite(coverage)
        and coverage >= search.minimum_counterfactual_coverage
        and len(accepted) >= search.minimum_validation_trades
        and sessions >= search.minimum_validation_sessions
        and (
            not search.allow_abstain
            or mean_session_r > search.minimum_mean_session_net_r
        )
    )
    return {
        "policy_id": policy.policy_id,
        "probability_threshold": policy.probability_threshold,
        "top_k": policy.top_k,
        "minimum_ev_r": policy.minimum_ev_r,
        "expected_cost_r": policy.expected_cost_r,
        "rr_schedule": policy.rr_schedule,
        "setup_gate": policy.setup_gate,
        "cost_scenario": policy.cost_scenario,
        "probability_column": policy.probability_column,
        "moneyness_variant": str(policy.moneyness_variant).upper(),
        "option_calibrated_scored_rows": calibration_numerator,
        "scored_rows": calibration_denominator,
        "option_hit_calibration_coverage": (
            calibration_numerator / calibration_denominator
            if calibration_denominator
            else np.nan
        ),
        "policy_signals": signal_count,
        "counterfactual_available_signals": available_count,
        "counterfactual_coverage": coverage,
        "accepted_trades": int(len(accepted)),
        "accepted_sessions": sessions,
        "validation_sessions": int(len(validation_dates)),
        "mean_session_net_r": mean_session_r,
        "validation_sharpe": validation_sharpe,
        "total_net_r": float(accepted["stressed_net_r"].sum()),
        "total_net_pnl_rupees": float(
            accepted["stressed_net_pnl_rupees"].sum()
        ),
        "max_drawdown_pct": float(replay.summary["max_drawdown_pct"]),
        "qualified": bool(qualified),
    }


def select_policy_on_validation(
    validation: pd.DataFrame,
    policies: Sequence[MoverReplayPolicy],
    *,
    portfolio_config: PortfolioReplayConfig,
    search_config: PolicySearchConfig,
    calibration_bank: OptionHitCalibrationBank,
) -> tuple[MoverReplayPolicy | None, pd.DataFrame]:
    """Evaluate policies on validation rows only and optionally abstain."""

    if not policies:
        raise ValueError("at least one policy is required")
    records: list[dict[str, Any]] = []
    calibrated_row_cache: dict[tuple[str, str, str], pd.DataFrame] = {}
    preparation_cache: dict[tuple[Any, ...], pd.DataFrame] = {}
    maximum_top_k: dict[tuple[Any, ...], int] = {}
    for policy in policies:
        preparation_key = (
            policy.probability_column,
            policy.setup_gate,
            str(policy.moneyness_variant).upper(),
            policy.rr_schedule,
            float(policy.probability_threshold),
            float(policy.minimum_ev_r),
            float(policy.expected_cost_r),
            policy.cost_scenario,
        )
        maximum_top_k[preparation_key] = max(
            maximum_top_k.get(preparation_key, 0),
            int(policy.top_k),
        )
    for policy in policies:
        calibration_key = (
            policy.probability_column,
            policy.setup_gate,
            str(policy.moneyness_variant).upper(),
        )
        if calibration_key not in calibrated_row_cache:
            calibrated_row_cache[calibration_key] = calibration_bank.apply(
                validation,
                probability_column=policy.probability_column,
                setup_gate=policy.setup_gate,
                moneyness_variant=policy.moneyness_variant,
            )
        preparation_key = (
            policy.probability_column,
            policy.setup_gate,
            str(policy.moneyness_variant).upper(),
            policy.rr_schedule,
            float(policy.probability_threshold),
            float(policy.minimum_ev_r),
            float(policy.expected_cost_r),
            policy.cost_scenario,
        )
        if preparation_key not in preparation_cache:
            base_policy = replace(
                policy,
                top_k=maximum_top_k[preparation_key],
            )
            preparation_cache[preparation_key] = prepare_policy_rows(
                calibrated_row_cache[calibration_key],
                base_policy,
            )
        prepared = _prepared_for_top_k(
            preparation_cache[preparation_key],
            policy,
        )
        replay_rows = _replay_frame(prepared)
        replay = replay_candidate_portfolio(
            replay_rows,
            config=_capacity_only_config(portfolio_config),
            include_daily_metrics=False,
        )
        records.append(
            _policy_metrics(
                prepared,
                replay,
                policy,
                search_config,
            )
        )
    leaderboard = pd.DataFrame(records)
    eligible = leaderboard[leaderboard["qualified"]].sort_values(
        [
            "mean_session_net_r",
            "max_drawdown_pct",
            "accepted_sessions",
            "policy_id",
        ],
        ascending=[False, True, False, True],
        kind="mergesort",
    )
    leaderboard["selected"] = False
    if eligible.empty:
        if not search_config.allow_abstain:
            raise ValueError("no validation policy satisfies minimum requirements")
        abstain = {
            "policy_id": "ABSTAIN",
            "probability_threshold": np.nan,
            "top_k": 0,
            "minimum_ev_r": np.nan,
            "expected_cost_r": np.nan,
            "rr_schedule": "none",
            "setup_gate": "none",
            "cost_scenario": "none",
            "probability_column": "none",
            "moneyness_variant": "none",
            "option_calibrated_scored_rows": 0,
            "scored_rows": int(
                validation["score_status"].eq("scored").sum()
            ),
            "option_hit_calibration_coverage": 0.0,
            "policy_signals": 0,
            "counterfactual_available_signals": 0,
            "counterfactual_coverage": np.nan,
            "accepted_trades": 0,
            "accepted_sessions": 0,
            "validation_sessions": int(
                pd.to_datetime(validation["date"], errors="coerce")
                .dropna()
                .dt.normalize()
                .nunique()
            ),
            "mean_session_net_r": 0.0,
            "validation_sharpe": np.nan,
            "total_net_r": 0.0,
            "total_net_pnl_rupees": 0.0,
            "max_drawdown_pct": 0.0,
            "qualified": True,
            "selected": True,
        }
        leaderboard = pd.concat(
            [leaderboard, pd.DataFrame([abstain])], ignore_index=True
        )
        return None, leaderboard
    chosen_id = str(eligible.iloc[0]["policy_id"])
    leaderboard.loc[leaderboard["policy_id"].eq(chosen_id), "selected"] = True
    chosen = next(policy for policy in policies if policy.policy_id == chosen_id)
    return chosen, leaderboard


def _empty_replay_rows() -> pd.DataFrame:
    return pd.DataFrame(
        columns=[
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
        ]
    )


def _forced_abstain_leaderboard(
    validation: pd.DataFrame,
    *,
    reason: str,
) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "policy_id": "ABSTAIN",
                "probability_threshold": np.nan,
                "top_k": 0,
                "minimum_ev_r": np.nan,
                "expected_cost_r": np.nan,
                "rr_schedule": "none",
                "setup_gate": "none",
                "cost_scenario": "none",
                "probability_column": "none",
                "moneyness_variant": "none",
                "option_calibrated_scored_rows": 0,
                "scored_rows": int(
                    validation["score_status"].eq("scored").sum()
                ),
                "option_hit_calibration_coverage": 0.0,
                "policy_signals": 0,
                "counterfactual_available_signals": 0,
                "counterfactual_coverage": np.nan,
                "accepted_trades": 0,
                "accepted_sessions": 0,
                "validation_sessions": int(
                    pd.to_datetime(validation["date"], errors="coerce")
                    .dropna()
                    .dt.normalize()
                    .nunique()
                ),
                "mean_session_net_r": 0.0,
                "validation_sharpe": np.nan,
                "total_net_r": 0.0,
                "total_net_pnl_rupees": 0.0,
                "max_drawdown_pct": 0.0,
                "qualified": True,
                "selected": True,
                "abstain_reason": reason,
            }
        ]
    )


def _breakdown(frame: pd.DataFrame, column: str) -> pd.DataFrame:
    columns = [
        column,
        "candidates",
        "scored_candidates",
        "policy_signals",
        "counterfactual_available",
        "portfolio_accepted",
        "rejected",
        "capacity_rejected",
        "signal_counterfactual_coverage",
        "accepted_net_r",
        "accepted_net_pnl_rupees",
        "accepted_win_rate",
        "all_available_mean_net_r",
    ]
    if frame.empty or column not in frame:
        return pd.DataFrame(columns=columns)
    rows = []
    for key, group in frame.groupby(column, dropna=False, sort=True):
        signal_count = int(group["policy_signal"].sum())
        signal_available = int(
            (
                group["policy_signal"]
                & group["counterfactual_available"]
            ).sum()
        )
        accepted = group[group["portfolio_accepted"]]
        available = group[group["counterfactual_available"]]
        rows.append(
            {
                column: key,
                "candidates": int(len(group)),
                "scored_candidates": int(group["score_status"].eq("scored").sum()),
                "policy_signals": signal_count,
                "counterfactual_available": int(
                    group["counterfactual_available"].sum()
                ),
                "portfolio_accepted": int(len(accepted)),
                "rejected": int((~group["portfolio_accepted"]).sum()),
                "capacity_rejected": int(
                    group["final_reason"].isin(CAPACITY_REASONS).sum()
                ),
                "signal_counterfactual_coverage": (
                    signal_available / signal_count
                    if signal_count
                    else float("nan")
                ),
                "accepted_net_r": float(
                    accepted["portfolio_net_r"].sum()
                ),
                "accepted_net_pnl_rupees": float(
                    accepted["portfolio_net_pnl_rupees"].sum()
                ),
                "accepted_win_rate": (
                    float((accepted["portfolio_net_r"] > 0).mean())
                    if len(accepted)
                    else float("nan")
                ),
                "all_available_mean_net_r": (
                    float(available["counterfactual_net_r"].mean())
                    if len(available)
                    else float("nan")
                ),
            }
        )
    return pd.DataFrame(rows, columns=columns)


def session_block_bootstrap_ci(
    accepted: pd.DataFrame,
    *,
    all_sessions: Sequence[object] | None = None,
    samples: int = 2_000,
    seed: int = 73,
    confidence: float = 0.95,
) -> pd.DataFrame:
    """Session-block bootstrap confidence intervals for accepted test trades."""

    output_columns = [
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
    metrics = (
        "mean_session_net_r",
        "mean_session_pnl_rupees",
        "mean_trade_net_r",
        "win_rate",
    )
    if samples < 100:
        raise ValueError("bootstrap samples must be at least 100")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be in (0, 1)")
    declared_sessions = (
        pd.DatetimeIndex(pd.to_datetime(list(all_sessions))).normalize().unique()
        if all_sessions is not None
        else pd.DatetimeIndex([])
    )
    if accepted.empty:
        return pd.DataFrame(
            [
                {
                    "metric": metric,
                    "estimate": (
                        0.0
                        if metric
                        in {"mean_session_net_r", "mean_session_pnl_rupees"}
                        and len(declared_sessions)
                        else np.nan
                    ),
                    "ci_low": (
                        0.0
                        if metric
                        in {"mean_session_net_r", "mean_session_pnl_rupees"}
                        and len(declared_sessions)
                        else np.nan
                    ),
                    "ci_high": (
                        0.0
                        if metric
                        in {"mean_session_net_r", "mean_session_pnl_rupees"}
                        and len(declared_sessions)
                        else np.nan
                    ),
                    "confidence": confidence,
                    "bootstrap_samples": 0,
                    "sessions": len(declared_sessions),
                    "trades": 0,
                    "status": "no_trades",
                }
                for metric in metrics
            ],
            columns=output_columns,
        )
    work = accepted.copy()
    if work.empty:
        work["__session"] = pd.Series(dtype="datetime64[ns]")
    else:
        work["__session"] = pd.to_datetime(work["entry_time"]).dt.normalize()
    observed_sessions = pd.DatetimeIndex(
        work["__session"].dropna().unique()
    )
    sessions = sorted(set(observed_sessions) | set(declared_sessions))
    empty = work.iloc[0:0]
    groups = {
        session: work[work["__session"].eq(session)]
        if not work.empty
        else empty
        for session in sessions
    }

    def calculate(blocks: Iterable[pd.DataFrame]) -> dict[str, float]:
        pieces = list(blocks)
        session_r = np.array(
            [piece["stressed_net_r"].sum() for piece in pieces],
            dtype=float,
        )
        session_pnl = np.array(
            [piece["stressed_net_pnl_rupees"].sum() for piece in pieces],
            dtype=float,
        )
        traded = [piece for piece in pieces if not piece.empty]
        trade_r = (
            pd.concat(traded, ignore_index=True)["stressed_net_r"].to_numpy(
                dtype=float
            )
            if traded
            else np.array([], dtype=float)
        )
        return {
            "mean_session_net_r": float(np.mean(session_r)),
            "mean_session_pnl_rupees": float(np.mean(session_pnl)),
            "mean_trade_net_r": (
                float(np.mean(trade_r)) if len(trade_r) else np.nan
            ),
            "win_rate": (
                float(np.mean(trade_r > 0)) if len(trade_r) else np.nan
            ),
        }

    estimate = calculate(groups[session] for session in sessions)
    if len(sessions) < 2:
        return pd.DataFrame(
            [
                {
                    "metric": metric,
                    "estimate": estimate[metric],
                    "ci_low": np.nan,
                    "ci_high": np.nan,
                    "confidence": confidence,
                    "bootstrap_samples": 0,
                    "sessions": len(sessions),
                    "trades": len(work),
                    "status": "insufficient_sessions",
                }
                for metric in metrics
            ],
            columns=output_columns,
        )
    rng = np.random.default_rng(seed)
    distribution = {metric: np.empty(samples) for metric in metrics}
    for number in range(samples):
        positions = rng.integers(0, len(sessions), size=len(sessions))
        values = calculate(groups[sessions[position]] for position in positions)
        for metric in metrics:
            distribution[metric][number] = values[metric]
    alpha = (1.0 - confidence) / 2.0
    rows = []
    for metric in metrics:
        rows.append(
            {
                "metric": metric,
                "estimate": estimate[metric],
                "ci_low": float(np.nanquantile(distribution[metric], alpha)),
                "ci_high": float(
                    np.nanquantile(distribution[metric], 1.0 - alpha)
                ),
                "confidence": confidence,
                "bootstrap_samples": samples,
                "sessions": len(sessions),
                "trades": len(work),
                "status": "ok",
            }
        )
    return pd.DataFrame(rows, columns=output_columns)


def _cost_stress(accepted: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "scenario",
        "trades",
        "total_net_r",
        "mean_net_r",
        "total_net_pnl_rupees",
        "win_rate",
    ]
    if accepted.empty:
        return pd.DataFrame(columns=columns)
    scenario_columns = {
        "base": "counterfactual_base_net_r",
        "1p5x": "counterfactual_1p5x_net_r",
        "2x": "counterfactual_2x_net_r",
        "tick_stress": "counterfactual_tick_stress_net_r",
    }
    rows = []
    for scenario, column in scenario_columns.items():
        values = pd.to_numeric(accepted[column], errors="coerce")
        valid = values.notna()
        pnl = values[valid] * accepted.loc[valid, "risk_rupees"]
        rows.append(
            {
                "scenario": scenario,
                "trades": int(valid.sum()),
                "total_net_r": float(values[valid].sum()),
                "mean_net_r": (
                    float(values[valid].mean()) if valid.any() else np.nan
                ),
                "total_net_pnl_rupees": float(pnl.sum()),
                "win_rate": (
                    float((values[valid] > 0).mean()) if valid.any() else np.nan
                ),
            }
        )
    return pd.DataFrame(rows, columns=columns)


def individual_setup_counterfactuals(test_rows: pd.DataFrame) -> pd.DataFrame:
    """Long-form 1R–4R outcomes for every test setup, selected or rejected."""

    pieces: list[pd.DataFrame] = []
    for target in (1, 2, 3, 4):
        piece = pd.DataFrame(
            {
                "evaluation_fold": test_rows["evaluation_fold"],
                "date": test_rows["date"],
                "checkpoint": test_rows["checkpoint"],
                "option_candidate_id": test_rows["option_candidate_id"],
                "symbol": test_rows["symbol"],
                "setup": test_rows["setup"],
                "moneyness_variant": test_rows["moneyness_variant"],
                "direction_aligned": test_rows["direction_aligned"],
                "target_r": target,
                "label_eligible": test_rows[
                    "eligible_for_model_selection"
                ].fillna(False),
                "failure_reason": test_rows["failure_reason"],
                "resolved": test_rows.get(
                    _target_label_column(target, "resolved"),
                    pd.Series(False, index=test_rows.index),
                ).fillna(False),
                "base_net_r": pd.to_numeric(
                    test_rows.get(
                        _target_label_column(target, "base_net_r"),
                        pd.Series(np.nan, index=test_rows.index),
                    ),
                    errors="coerce",
                ),
                "net_1p5x_r": pd.to_numeric(
                    test_rows.get(
                        _target_label_column(target, "net_1p5x_r"),
                        pd.Series(np.nan, index=test_rows.index),
                    ),
                    errors="coerce",
                ),
                "net_2x_r": pd.to_numeric(
                    test_rows.get(
                        _target_label_column(target, "net_2x_r"),
                        pd.Series(np.nan, index=test_rows.index),
                    ),
                    errors="coerce",
                ),
                "tick_stress_net_r": pd.to_numeric(
                    test_rows.get(
                        _target_label_column(target, "tick_stress_net_r"),
                        pd.Series(np.nan, index=test_rows.index),
                    ),
                    errors="coerce",
                ),
            }
        )
        setup = piece["setup"].fillna("").astype(str).str.lower()
        piece["non_tradeable_opposing_diagnostic"] = (
            piece["direction_aligned"].eq(False)
            | setup.eq("exhaustion_reversal")
        )
        piece["ever_policy_selected"] = test_rows["policy_signal"].to_numpy()
        frozen_target = pd.to_numeric(
            test_rows["target_r"], errors="coerce"
        ).eq(target)
        piece["was_frozen_policy_target"] = (
            test_rows["policy_signal"] & frozen_target
        ).to_numpy()
        piece["portfolio_accepted_at_this_target"] = (
            test_rows["portfolio_accepted"] & frozen_target
        ).to_numpy()
        pieces.append(piece)
    return pd.concat(pieces, ignore_index=True)


def all_candidate_selection_attribution(
    test_rows: pd.DataFrame,
) -> pd.DataFrame:
    """Explain every outer-test candidate, including missed winners.

    This is deliberately post-selection diagnostics.  Realised outcomes label
    selection successes and errors but never feed back into rank or policy
    choice.
    """

    required = {
        "evaluation_fold",
        "date",
        "checkpoint",
        "option_candidate_id",
        "symbol",
        "setup",
        "moneyness_variant",
        "score_status",
        "policy_signal",
        "portfolio_accepted",
        "counterfactual_available",
        "counterfactual_net_r",
        "selection_rank",
        "final_reason",
    }
    missing = required.difference(test_rows.columns)
    if missing:
        raise ValueError(
            "selection attribution lacks test diagnostic columns: "
            f"{sorted(missing)}"
        )
    passthrough = [
        column
        for column in (
            "evaluation_fold",
            "date",
            "checkpoint",
            "matched_checkpoint_candidate_id",
            "matched_checkpoint_time",
            "checkpoint_join_status",
            "checkpoint_score_age_minutes",
            "option_candidate_id",
            "symbol",
            "setup",
            "moneyness_variant",
            "score_status",
            "source_prediction_score_status",
            "directional_probability_for_policy",
            "probability_for_policy",
            "calibrated_probability",
            "calibrated_ev_r",
            "selection_rank",
            "target_r",
            "rr_schedule",
            "setup_gate",
            "moneyness_policy",
            "policy_gate_reason",
            "policy_signal",
            "counterfactual_reason",
            "counterfactual_available",
            "counterfactual_net_r",
            "portfolio_accepted",
            "portfolio_net_r",
            "final_reason",
        )
        if column in test_rows
    ]
    out = test_rows[passthrough].copy()
    setup = out["setup"].fillna("").astype(str).str.lower()
    out["exhaustion_reversal_diagnostic"] = setup.eq(
        "exhaustion_reversal"
    )
    aligned = test_rows.get(
        "direction_aligned",
        pd.Series(pd.NA, index=test_rows.index),
    )
    out["opposing_direction_diagnostic"] = (
        aligned.eq(False).fillna(False)
        | out["exhaustion_reversal_diagnostic"]
    )
    available = out["counterfactual_available"].fillna(False).astype(bool)
    realised = pd.to_numeric(
        out["counterfactual_net_r"], errors="coerce"
    )
    winner = available & realised.gt(0)
    nonwinner = available & realised.le(0)
    selected = out["policy_signal"].fillna(False).astype(bool)
    out["realized_outcome"] = np.select(
        [winner, nonwinner],
        ["winner", "nonwinner"],
        default="unresolved",
    )
    out["missed_winner"] = ~selected & winner
    out["selected_winner"] = selected & winner
    out["selected_nonwinner"] = selected & nonwinner
    out["selected_unresolved"] = selected & ~available
    out["correctly_rejected_nonwinner"] = ~selected & nonwinner
    out["rejected_unresolved"] = ~selected & ~available
    out["best_directional_rank_in_checkpoint"] = pd.to_numeric(
        out["selection_rank"], errors="coerce"
    ).eq(1)
    out["best_ranked_underperformed"] = (
        out["best_directional_rank_in_checkpoint"] & nonwinner
    )
    out["selection_attribution"] = np.select(
        [
            out["exhaustion_reversal_diagnostic"],
            out["selected_winner"],
            out["selected_nonwinner"],
            out["selected_unresolved"],
            out["missed_winner"],
            out["correctly_rejected_nonwinner"],
        ],
        [
            "exhaustion_reversal_diagnostic",
            "selected_winner",
            "selected_nonwinner",
            "selected_unresolved",
            "missed_winner",
            "correctly_rejected_nonwinner",
        ],
        default="rejected_unresolved",
    )
    out["selection_explanation"] = out["final_reason"].fillna(
        "reason_unavailable"
    )
    out.loc[
        out["selected_winner"], "selection_explanation"
    ] = "selected_and_realized_positive_net_r"
    out.loc[
        out["selected_nonwinner"], "selection_explanation"
    ] = "selected_but_realized_nonpositive_net_r"
    out.loc[
        out["selected_unresolved"], "selection_explanation"
    ] = out.loc[
        out["selected_unresolved"], "counterfactual_reason"
    ].fillna("selected_counterfactual_unresolved")
    out["post_selection_outcomes_used_for_ranking"] = False
    return out


def deflated_probabilistic_sharpe(
    *,
    test_session_net_r: pd.Series,
    validation_trial_sharpes: pd.Series,
    policy_variants_tried: int,
    policy_evaluations_tried: int,
) -> dict[str, Any]:
    """Return PSR and a Deflated-Sharpe-style multiple-trial adjustment.

    The observed Sharpe is the unannualised mean/std of complete outer-test
    session net-R, including zero-trade sessions.  The expected-best benchmark
    follows Bailey and Lopez de Prado's Euler-Mascheroni approximation, using
    the cross-policy dispersion of validation Sharpe estimates.  No test return
    is used to count, select, or estimate the competing policy trials.
    """

    values = pd.to_numeric(test_session_net_r, errors="coerce").dropna()
    trial_sharpes = pd.to_numeric(
        validation_trial_sharpes, errors="coerce"
    ).dropna()
    result: dict[str, Any] = {
        "status": "unavailable",
        "unavailable_reason": None,
        "probabilistic_sharpe_status": "unavailable",
        "deflated_sharpe_status": "unavailable",
        "policy_variants_tried": int(policy_variants_tried),
        "policy_evaluations_tried": int(policy_evaluations_tried),
        "finite_validation_trial_sharpes": int(len(trial_sharpes)),
        "test_sessions": int(len(values)),
        "observed_test_sharpe_unannualized": np.nan,
        "probabilistic_sharpe_vs_zero": np.nan,
        "expected_max_validation_sharpe": np.nan,
        "deflated_sharpe_probability": np.nan,
        "test_skew": np.nan,
        "test_non_excess_kurtosis": np.nan,
        "validation_trial_sharpe_std": np.nan,
    }
    if len(values) < 3:
        result["unavailable_reason"] = "fewer_than_three_outer_test_sessions"
        return result
    test_std = float(values.std(ddof=1))
    if not np.isfinite(test_std) or test_std <= 0:
        result["unavailable_reason"] = "zero_or_invalid_test_session_variance"
        return result
    observed = float(values.mean() / test_std)
    test_skew = float(skew(values.to_numpy(dtype=float), bias=False))
    test_kurtosis = float(
        kurtosis(values.to_numpy(dtype=float), fisher=False, bias=False)
    )
    if not np.isfinite(test_skew):
        test_skew = 0.0
    if not np.isfinite(test_kurtosis):
        test_kurtosis = 3.0
    denominator_squared = (
        1.0
        - test_skew * observed
        + ((test_kurtosis - 1.0) / 4.0) * observed**2
    )
    if not np.isfinite(denominator_squared) or denominator_squared <= 0:
        result["unavailable_reason"] = (
            "probabilistic_sharpe_denominator_not_positive"
        )
        return result
    scale = np.sqrt(len(values) - 1.0) / np.sqrt(denominator_squared)
    result.update(
        {
            "status": "psr_only",
            "probabilistic_sharpe_status": "available",
            "observed_test_sharpe_unannualized": observed,
            "probabilistic_sharpe_vs_zero": float(
                norm.cdf(observed * scale)
            ),
            "test_skew": test_skew,
            "test_non_excess_kurtosis": test_kurtosis,
        }
    )
    if policy_variants_tried < 2:
        result["unavailable_reason"] = "fewer_than_two_policy_variants"
        return result
    if len(trial_sharpes) < 2:
        result["unavailable_reason"] = (
            "fewer_than_two_finite_validation_trial_sharpes"
        )
        return result
    trial_std = float(trial_sharpes.std(ddof=1))
    if not np.isfinite(trial_std) or trial_std <= 0:
        result["unavailable_reason"] = (
            "zero_or_invalid_validation_trial_sharpe_dispersion"
        )
        return result
    gamma = 0.5772156649015329
    trials = int(policy_variants_tried)
    expected_max = trial_std * (
        (1.0 - gamma) * norm.ppf(1.0 - 1.0 / trials)
        + gamma * norm.ppf(1.0 - 1.0 / (trials * np.e))
    )
    result.update(
        {
            "status": "available",
            "unavailable_reason": None,
            "deflated_sharpe_status": "available",
            "expected_max_validation_sharpe": float(expected_max),
            "deflated_sharpe_probability": float(
                norm.cdf((observed - expected_max) * scale)
            ),
            "validation_trial_sharpe_std": trial_std,
        }
    )
    return result


def evaluate_historical_promotion_gates(
    *,
    promotion_config: PromotionGateConfig,
    input_scope_verified: bool,
    cost_stress_diagnostics: pd.DataFrame,
    bootstrap_ci: pd.DataFrame,
    signal_counterfactual_coverage: float,
    fold_policies: pd.DataFrame,
    validation_partition_audit: pd.DataFrame,
    search_adjusted_sharpe: dict[str, Any],
    portfolio: PortfolioReplayResult,
    trade_cadence_by_session: pd.DataFrame,
    forecast_stale_leak_count: int,
) -> pd.DataFrame:
    """Return a frozen, machine-readable historical-to-shadow gate table."""

    records: list[dict[str, Any]] = []

    def add_numeric(
        gate: str,
        observed: float,
        threshold: float,
        comparator: str,
        passed: bool,
        *,
        detail: str,
    ) -> None:
        records.append(
            {
                "gate": gate,
                "passed": bool(passed),
                "observed_numeric": (
                    float(observed) if np.isfinite(observed) else np.nan
                ),
                "observed_text": "",
                "threshold_numeric": float(threshold),
                "comparator": comparator,
                "detail": detail,
            }
        )

    def add_status(
        gate: str,
        observed: object,
        expected: str,
        passed: bool,
        *,
        detail: str,
    ) -> None:
        records.append(
            {
                "gate": gate,
                "passed": bool(passed),
                "observed_numeric": np.nan,
                "observed_text": str(observed),
                "threshold_numeric": np.nan,
                "comparator": f"== {expected}",
                "detail": detail,
            }
        )

    def stress_value(scenario: str, column: str) -> float:
        match = cost_stress_diagnostics[
            cost_stress_diagnostics["scenario"].eq(scenario)
        ]
        return (
            float(match.iloc[0][column])
            if len(match)
            else float("nan")
        )

    base_net_r = stress_value("base", "total_net_r")
    base_net_pnl = stress_value("base", "total_net_pnl_rupees")
    tick_net_r = stress_value("tick_stress", "total_net_r")
    add_numeric(
        "base_cost_total_net_r_positive",
        base_net_r,
        0.0,
        ">",
        np.isfinite(base_net_r) and base_net_r > 0.0,
        detail="Accepted outer-test trades remain positive after base costs.",
    )
    add_numeric(
        "base_cost_total_net_pnl_positive",
        base_net_pnl,
        0.0,
        ">",
        np.isfinite(base_net_pnl) and base_net_pnl > 0.0,
        detail="Accepted outer-test rupee P&L remains positive after base costs.",
    )
    add_numeric(
        "tick_stress_total_net_r_positive",
        tick_net_r,
        0.0,
        ">",
        np.isfinite(tick_net_r) and tick_net_r > 0.0,
        detail="The preregistered conservative execution stress remains positive.",
    )
    bootstrap_row = bootstrap_ci[
        bootstrap_ci["metric"].eq("mean_session_net_r")
    ]
    bootstrap_low = (
        float(bootstrap_row.iloc[0]["ci_low"])
        if len(bootstrap_row)
        else np.nan
    )
    bootstrap_status = (
        str(bootstrap_row.iloc[0]["status"])
        if len(bootstrap_row)
        else "missing"
    )
    bootstrap_threshold = (
        promotion_config.minimum_bootstrap_mean_session_net_r_ci_low
    )
    add_numeric(
        "session_bootstrap_mean_net_r_ci_low_positive",
        bootstrap_low,
        bootstrap_threshold,
        ">",
        bootstrap_status == "ok"
        and np.isfinite(bootstrap_low)
        and bootstrap_low > bootstrap_threshold,
        detail=(
            "Session-block bootstrap includes zero-trade sessions; its lower "
            "confidence bound must be strictly positive."
        ),
    )
    coverage_threshold = (
        promotion_config.minimum_signal_counterfactual_coverage
    )
    add_numeric(
        "signal_option_label_coverage",
        signal_counterfactual_coverage,
        coverage_threshold,
        ">=",
        np.isfinite(signal_counterfactual_coverage)
        and signal_counterfactual_coverage >= coverage_threshold,
        detail="Frozen policy signals need resolved fixed-strike option outcomes.",
    )
    add_status(
        "input_full_history_scope_verified",
        input_scope_verified,
        "True",
        bool(input_scope_verified),
        detail=(
            "The CLI audit must verify uncapped full-history predictions and "
            "ATM/ITM1 option labels."
        ),
    )
    add_numeric(
        "forecast_stale_setup_rejection",
        float(forecast_stale_leak_count),
        0.0,
        "==",
        int(forecast_stale_leak_count) == 0,
        detail=(
            "Every setup after decision_time+horizon must remain unscored, "
            "unselected, and untraded."
        ),
    )
    add_status(
        "outer_test_fold_overlap_check",
        "passed",
        "passed",
        True,
        detail=(
            "The replay raises before evaluation if a test candidate or test "
            "session overlaps outer folds."
        ),
    )
    partition_ok = (
        len(validation_partition_audit) > 0
        and validation_partition_audit["partition_status"].eq("ok").all()
    )
    add_status(
        "validation_chronological_partition",
        "passed" if partition_ok else "failed",
        "passed",
        partition_ok,
        detail=(
            "Target calibration sessions must strictly precede policy-selection "
            "sessions in every fold."
        ),
    )
    fold_count = int(len(fold_policies))
    selected_folds = int(
        fold_policies["status"].eq("frozen_on_test").sum()
    )
    selected_fraction = selected_folds / fold_count if fold_count else np.nan
    add_numeric(
        "validation_selected_fold_fraction",
        selected_fraction,
        promotion_config.minimum_selected_fold_fraction,
        ">=",
        np.isfinite(selected_fraction)
        and selected_fraction
        >= promotion_config.minimum_selected_fold_fraction,
        detail="Every outer fold must freeze a qualified validation policy.",
    )
    dsr_probability = float(
        search_adjusted_sharpe.get(
            "deflated_sharpe_probability", np.nan
        )
    )
    dsr_threshold = promotion_config.minimum_deflated_sharpe_probability
    add_numeric(
        "downstream_deflated_sharpe_probability",
        dsr_probability,
        dsr_threshold,
        ">=",
        search_adjusted_sharpe.get("deflated_sharpe_status") == "available"
        and np.isfinite(dsr_probability)
        and dsr_probability >= dsr_threshold,
        detail="Downstream policy-grid multiple testing must be deflated.",
    )
    global_search_status = search_adjusted_sharpe.get(
        "global_search_adjustment_status", "unavailable"
    )
    add_status(
        "global_trial_inventory_search_adjustment",
        global_search_status,
        "available",
        global_search_status == "available",
        detail=(
            "Upstream direction-model trials must be included before any "
            "historical result can promote."
        ),
    )
    global_probability = float(
        search_adjusted_sharpe.get(
            "global_search_adjusted_probability", np.nan
        )
    )
    add_numeric(
        "global_search_adjusted_probability",
        global_probability,
        dsr_threshold,
        ">=",
        global_search_status == "available"
        and np.isfinite(global_probability)
        and global_probability >= dsr_threshold,
        detail=(
            "The combined upstream x downstream family must pass both the "
            "combined-trial Deflated-Sharpe and Bonferroni PSR corrections."
        ),
    )
    drawdown = float(portfolio.summary.get("max_drawdown_pct", np.nan))
    add_numeric(
        "maximum_drawdown_pct",
        drawdown,
        promotion_config.maximum_drawdown_pct,
        "<=",
        np.isfinite(drawdown)
        and drawdown <= promotion_config.maximum_drawdown_pct,
        detail="Catastrophic historical drawdown is disqualifying.",
    )
    accepted_trades = int(len(portfolio.accepted))
    add_numeric(
        "minimum_outer_test_trades",
        float(accepted_trades),
        float(promotion_config.minimum_outer_test_trades),
        ">=",
        accepted_trades >= promotion_config.minimum_outer_test_trades,
        detail="A minimum trade sample is required for inference.",
    )
    traded_sessions = int(
        trade_cadence_by_session["accepted_trades"].gt(0).sum()
    )
    add_numeric(
        "minimum_outer_test_traded_sessions",
        float(traded_sessions),
        float(promotion_config.minimum_outer_test_traded_sessions),
        ">=",
        traded_sessions
        >= promotion_config.minimum_outer_test_traded_sessions,
        detail="Accepted trades must span enough independent NSE sessions.",
    )
    total_sessions = int(len(trade_cadence_by_session))
    add_numeric(
        "minimum_outer_test_sessions",
        float(total_sessions),
        float(promotion_config.minimum_outer_test_sessions),
        ">=",
        total_sessions >= promotion_config.minimum_outer_test_sessions,
        detail="The complete outer-test window must cover enough sessions.",
    )
    cadence_coverage = (
        float(trade_cadence_by_session["cadence_met"].mean())
        if total_sessions
        else np.nan
    )
    add_numeric(
        "minimum_daily_trade_cadence",
        cadence_coverage,
        promotion_config.minimum_cadence_session_coverage,
        ">=",
        np.isfinite(cadence_coverage)
        and cadence_coverage
        >= promotion_config.minimum_cadence_session_coverage,
        detail=(
            "The user-required minimum accepted trades/day is audited without "
            "forcing a low-EV trade."
        ),
    )
    return pd.DataFrame(records)


def run_historical_mover_replay(
    predictions: pd.DataFrame,
    labels: pd.DataFrame,
    *,
    policies: Sequence[MoverReplayPolicy],
    portfolio_config: PortfolioReplayConfig | None = None,
    search_config: PolicySearchConfig | None = None,
    join_columns: Sequence[str] = ("candidate_id",),
    bootstrap_samples: int = 2_000,
    bootstrap_seed: int = 73,
    minimum_required_daily_trades: int = 3,
    promotion_config: PromotionGateConfig | None = None,
    input_scope_verified: bool = False,
    global_trial_inventory: dict[str, Any] | None = None,
) -> HistoricalMoverReplayResult:
    """Run nested validation selection and one combined outer-test replay."""

    portfolio_config = portfolio_config or PortfolioReplayConfig()
    search_config = search_config or PolicySearchConfig()
    promotion_config = promotion_config or DEFAULT_PROMOTION_GATE_CONFIG
    if (
        isinstance(minimum_required_daily_trades, bool)
        or minimum_required_daily_trades < 1
    ):
        raise ValueError("minimum_required_daily_trades must be positive")
    declared_prediction_grains = set(
        predictions.get(
            "prediction_source_grain",
            pd.Series(dtype="string"),
        )
        .dropna()
        .astype(str)
    )
    if len(declared_prediction_grains) > 1:
        raise ValueError("prediction artifact mixes source grains")
    if declared_prediction_grains:
        declared_grain = next(iter(declared_prediction_grains))
        if declared_grain not in {
            "checkpoint_candidate",
            "first_entry_episode",
        }:
            raise ValueError(
                f"unsupported prediction source grain: {declared_grain}"
            )
        checkpoint_prediction_mode = (
            declared_grain == "checkpoint_candidate"
        )
    else:
        # Backward-compatible inference for checkpoint artifacts created
        # before the explicit source-grain column was introduced.  A genuine
        # refreshed checkpoint artifact has repeated episode rows within a
        # fold/role; a first-entry episode artifact does not.
        checkpoint_prediction_mode = bool(
            "checkpoint_candidate_id" in predictions
            and "episode_id" in predictions
            and predictions.duplicated(
                ["evaluation_fold", "split_role", "episode_id"]
            ).any()
        )
    if checkpoint_prediction_mode:
        merged = merge_checkpoint_predictions_and_option_labels(
            predictions,
            labels,
        )
    else:
        merged = merge_direction_predictions_and_option_labels(
            predictions,
            labels,
            join_columns=join_columns,
        )
    prediction_rows = merged[merged["merge_status"].isin(["both", "left_only"])]
    roles = set(prediction_rows["split_role"].dropna().astype(str))
    if not {"validation", "test"}.issubset(roles):
        raise ValueError(
            "prediction artifact must contain row-level validation and test "
            "predictions; tuning on outer-test rows is forbidden"
        )
    fold_values = (
        pd.to_numeric(prediction_rows["evaluation_fold"], errors="coerce")
        .dropna()
        .astype(int)
        .sort_values()
        .unique()
    )
    if len(fold_values) == 0:
        raise ValueError("prediction artifact has no evaluation folds")
    outer_test_preview = prediction_rows[
        prediction_rows["split_role"].eq("test")
    ]
    option_test_ids = outer_test_preview[
        "option_candidate_id"
    ].dropna()
    missing_option_test_ids = outer_test_preview.loc[
        outer_test_preview["option_candidate_id"].isna(),
        "prediction_candidate_id",
    ].dropna()
    if (
        option_test_ids.duplicated().any()
        or missing_option_test_ids.duplicated().any()
    ):
        raise ValueError(
            "outer-test option candidates overlap across evaluation folds"
        )
    if outer_test_preview["date"].isna().any():
        raise ValueError("outer-test candidates contain an invalid session date")
    test_date_fold_count = outer_test_preview.groupby(
        "date"
    )["evaluation_fold"].nunique()
    if test_date_fold_count.gt(1).any():
        raise ValueError(
            "outer-test sessions overlap across evaluation folds"
        )

    leaderboard_pieces: list[pd.DataFrame] = []
    fold_records: list[dict[str, Any]] = []
    test_pieces: list[pd.DataFrame] = []
    replay_pieces: list[pd.DataFrame] = []
    validation_partition_pieces: list[pd.DataFrame] = []
    option_calibration_pieces: list[pd.DataFrame] = []
    option_calibration_evaluation_pieces: list[pd.DataFrame] = []
    for fold in fold_values:
        fold_mask = pd.to_numeric(
            merged["evaluation_fold"], errors="coerce"
        ).eq(fold)
        validation = merged[
            fold_mask & merged["split_role"].eq("validation")
        ].copy()
        test = merged[
            fold_mask & merged["split_role"].eq("test")
        ].copy()
        if validation.empty or test.empty:
            raise ValueError(f"fold {fold} lacks validation or test rows")
        (
            target_calibration,
            policy_selection,
            partition_audit,
            partition_details,
        ) = split_validation_for_option_calibration(
            validation,
            search_config=search_config,
        )
        partition_audit["evaluation_fold"] = int(fold)
        validation_partition_pieces.append(partition_audit)
        calibration_bank, calibration_audit = (
            fit_option_hit_calibration_bank(
                target_calibration,
                policies=policies,
                search_config=search_config,
                evaluation_fold=int(fold),
            )
        )
        for key, value in partition_details.items():
            calibration_audit[f"partition_{key}"] = value
        option_calibration_pieces.append(calibration_audit)
        option_calibration_evaluation_pieces.extend(
            [
                evaluate_option_hit_calibration(
                    policy_selection,
                    calibration_bank=calibration_bank,
                    policies=policies,
                    evaluation_fold=int(fold),
                    evaluation_role="policy_selection",
                ),
                evaluate_option_hit_calibration(
                    test,
                    calibration_bank=calibration_bank,
                    policies=policies,
                    evaluation_fold=int(fold),
                    evaluation_role="outer_test",
                ),
            ]
        )
        usable_policy_calibrations = sum(
            all(
                (
                    policy.probability_column,
                    policy.setup_gate,
                    str(policy.moneyness_variant).upper(),
                    target,
                )
                in calibration_bank.models
                for target in (1, 2, 3, 4)
            )
            for policy in policies
        )
        if partition_details["status"] != "ok":
            chosen = None
            fold_abstain_reason = str(partition_details["failure_reason"])
            leaderboard = _forced_abstain_leaderboard(
                policy_selection,
                reason=fold_abstain_reason,
            )
        elif usable_policy_calibrations == 0:
            chosen = None
            fold_abstain_reason = "option_hit_calibration_unavailable"
            leaderboard = _forced_abstain_leaderboard(
                policy_selection,
                reason=fold_abstain_reason,
            )
        else:
            chosen, leaderboard = select_policy_on_validation(
                policy_selection,
                policies,
                portfolio_config=portfolio_config,
                search_config=search_config,
                calibration_bank=calibration_bank,
            )
            fold_abstain_reason = (
                "no_qualified_policy" if chosen is None else None
            )
        leaderboard.insert(0, "evaluation_fold", int(fold))
        leaderboard_pieces.append(leaderboard)
        if chosen is None:
            diagnostics = test.copy()
            diagnostics["directional_probability_for_policy"] = np.nan
            diagnostics["probability_for_policy"] = np.nan
            diagnostics["calibrated_probability"] = np.nan
            diagnostics["calibrated_ev_r"] = np.nan
            for target in (1, 2, 3, 4):
                diagnostics[f"option_p_hit_{target}r"] = np.nan
                diagnostics[f"option_p_hit_{target}r_source"] = "unavailable"
            diagnostics[
                "option_hit_calibration_available_all_targets"
            ] = False
            diagnostics["option_hit_calibration_source"] = "unavailable"
            diagnostics["selection_rank"] = np.nan
            diagnostics["policy_gate_reason"] = "validation_abstain"
            diagnostics["policy_signal"] = False
            diagnostics["counterfactual_reason"] = "not_evaluated_after_abstain"
            diagnostics["counterfactual_available"] = False
            diagnostics["replay_eligible"] = False
            diagnostics["counterfactual_net_r"] = np.nan
            diagnostics["risk_rupees"] = np.nan
            diagnostics["target_exit_time"] = pd.NaT
            diagnostics["target_r"] = 0
            diagnostics["rr_schedule"] = "none"
            diagnostics["setup_gate"] = "none"
            diagnostics["moneyness_policy"] = "none"
            diagnostics["cost_scenario"] = "none"
            diagnostics["policy_id"] = "ABSTAIN"
            for column in (
                "counterfactual_base_net_r",
                "counterfactual_1p5x_net_r",
                "counterfactual_2x_net_r",
                "counterfactual_tick_stress_net_r",
            ):
                diagnostics[column] = np.nan
            diagnostics["final_reason"] = "validation_abstain"
            fold_records.append(
                {
                    "evaluation_fold": int(fold),
                    "policy_id": "ABSTAIN",
                    "status": "validation_abstain",
                    "moneyness_variant": "none",
                    "abstain_reason": fold_abstain_reason,
                    "target_calibration_sessions": partition_details[
                        "target_calibration_sessions"
                    ],
                    "policy_selection_sessions": partition_details[
                        "policy_selection_sessions"
                    ],
                }
            )
        else:
            diagnostics = prepare_policy_rows(
                test,
                chosen,
                calibration_bank=calibration_bank,
            )
            replay_pieces.append(_replay_frame(diagnostics))
            fold_records.append(
                {
                    "evaluation_fold": int(fold),
                    "policy_id": chosen.policy_id,
                    "status": "frozen_on_test",
                    "probability_threshold": chosen.probability_threshold,
                    "top_k": chosen.top_k,
                    "minimum_ev_r": chosen.minimum_ev_r,
                    "expected_cost_r": chosen.expected_cost_r,
                    "rr_schedule": chosen.rr_schedule,
                    "setup_gate": chosen.setup_gate,
                    "cost_scenario": chosen.cost_scenario,
                    "probability_column": chosen.probability_column,
                    "moneyness_variant": str(
                        chosen.moneyness_variant
                    ).upper(),
                    "target_calibration_sessions": partition_details[
                        "target_calibration_sessions"
                    ],
                    "policy_selection_sessions": partition_details[
                        "policy_selection_sessions"
                    ],
                }
            )
        test_pieces.append(diagnostics)

    policy_leaderboard = pd.concat(leaderboard_pieces, ignore_index=True)
    fold_policies = pd.DataFrame(fold_records)
    validation_partition_audit = pd.concat(
        validation_partition_pieces,
        ignore_index=True,
    )
    option_hit_calibration_audit = pd.concat(
        option_calibration_pieces,
        ignore_index=True,
    )
    option_hit_calibration_evaluation = pd.concat(
        option_calibration_evaluation_pieces,
        ignore_index=True,
    )
    test_diagnostics = pd.concat(test_pieces, ignore_index=True)
    replay_rows = (
        pd.concat(replay_pieces, ignore_index=True)
        if replay_pieces
        else _empty_replay_rows()
    )
    portfolio = replay_candidate_portfolio(
        replay_rows,
        config=_capacity_only_config(portfolio_config),
    )
    decision_lookup = (
        portfolio.decisions.set_index("candidate_id")
        if not portfolio.decisions.empty
        else pd.DataFrame()
    )
    test_diagnostics["replay_candidate_id"] = (
        test_diagnostics["evaluation_fold"].astype("Int64").astype(str)
        + "|"
        + test_diagnostics["split_role"].astype(str)
        + "|"
        + test_diagnostics["option_candidate_id"].astype(str)
    )
    test_diagnostics["portfolio_accepted"] = False
    test_diagnostics["portfolio_net_r"] = np.nan
    test_diagnostics["portfolio_net_pnl_rupees"] = np.nan
    if not portfolio.decisions.empty:
        ids = test_diagnostics["replay_candidate_id"]
        known = ids.isin(decision_lookup.index)
        test_diagnostics.loc[known, "portfolio_accepted"] = (
            ids[known].map(decision_lookup["accepted"]).astype(bool)
        )
        test_diagnostics.loc[known, "portfolio_net_r"] = ids[known].map(
            decision_lookup["stressed_net_r"]
        )
        test_diagnostics.loc[known, "portfolio_net_pnl_rupees"] = ids[
            known
        ].map(decision_lookup["stressed_net_pnl_rupees"])
        test_diagnostics.loc[known, "final_reason"] = ids[known].map(
            decision_lookup["decision_reason"]
        )

    test_selected = test_diagnostics[
        test_diagnostics["policy_signal"]
    ].copy()
    test_accepted = test_diagnostics[
        test_diagnostics["portfolio_accepted"]
    ].copy()
    test_rejected = test_diagnostics[
        ~test_diagnostics["portfolio_accepted"]
    ].copy()
    setup_counterfactuals = individual_setup_counterfactuals(
        test_diagnostics
    )
    selection_attribution = all_candidate_selection_attribution(
        test_diagnostics
    )
    stage_flags = {
        "outer_test_candidates": pd.Series(True, index=test_diagnostics.index),
        "model_scored": test_diagnostics["score_status"].eq("scored"),
        "policy_signals": test_diagnostics["policy_signal"],
        "signal_counterfactual_available": (
            test_diagnostics["policy_signal"]
            & test_diagnostics["counterfactual_available"]
        ),
        "portfolio_accepted": test_diagnostics["portfolio_accepted"],
    }
    stage_diagnostics = pd.DataFrame(
        [
            {
                "stage": name,
                "count": int(mask.sum()),
                "percent_of_test_candidates": (
                    float(mask.mean() * 100.0)
                    if len(test_diagnostics)
                    else np.nan
                ),
            }
            for name, mask in stage_flags.items()
        ]
    )
    reason_diagnostics = (
        test_diagnostics.groupby("final_reason", dropna=False)
        .size()
        .rename("count")
        .reset_index()
        .sort_values(["count", "final_reason"], ascending=[False, True])
        .reset_index(drop=True)
    )
    breakdowns = {
        "checkpoint": _breakdown(test_diagnostics, "checkpoint"),
        "session": _breakdown(test_diagnostics, "date"),
        "symbol": _breakdown(test_diagnostics, "symbol"),
        "setup": _breakdown(test_diagnostics, "setup"),
        "moneyness": _breakdown(
            test_diagnostics, "moneyness_variant"
        ),
    }
    test_dates = pd.DatetimeIndex(
        pd.to_datetime(test_diagnostics["date"], errors="coerce")
        .dropna()
        .unique()
    ).sort_values()
    accepted_trade_counts = (
        portfolio.accepted.assign(
            __session=pd.to_datetime(
                portfolio.accepted["entry_time"], errors="coerce"
            ).dt.normalize()
        )
        .groupby("__session")
        .size()
        if not portfolio.accepted.empty
        else pd.Series(dtype=int)
    )
    accepted_session_net_r_for_cadence = (
        portfolio.accepted.assign(
            __session=pd.to_datetime(
                portfolio.accepted["entry_time"], errors="coerce"
            ).dt.normalize()
        )
        .groupby("__session")["stressed_net_r"]
        .sum()
        if not portfolio.accepted.empty
        else pd.Series(dtype=float)
    )
    trade_cadence_by_session = pd.DataFrame(
        {
            "date": test_dates,
            "accepted_trades": accepted_trade_counts.reindex(
                test_dates, fill_value=0
            ).to_numpy(dtype=int),
            "accepted_net_r": accepted_session_net_r_for_cadence.reindex(
                test_dates, fill_value=0.0
            ).to_numpy(dtype=float),
        }
    )
    trade_cadence_by_session["required_minimum_trades"] = int(
        minimum_required_daily_trades
    )
    trade_cadence_by_session["cadence_met"] = trade_cadence_by_session[
        "accepted_trades"
    ].ge(minimum_required_daily_trades)
    trade_cadence_by_session["cadence_shortfall"] = (
        minimum_required_daily_trades
        - trade_cadence_by_session["accepted_trades"]
    ).clip(lower=0)
    bootstrap_ci = session_block_bootstrap_ci(
        portfolio.accepted,
        all_sessions=test_dates,
        samples=bootstrap_samples,
        seed=bootstrap_seed,
    )
    cost_stress_diagnostics = _cost_stress(portfolio.accepted)
    accepted_session_r = (
        portfolio.accepted.groupby(
            pd.to_datetime(portfolio.accepted["entry_time"]).dt.normalize()
        )["stressed_net_r"].sum()
        if not portfolio.accepted.empty
        else pd.Series(dtype=float)
    )
    test_session_r = accepted_session_r.reindex(test_dates, fill_value=0.0)
    policy_variants_tried = int(
        len({policy.policy_id for policy in policies})
    )
    policy_evaluations_tried = int(
        policy_leaderboard["policy_id"].ne("ABSTAIN").sum()
    )
    search_adjusted_sharpe = deflated_probabilistic_sharpe(
        test_session_net_r=test_session_r,
        validation_trial_sharpes=policy_leaderboard.loc[
            policy_leaderboard["policy_id"].ne("ABSTAIN"),
            "validation_sharpe",
        ],
        policy_variants_tried=policy_variants_tried,
        policy_evaluations_tried=policy_evaluations_tried,
    )
    (
        verified_global_inventory,
        global_inventory_valid,
        global_inventory_failure_reason,
    ) = validate_global_trial_inventory(
        global_trial_inventory,
        policies=policies,
        outer_folds=fold_values,
    )
    search_adjusted_sharpe["scope"] = "downstream_policy_grid"
    if global_inventory_valid:
        combined_trials = int(
            verified_global_inventory["combined_search_path_count"]
        )
        global_adjustment = deflated_probabilistic_sharpe(
            test_session_net_r=test_session_r,
            validation_trial_sharpes=policy_leaderboard.loc[
                policy_leaderboard["policy_id"].ne("ABSTAIN"),
                "validation_sharpe",
            ],
            policy_variants_tried=combined_trials,
            policy_evaluations_tried=(
                combined_trials * int(len(fold_values))
            ),
        )
        global_psr = float(
            global_adjustment.get(
                "probabilistic_sharpe_vs_zero", np.nan
            )
        )
        global_dsr = float(
            global_adjustment.get(
                "deflated_sharpe_probability", np.nan
            )
        )
        bonferroni_psr = (
            max(0.0, 1.0 - combined_trials * (1.0 - global_psr))
            if np.isfinite(global_psr)
            else np.nan
        )
        global_probability = (
            min(global_dsr, bonferroni_psr)
            if global_adjustment.get("deflated_sharpe_status")
            == "available"
            and np.isfinite(global_dsr)
            and np.isfinite(bonferroni_psr)
            else np.nan
        )
        global_status = (
            "available"
            if np.isfinite(global_probability)
            else "unavailable"
        )
        global_reason = (
            None
            if global_status == "available"
            else global_adjustment.get("unavailable_reason")
        )
        search_adjusted_sharpe.update(
            {
                "global_search_adjustment_status": global_status,
                "global_search_adjustment_unavailable_reason": (
                    global_reason
                ),
                "global_trial_inventory_sha256": (
                    verified_global_inventory["inventory_sha256"]
                ),
                "global_combined_search_path_count": combined_trials,
                "global_deflated_sharpe_probability": global_dsr,
                "global_bonferroni_psr_probability": bonferroni_psr,
                "global_search_adjusted_probability": (
                    global_probability
                ),
                "global_adjustment_method": (
                    "minimum of combined-trial Deflated-Sharpe probability "
                    "and Bonferroni family-wise PSR; unique upstream x "
                    "downstream hypotheses counted once"
                ),
            }
        )
    else:
        search_adjusted_sharpe.update(
            {
                "global_search_adjustment_status": "unavailable",
                "global_search_adjustment_unavailable_reason": (
                    global_inventory_failure_reason
                ),
                "global_trial_inventory_sha256": None,
                "global_combined_search_path_count": 0,
                "global_deflated_sharpe_probability": np.nan,
                "global_bonferroni_psr_probability": np.nan,
                "global_search_adjusted_probability": np.nan,
                "global_adjustment_method": (
                    "combined inventory unavailable; fail closed"
                ),
            }
        )
    signal_count = int(test_diagnostics["policy_signal"].sum())
    signal_available = int(
        (
            test_diagnostics["policy_signal"]
            & test_diagnostics["counterfactual_available"]
        ).sum()
    )
    signal_counterfactual_coverage = (
        signal_available / signal_count if signal_count else np.nan
    )
    forecast_stale_leak_count = int(
        (
            test_diagnostics[
                "forecast_stale_at_setup_entry"
            ].fillna(False).astype(bool)
            & (
                test_diagnostics["score_status"].eq("scored")
                | test_diagnostics["policy_signal"]
                .fillna(False)
                .astype(bool)
                | test_diagnostics["portfolio_accepted"]
                .fillna(False)
                .astype(bool)
            )
        ).sum()
    )
    promotion_gates = evaluate_historical_promotion_gates(
        promotion_config=promotion_config,
        input_scope_verified=input_scope_verified,
        cost_stress_diagnostics=cost_stress_diagnostics,
        bootstrap_ci=bootstrap_ci,
        signal_counterfactual_coverage=signal_counterfactual_coverage,
        fold_policies=fold_policies,
        validation_partition_audit=validation_partition_audit,
        search_adjusted_sharpe=search_adjusted_sharpe,
        portfolio=portfolio,
        trade_cadence_by_session=trade_cadence_by_session,
        forecast_stale_leak_count=forecast_stale_leak_count,
    )
    all_promotion_gates_pass = bool(
        len(promotion_gates) and promotion_gates["passed"].all()
    )
    promotion_verdict = (
        "PROMOTE_TO_NO_ORDER_SHADOW_ONLY"
        if all_promotion_gates_pass
        else "REJECT"
    )
    promotion_reject_reasons = promotion_gates.loc[
        ~promotion_gates["passed"], "gate"
    ].astype(str).tolist()
    summary = {
        "status": "historical_research_only",
        "folds": int(len(fold_values)),
        "validation_selected_folds": int(
            fold_policies["status"].eq("frozen_on_test").sum()
        ),
        "validation_abstained_folds": int(
            fold_policies["status"].eq("validation_abstain").sum()
        ),
        "validation_policy_variants_tried": policy_variants_tried,
        "validation_policy_evaluations_tried": policy_evaluations_tried,
        "validation_target_calibration_rows": int(
            validation_partition_audit["validation_subrole"]
            .eq("target_calibration")
            .sum()
        ),
        "validation_policy_selection_rows": int(
            validation_partition_audit["validation_subrole"]
            .eq("policy_selection")
            .sum()
        ),
        "option_hit_calibration_models_fitted": int(
            option_hit_calibration_audit["status"]
            .isin(["fitted_all_aligned", "fitted_setup_specific"])
            .sum()
        ),
        "option_hit_calibration_fallbacks": int(
            option_hit_calibration_audit["status"]
            .eq("fallback_all_aligned")
            .sum()
        ),
        "option_hit_calibration_unavailable": int(
            option_hit_calibration_audit["status"].eq("unavailable").sum()
        ),
        "option_hit_calibration_evaluation_rows": int(
            len(option_hit_calibration_evaluation)
        ),
        "outer_test_candidates": int(len(test_diagnostics)),
        "outer_test_forecast_stale_setup_rows": int(
            test_diagnostics[
                "forecast_stale_at_setup_entry"
            ].fillna(False).astype(bool).sum()
        ),
        "outer_test_forecast_stale_setup_fraction": (
            float(
                test_diagnostics[
                    "forecast_stale_at_setup_entry"
                ].fillna(False).astype(bool).mean()
            )
            if len(test_diagnostics)
            else np.nan
        ),
        "prediction_source_grain": (
            "checkpoint_candidate"
            if checkpoint_prediction_mode
            else "first_entry_episode"
        ),
        "forecast_validity_rule": (
            "latest checkpoint decision_time <= signal_complete_time; "
            "signal completion must be <= min(next checkpoint, "
            "decision_time + 60m); exact boundary passes"
            if checkpoint_prediction_mode
            else (
                "entry_time <= decision_time + horizon_minutes; later "
                "setups abstain"
            )
        ),
        "outer_test_forecast_stale_leak_count": (
            forecast_stale_leak_count
        ),
        "outer_test_policy_signals": signal_count,
        "outer_test_counterfactual_available_signals": signal_available,
        "outer_test_signal_counterfactual_coverage": (
            signal_counterfactual_coverage
        ),
        "outer_test_portfolio_accepted": int(
            test_diagnostics["portfolio_accepted"].sum()
        ),
        "individual_setup_target_counterfactuals": int(
            len(setup_counterfactuals)
        ),
        "all_candidate_selection_attribution_rows": int(
            len(selection_attribution)
        ),
        "outer_test_missed_winners": int(
            selection_attribution["missed_winner"].sum()
        ),
        "outer_test_selected_nonwinners": int(
            selection_attribution["selected_nonwinner"].sum()
        ),
        "outer_test_best_ranked_underperformers": int(
            selection_attribution["best_ranked_underperformed"].sum()
        ),
        "outer_test_exhaustion_reversal_diagnostics": int(
            selection_attribution[
                "exhaustion_reversal_diagnostic"
            ].sum()
        ),
        "outer_test_zero_trade_sessions": int(
            (
                test_diagnostics.groupby("date")["portfolio_accepted"].sum()
                == 0
            ).sum()
        ),
        "required_minimum_daily_trades": int(
            minimum_required_daily_trades
        ),
        "outer_test_sessions_with_0_trades": int(
            trade_cadence_by_session["accepted_trades"].eq(0).sum()
        ),
        "outer_test_sessions_with_1_trade": int(
            trade_cadence_by_session["accepted_trades"].eq(1).sum()
        ),
        "outer_test_sessions_with_2_trades": int(
            trade_cadence_by_session["accepted_trades"].eq(2).sum()
        ),
        "outer_test_sessions_below_required_trade_cadence": int(
            (~trade_cadence_by_session["cadence_met"]).sum()
        ),
        "outer_test_sessions_meeting_required_trade_cadence": int(
            trade_cadence_by_session["cadence_met"].sum()
        ),
        "required_trade_cadence_session_coverage": (
            float(trade_cadence_by_session["cadence_met"].mean())
            if len(trade_cadence_by_session)
            else np.nan
        ),
        "trade_cadence_promotion_gate": (
            "PASS"
            if len(trade_cadence_by_session)
            and trade_cadence_by_session["cadence_met"].all()
            else "REJECT"
        ),
        "promotion_target": "no_order_shadow_only",
        "promotion_verdict": promotion_verdict,
        "promotion_all_gates_pass": all_promotion_gates_pass,
        "promotion_gate_count": int(len(promotion_gates)),
        "promotion_gate_pass_count": int(
            promotion_gates["passed"].sum()
        ),
        "promotion_reject_reasons": promotion_reject_reasons,
        "promotion_gate_config": {
            key: value
            for key, value in promotion_config.__dict__.items()
        },
        "live_promotion_authorized": False,
        "no_forced_trade_policy": True,
        "portfolio": portfolio.summary,
        "bootstrap_unit": "NSE session",
        "search_adjusted_sharpe": search_adjusted_sharpe,
        "global_trial_inventory_status": (
            "verified" if global_inventory_valid else "unavailable"
        ),
        "global_trial_inventory_sha256": (
            verified_global_inventory.get("inventory_sha256")
            if global_inventory_valid
            else None
        ),
        "global_combined_search_path_count": int(
            verified_global_inventory.get(
                "combined_search_path_count", 0
            )
            if global_inventory_valid
            else 0
        ),
        "selection_information_set": (
            "early validation sessions fit frozen 1R-4R option-hit "
            "calibrators; later validation sessions select the complete "
            "policy; both are frozen before outer test"
        ),
        "directional_probability_used_as_option_hit_probability": False,
        "live_or_broker_api_used": False,
    }
    return HistoricalMoverReplayResult(
        merged=merged,
        policy_leaderboard=policy_leaderboard,
        fold_policies=fold_policies,
        test_diagnostics=test_diagnostics,
        test_selected=test_selected,
        test_accepted=test_accepted,
        test_rejected=test_rejected,
        setup_counterfactuals=setup_counterfactuals,
        all_candidate_selection_attribution=selection_attribution,
        portfolio=portfolio,
        stage_diagnostics=stage_diagnostics,
        reason_diagnostics=reason_diagnostics,
        breakdowns=breakdowns,
        bootstrap_ci=bootstrap_ci,
        cost_stress_diagnostics=cost_stress_diagnostics,
        validation_partition_audit=validation_partition_audit,
        option_hit_calibration_audit=option_hit_calibration_audit,
        option_hit_calibration_evaluation=(
            option_hit_calibration_evaluation
        ),
        trade_cadence_by_session=trade_cadence_by_session,
        promotion_gates=promotion_gates,
        global_trial_inventory=verified_global_inventory,
        search_adjusted_sharpe=search_adjusted_sharpe,
        summary=summary,
    )
