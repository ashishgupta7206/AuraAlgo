"""Leakage-safe directional probability research for mover episodes.

The model in this module answers a deliberately narrower question than the
option backtest: after a stock enters the accumulated mover watchlist, what is
the probability that its underlying moves in the *screened direction* over a
short or medium same-session horizon?

The evaluation protocol is intentionally strict:

* all splits are made by complete NSE sessions;
* every outer fold contains separate fit, calibration, validation, and test
  blocks, with a calendar embargo at each boundary;
* challenger choice uses validation data only; outer-test labels are never
  consulted by fitting, calibration, selection, or uncertainty estimation;
* each session has unit total training weight, so twenty correlated movers
  from one market day do not count as twenty independent observations;
* a side/checkpoint base rate, a mover/history model, and a
  mover/history+Kronos model are all retained for honest OOS comparison;
* probability lower bounds use reliability bins whose effective observations
  are session blocks, rather than individual stock rows.

This is a research-only component.  It has no broker or order capability.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import time
import math
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class DirectionLabelSpec:
    """Definition of one same-session directional outcome."""

    name: str
    realized_column: str
    availability_column: str
    horizon_minutes: int


DEFAULT_DIRECTION_LABELS = (
    DirectionLabelSpec(
        name="short_15m",
        realized_column="realized_1m_15_direction_pct",
        availability_column="realized_1m_15_available",
        horizon_minutes=15,
    ),
    DirectionLabelSpec(
        name="medium_60m",
        realized_column="realized_5m_12_direction_pct",
        availability_column="realized_5m_12_available",
        horizon_minutes=60,
    ),
)


def build_same_session_direction_labels(
    frame: pd.DataFrame,
    *,
    specs: Sequence[DirectionLabelSpec] = DEFAULT_DIRECTION_LABELS,
    decision_column: str = "decision_time",
    session_column: str = "date",
    close_time: time = time(15, 30),
    minimum_move_bps: float = 0.0,
) -> pd.DataFrame:
    """Build short/medium binary labels without silently crossing sessions.

    Realized mover features are expressed in percentage points, so a
    ``minimum_move_bps`` value of 5 requires a directional return above 0.05%.
    An unavailable future, an invalid value, or a horizon crossing 15:30
    remains an explicit missing label instead of being treated as a loss.
    """

    if decision_column not in frame:
        raise ValueError(f"missing decision column: {decision_column}")
    if minimum_move_bps < 0:
        raise ValueError("minimum_move_bps must be non-negative")
    decisions = pd.to_datetime(frame[decision_column], errors="coerce")
    if session_column in frame:
        sessions = pd.to_datetime(
            frame[session_column], errors="coerce"
        ).dt.normalize()
    else:
        sessions = decisions.dt.normalize()
    close_offset = pd.Timedelta(
        hours=close_time.hour,
        minutes=close_time.minute,
        seconds=close_time.second,
    )
    threshold_pct = float(minimum_move_bps) / 100.0
    output = pd.DataFrame(index=frame.index)

    for spec in specs:
        missing = {
            spec.realized_column,
            spec.availability_column,
        }.difference(frame.columns)
        if missing:
            raise ValueError(
                f"label {spec.name} missing columns: {sorted(missing)}"
            )
        if spec.horizon_minutes < 1:
            raise ValueError(f"label {spec.name} has a non-positive horizon")
        returns = pd.to_numeric(
            frame[spec.realized_column], errors="coerce"
        )
        available = (
            pd.to_numeric(
                frame[spec.availability_column], errors="coerce"
            ).eq(1)
        )
        end_times = decisions + pd.Timedelta(
            minutes=int(spec.horizon_minutes)
        )
        session_close = sessions + close_offset
        same_session = (
            decisions.notna()
            & sessions.notna()
            & decisions.dt.normalize().eq(sessions)
            & end_times.le(session_close)
        )
        valid = available & returns.notna() & same_session
        label = pd.Series(np.nan, index=frame.index, dtype=float)
        label.loc[valid] = (
            returns.loc[valid] > threshold_pct
        ).astype(float)
        end = pd.Series(pd.NaT, index=frame.index, dtype="datetime64[ns]")
        end.loc[valid] = end_times.loc[valid]
        status = pd.Series("future_unavailable", index=frame.index, dtype=object)
        status.loc[available & returns.isna()] = "invalid_realized_return"
        status.loc[available & returns.notna() & ~same_session] = (
            "crosses_session_close"
        )
        status.loc[valid] = "available"
        output[f"label_{spec.name}"] = label
        output[f"label_{spec.name}_end_time"] = end
        output[f"label_{spec.name}_status"] = status
    return output


def session_uniqueness_weights(sessions: pd.Series) -> np.ndarray:
    """Return weights that sum to one inside every market session."""

    keys = pd.to_datetime(sessions, errors="coerce").dt.normalize()
    if keys.isna().any():
        raise ValueError("session uniqueness weights require valid sessions")
    counts = keys.map(keys.value_counts()).astype(float)
    return (1.0 / counts).to_numpy(dtype=float)


@dataclass(frozen=True)
class NestedSessionFold:
    """Integer positions in an already time-sorted, label-valid frame."""

    fold: int
    fit_idx: np.ndarray
    calibration_idx: np.ndarray
    validation_idx: np.ndarray
    test_idx: np.ndarray
    fit_sessions: tuple[pd.Timestamp, ...]
    calibration_sessions: tuple[pd.Timestamp, ...]
    validation_sessions: tuple[pd.Timestamp, ...]
    test_sessions: tuple[pd.Timestamp, ...]


def _positions_for_sessions(
    sessions: pd.Series,
    block: Sequence[pd.Timestamp],
) -> np.ndarray:
    return np.flatnonzero(sessions.isin(pd.DatetimeIndex(block)).to_numpy())


def _purge_before(
    positions: np.ndarray,
    *,
    times: pd.Series,
    end_times: pd.Series,
    later_start: pd.Timestamp,
    embargo: pd.Timedelta,
) -> np.ndarray:
    if not len(positions):
        return positions
    allowed = (
        times.iloc[positions].lt(pd.Timestamp(later_start) - embargo)
        & end_times.iloc[positions].lt(pd.Timestamp(later_start))
    )
    return positions[allowed.to_numpy()]


def grouped_nested_walk_forward_splits(
    times: pd.Series,
    end_times: pd.Series,
    sessions: pd.Series,
    *,
    n_splits: int = 5,
    embargo_days: float = 2.0,
    calibration_fraction: float = 0.15,
    validation_fraction: float = 0.15,
    min_fit_sessions: int = 30,
    min_calibration_sessions: int = 10,
    min_validation_sessions: int = 10,
    min_test_sessions: int = 10,
) -> list[NestedSessionFold]:
    """Create expanding, complete-session fit/cal/validation/test folds.

    The input must already be sorted by ``times``.  Calendar embargoes are
    applied immediately before calibration, validation, and outer test.  Label
    end times are also purged at each boundary.
    """

    if n_splits < 1:
        raise ValueError("n_splits must be positive")
    if embargo_days < 0:
        raise ValueError("embargo_days must be non-negative")
    if not 0 < calibration_fraction < 0.5:
        raise ValueError("calibration_fraction must be between zero and 0.5")
    if not 0 < validation_fraction < 0.5:
        raise ValueError("validation_fraction must be between zero and 0.5")
    if calibration_fraction + validation_fraction >= 0.75:
        raise ValueError("fit block would be too small")

    times = pd.to_datetime(times, errors="coerce").reset_index(drop=True)
    end_times = pd.to_datetime(
        end_times, errors="coerce"
    ).reset_index(drop=True)
    sessions = pd.to_datetime(
        sessions, errors="coerce"
    ).dt.normalize().reset_index(drop=True)
    if times.isna().any() or end_times.isna().any() or sessions.isna().any():
        raise ValueError("split inputs contain invalid timestamps")
    if not times.is_monotonic_increasing:
        raise ValueError("split inputs must be sorted by event time")
    if end_times.lt(times).any():
        raise ValueError("label end time precedes its decision time")

    unique_sessions = pd.DatetimeIndex(sessions.unique()).sort_values()
    test_size = len(unique_sessions) // (n_splits + 1)
    if test_size < min_test_sessions:
        raise ValueError(
            f"only {len(unique_sessions)} sessions: outer test block "
            f"{test_size} < required {min_test_sessions}"
        )
    first_test = len(unique_sessions) - n_splits * test_size
    embargo = pd.Timedelta(days=float(embargo_days))
    folds: list[NestedSessionFold] = []

    for fold_number in range(n_splits):
        test_start_pos = first_test + fold_number * test_size
        test_stop_pos = (
            test_start_pos + test_size
            if fold_number < n_splits - 1
            else len(unique_sessions)
        )
        prior = unique_sessions[:test_start_pos]
        test_block = unique_sessions[test_start_pos:test_stop_pos]
        calibration_count = max(
            min_calibration_sessions,
            int(math.floor(len(prior) * calibration_fraction)),
        )
        validation_count = max(
            min_validation_sessions,
            int(math.floor(len(prior) * validation_fraction)),
        )
        fit_count = len(prior) - calibration_count - validation_count
        if fit_count < min_fit_sessions:
            continue
        fit_block = prior[:fit_count]
        calibration_block = prior[
            fit_count : fit_count + calibration_count
        ]
        validation_block = prior[fit_count + calibration_count :]
        if (
            len(calibration_block) < min_calibration_sessions
            or len(validation_block) < min_validation_sessions
            or len(test_block) < min_test_sessions
        ):
            continue

        fit_idx = _positions_for_sessions(sessions, fit_block)
        calibration_idx = _positions_for_sessions(
            sessions, calibration_block
        )
        validation_idx = _positions_for_sessions(
            sessions, validation_block
        )
        test_idx = _positions_for_sessions(sessions, test_block)
        fit_idx = _purge_before(
            fit_idx,
            times=times,
            end_times=end_times,
            later_start=calibration_block[0],
            embargo=embargo,
        )
        calibration_idx = _purge_before(
            calibration_idx,
            times=times,
            end_times=end_times,
            later_start=validation_block[0],
            embargo=embargo,
        )
        validation_idx = _purge_before(
            validation_idx,
            times=times,
            end_times=end_times,
            later_start=test_block[0],
            embargo=embargo,
        )
        if not all(
            len(index)
            for index in (
                fit_idx,
                calibration_idx,
                validation_idx,
                test_idx,
            )
        ):
            continue
        folds.append(
            NestedSessionFold(
                fold=fold_number,
                fit_idx=fit_idx,
                calibration_idx=calibration_idx,
                validation_idx=validation_idx,
                test_idx=test_idx,
                fit_sessions=tuple(pd.Timestamp(x) for x in fit_block),
                calibration_sessions=tuple(
                    pd.Timestamp(x) for x in calibration_block
                ),
                validation_sessions=tuple(
                    pd.Timestamp(x) for x in validation_block
                ),
                test_sessions=tuple(pd.Timestamp(x) for x in test_block),
            )
        )
    if not folds:
        raise ValueError("no valid nested session folds")
    return folds


def _weighted_mean(values: np.ndarray, weights: np.ndarray) -> float:
    if len(values) == 0:
        return float("nan")
    total = float(np.sum(weights))
    return (
        float(np.average(values, weights=weights))
        if total > 0
        else float(np.mean(values))
    )


class _SideCheckpointRate:
    """Smoothed historical rate using only direction side and checkpoint."""

    def __init__(self, smoothing: float = 5.0):
        self.smoothing = float(smoothing)
        self.global_rate = 0.5
        self.side_rates: dict[str, float] = {}
        self.time_rates: dict[str, float] = {}
        self.group_rates: dict[tuple[str, str], float] = {}

    @staticmethod
    def _rates(
        keys: pd.Series,
        y: np.ndarray,
        weights: np.ndarray,
        *,
        prior: float,
        smoothing: float,
    ) -> dict:
        table = pd.DataFrame(
            {"key": keys.astype(str), "y": y, "weight": weights}
        )
        table["success"] = table["y"] * table["weight"]
        grouped = table.groupby("key", sort=False)[
            ["success", "weight"]
        ].sum()
        return {
            key: float(
                (row.success + smoothing * prior)
                / (row.weight + smoothing)
            )
            for key, row in grouped.iterrows()
        }

    def fit(
        self,
        frame: pd.DataFrame,
        y: np.ndarray,
        weights: np.ndarray,
    ) -> "_SideCheckpointRate":
        self.global_rate = float(
            np.clip(_weighted_mean(y, weights), 1e-4, 1 - 1e-4)
        )
        sides = frame["__side"].astype(str)
        checkpoints = frame["__checkpoint"].astype(str)
        self.side_rates = self._rates(
            sides,
            y,
            weights,
            prior=self.global_rate,
            smoothing=self.smoothing,
        )
        self.time_rates = self._rates(
            checkpoints,
            y,
            weights,
            prior=self.global_rate,
            smoothing=self.smoothing,
        )
        hierarchical_prior = np.asarray(
            [
                (
                    self.side_rates.get(side, self.global_rate)
                    + self.time_rates.get(checkpoint, self.global_rate)
                )
                / 2.0
                for side, checkpoint in zip(sides, checkpoints)
            ],
            dtype=float,
        )
        groups = pd.Series(
            list(zip(sides, checkpoints)), index=frame.index, dtype=object
        )
        table = pd.DataFrame(
            {
                "key": groups,
                "y": y,
                "weight": weights,
                "prior": hierarchical_prior,
            }
        )
        table["success"] = table["y"] * table["weight"]
        group_stats = table.groupby("key", sort=False).agg(
            success=("success", "sum"),
            weight=("weight", "sum"),
            prior=("prior", "first"),
        )
        self.group_rates = {
            key: float(
                (row.success + self.smoothing * row.prior)
                / (row.weight + self.smoothing)
            )
            for key, row in group_stats.iterrows()
        }
        return self

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        values = []
        for side, checkpoint in zip(
            frame["__side"].astype(str),
            frame["__checkpoint"].astype(str),
        ):
            exact = self.group_rates.get((side, checkpoint))
            if exact is None:
                exact = (
                    self.side_rates.get(side, self.global_rate)
                    + self.time_rates.get(checkpoint, self.global_rate)
                ) / 2.0
            values.append(exact)
        return np.clip(np.asarray(values, dtype=float), 1e-6, 1 - 1e-6)


class _ConstantCalibrator:
    def __init__(self, probability: float):
        self.probability = float(np.clip(probability, 1e-6, 1 - 1e-6))

    def predict(self, raw: np.ndarray) -> np.ndarray:
        return np.full(len(raw), self.probability, dtype=float)


class _PlattCalibrator:
    def __init__(self, model: object):
        self.model = model

    @staticmethod
    def _logits(raw: np.ndarray) -> np.ndarray:
        clipped = np.clip(np.asarray(raw, dtype=float), 1e-6, 1 - 1e-6)
        return np.log(clipped / (1.0 - clipped)).reshape(-1, 1)

    def predict(self, raw: np.ndarray) -> np.ndarray:
        return np.clip(
            self.model.predict_proba(self._logits(raw))[:, 1],
            1e-6,
            1 - 1e-6,
        )


def _fit_calibrator(
    raw: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray,
) -> _ConstantCalibrator | _PlattCalibrator:
    if len(np.unique(y)) < 2 or len(np.unique(np.round(raw, 10))) < 2:
        return _ConstantCalibrator(_weighted_mean(y, weights))
    from sklearn.linear_model import LogisticRegression

    model = LogisticRegression(C=0.5, max_iter=2_000, random_state=0)
    logits = _PlattCalibrator._logits(raw)
    model.fit(logits, y, sample_weight=weights)
    return _PlattCalibrator(model)


@dataclass(frozen=True)
class _CandidateDefinition:
    name: str
    tier: str
    backend: str
    features: tuple[str, ...]
    complexity: int


@dataclass
class _FittedCandidate:
    definition: _CandidateDefinition
    model: object
    calibrator: object

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        if self.definition.backend == "side_time_rate":
            raw = self.model.predict_proba(frame)
        else:
            _require_finite_candidate_features(self.definition, frame)
            raw = self.model.predict_proba(frame)[:, 1]
        return self.calibrator.predict(np.asarray(raw, dtype=float))


def _require_finite_candidate_features(
    definition: _CandidateDefinition,
    frame: pd.DataFrame,
) -> None:
    """Reject partial/all-missing numeric inputs instead of imputing them."""

    if not definition.features:
        return
    values = frame.loc[:, list(definition.features)].apply(
        pd.to_numeric, errors="coerce"
    )
    finite = np.isfinite(values.to_numpy(dtype=float))
    if not finite.all():
        missing_rows = int((~finite.all(axis=1)).sum())
        missing_values = int((~finite).sum())
        raise ValueError(
            f"candidate {definition.name} requires complete finite support: "
            f"rows={missing_rows}, values={missing_values}"
        )


def _make_pipeline(
    numeric_features: Sequence[str],
    *,
    backend: str,
    seed: int,
) -> object:
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    numeric = Pipeline(
        [
            ("scale", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        [
            (
                "imputer",
                SimpleImputer(strategy="most_frequent"),
            ),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ]
    )
    transform = ColumnTransformer(
        [
            ("numeric", numeric, list(numeric_features)),
            (
                "side_time",
                categorical,
                ["__side", "__checkpoint"],
            ),
        ],
        sparse_threshold=0.0,
    )
    if backend == "logistic":
        classifier = LogisticRegression(
            C=0.25,
            max_iter=2_000,
            random_state=seed,
        )
    elif backend == "histgb":
        classifier = HistGradientBoostingClassifier(
            learning_rate=0.04,
            max_iter=200,
            max_leaf_nodes=15,
            min_samples_leaf=30,
            l2_regularization=2.0,
            random_state=seed,
        )
    else:
        raise ValueError(f"unsupported backend: {backend}")
    return Pipeline(
        [("transform", transform), ("classifier", classifier)]
    )


def _fit_candidate(
    definition: _CandidateDefinition,
    fit: pd.DataFrame,
    y_fit: np.ndarray,
    fit_weights: np.ndarray,
    calibration: pd.DataFrame,
    y_calibration: np.ndarray,
    calibration_weights: np.ndarray,
    *,
    seed: int,
) -> _FittedCandidate:
    if definition.backend == "side_time_rate":
        model = _SideCheckpointRate().fit(fit, y_fit, fit_weights)
        raw_calibration = model.predict_proba(calibration)
    else:
        if len(np.unique(y_fit)) < 2:
            raise ValueError("fit block has one label class")
        _require_finite_candidate_features(definition, fit)
        _require_finite_candidate_features(definition, calibration)
        model = _make_pipeline(
            definition.features,
            backend=definition.backend,
            seed=seed,
        )
        model.fit(
            fit,
            y_fit,
            classifier__sample_weight=fit_weights,
        )
        raw_calibration = model.predict_proba(calibration)[:, 1]
    calibrator = _fit_calibrator(
        raw_calibration,
        y_calibration,
        calibration_weights,
    )
    return _FittedCandidate(definition, model, calibrator)


class SessionBlockReliability:
    """Fixed probability-bin lower bounds with sessions as observations."""

    def __init__(
        self,
        *,
        bins: int = 10,
        confidence_z: float = 1.645,
        min_sessions: int = 5,
    ):
        if bins < 2:
            raise ValueError("reliability bins must be at least two")
        if confidence_z <= 0:
            raise ValueError("confidence_z must be positive")
        if min_sessions < 1:
            raise ValueError("min_sessions must be positive")
        self.edges = np.linspace(0.0, 1.0, bins + 1)
        self.confidence_z = float(confidence_z)
        self.min_sessions = int(min_sessions)
        self.table = pd.DataFrame()

    def fit(
        self,
        probabilities: np.ndarray,
        labels: np.ndarray,
        sessions: pd.Series,
    ) -> "SessionBlockReliability":
        p = np.clip(np.asarray(probabilities, dtype=float), 0.0, 1.0)
        y = np.asarray(labels, dtype=float)
        session = pd.to_datetime(
            sessions, errors="coerce"
        ).dt.normalize().reset_index(drop=True)
        valid = np.isfinite(p) & np.isfinite(y) & session.notna().to_numpy()
        p, y, session = p[valid], y[valid], session[valid].reset_index(drop=True)
        bin_index = np.clip(
            np.searchsorted(self.edges, p, side="right") - 1,
            0,
            len(self.edges) - 2,
        )
        rows = []
        for index in range(len(self.edges) - 1):
            mask = bin_index == index
            if not mask.any():
                rows.append(
                    {
                        "bin": index,
                        "lower_edge": self.edges[index],
                        "upper_edge": self.edges[index + 1],
                        "n_rows": 0,
                        "n_sessions": 0,
                        "mean_probability": np.nan,
                        "session_hit_rate": np.nan,
                        "lower_bound": 0.0,
                    }
                )
                continue
            block = pd.DataFrame(
                {
                    "session": session[mask].to_numpy(),
                    "label": y[mask],
                }
            )
            # A session with many correlated candidates contributes one mean,
            # exactly like a session with one candidate.
            session_means = block.groupby("session")["label"].mean()
            n_sessions = int(len(session_means))
            hit_rate = float(session_means.mean())
            if n_sessions < self.min_sessions:
                lower = 0.0
            else:
                z = self.confidence_z
                denominator = 1.0 + z * z / n_sessions
                centre = hit_rate + z * z / (2.0 * n_sessions)
                radius = z * math.sqrt(
                    (
                        hit_rate * (1.0 - hit_rate)
                        + z * z / (4.0 * n_sessions)
                    )
                    / n_sessions
                )
                lower = max(0.0, (centre - radius) / denominator)
            rows.append(
                {
                    "bin": index,
                    "lower_edge": self.edges[index],
                    "upper_edge": self.edges[index + 1],
                    "n_rows": int(mask.sum()),
                    "n_sessions": n_sessions,
                    "mean_probability": float(np.mean(p[mask])),
                    "session_hit_rate": hit_rate,
                    "lower_bound": float(lower),
                }
            )
        self.table = pd.DataFrame(rows).set_index("bin")
        return self

    def lower_bound(self, probabilities: np.ndarray) -> np.ndarray:
        if self.table.empty:
            raise RuntimeError("reliability model has not been fitted")
        p = np.clip(np.asarray(probabilities, dtype=float), 0.0, 1.0)
        indexes = np.clip(
            np.searchsorted(self.edges, p, side="right") - 1,
            0,
            len(self.edges) - 2,
        )
        empirical = self.table.loc[indexes, "lower_bound"].to_numpy(
            dtype=float
        )
        # Never report an empirical lower confidence bound above the model's
        # own point estimate.
        return np.minimum(p, empirical)

    def records(self) -> list[dict]:
        if self.table.empty:
            return []
        return self.table.reset_index().to_dict(orient="records")


def _group_rank_metrics(
    labels: np.ndarray,
    probabilities: np.ndarray,
    rank_groups: pd.DataFrame,
) -> dict[str, float | int]:
    work = rank_groups.reset_index(drop=True).copy()
    work["label"] = np.asarray(labels, dtype=float)
    work["probability"] = np.asarray(probabilities, dtype=float)
    rank_ics: list[float] = []
    group_aucs: list[float] = []
    top_rates: list[float] = []
    base_rates: list[float] = []
    from sklearn.metrics import roc_auc_score

    group_columns = list(rank_groups.columns)
    for _, group in work.groupby(group_columns, dropna=False, sort=False):
        if (
            len(group) < 3
            or group["label"].nunique() < 2
            or group["probability"].nunique() < 2
        ):
            continue
        correlation = group["probability"].corr(
            group["label"], method="spearman"
        )
        if np.isfinite(correlation):
            rank_ics.append(float(correlation))
        group_aucs.append(
            float(roc_auc_score(group["label"], group["probability"]))
        )
        top_count = max(1, int(math.ceil(len(group) * 0.20)))
        top = group.nlargest(top_count, "probability")
        top_rates.append(float(top["label"].mean()))
        base_rates.append(float(group["label"].mean()))
    mean_top = float(np.mean(top_rates)) if top_rates else float("nan")
    mean_base = float(np.mean(base_rates)) if base_rates else float("nan")
    return {
        "rank_groups": int(len(rank_ics)),
        "rank_ic_mean": (
            float(np.mean(rank_ics)) if rank_ics else float("nan")
        ),
        "mean_group_auc": (
            float(np.mean(group_aucs)) if group_aucs else float("nan")
        ),
        "top_quintile_hit_rate": mean_top,
        "top_quintile_lift": (
            float(mean_top / mean_base)
            if np.isfinite(mean_top) and mean_base > 0
            else float("nan")
        ),
    }


def probability_metrics(
    labels: np.ndarray,
    probabilities: np.ndarray,
    *,
    rank_groups: pd.DataFrame,
    sessions: pd.Series | None = None,
) -> dict[str, float | int]:
    """Probability and rank metrics, with optional session-equal weighting."""

    from sklearn.metrics import (
        average_precision_score,
        brier_score_loss,
        log_loss,
        roc_auc_score,
    )

    y = np.asarray(labels, dtype=float)
    p = np.asarray(probabilities, dtype=float)
    valid = np.isfinite(y) & np.isfinite(p)
    y = y[valid].astype(int)
    p = np.clip(p[valid], 1e-6, 1 - 1e-6)
    groups = rank_groups.reset_index(drop=True).loc[valid].reset_index(
        drop=True
    )
    if sessions is None:
        weights = np.ones(len(y), dtype=float)
        n_sessions = np.nan
        weighting = "row_equal"
    else:
        session_values = pd.Series(sessions).reset_index(drop=True).loc[
            valid
        ].reset_index(drop=True)
        weights = session_uniqueness_weights(session_values)
        n_sessions = int(
            pd.to_datetime(session_values, errors="coerce")
            .dt.normalize()
            .nunique()
        )
        weighting = "session_equal"
    if not len(y):
        return {"n": 0}
    result: dict[str, float | int] = {
        "n": int(len(y)),
        "n_sessions": n_sessions,
        "selection_loss_weighting": weighting,
        "base_rate": float(np.average(y, weights=weights)),
        "brier": float(
            brier_score_loss(y, p, sample_weight=weights)
        ),
        "log_loss": float(
            log_loss(
                y,
                p,
                labels=[0, 1],
                sample_weight=weights,
            )
        ),
        "auc": (
            float(roc_auc_score(y, p))
            if len(np.unique(y)) == 2
            else float("nan")
        ),
        "average_precision": (
            float(average_precision_score(y, p))
            if len(np.unique(y)) == 2
            else float("nan")
        ),
    }
    result.update(_group_rank_metrics(y, p, groups))
    return result


_FORBIDDEN_FEATURE_PREFIXES = (
    "label_",
    "realized_",
    "future_",
    "target_",
    "hit_",
)


def _validate_features(
    frame: pd.DataFrame,
    baseline_features: Sequence[str],
    kronos_features: Sequence[str],
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    baseline = tuple(dict.fromkeys(str(value) for value in baseline_features))
    kronos = tuple(dict.fromkeys(str(value) for value in kronos_features))
    if not baseline:
        raise ValueError("at least one mover/history baseline feature is required")
    if not kronos:
        raise ValueError("at least one Kronos feature is required")
    overlap = set(baseline).intersection(kronos)
    if overlap:
        raise ValueError(
            f"baseline and Kronos features overlap: {sorted(overlap)}"
        )
    forbidden = [
        feature
        for feature in baseline + kronos
        if feature.lower().startswith(_FORBIDDEN_FEATURE_PREFIXES)
    ]
    if forbidden:
        raise ValueError(
            "post-decision/label columns cannot be model features: "
            f"{sorted(forbidden)}"
        )
    missing = set(baseline + kronos).difference(frame.columns)
    if missing:
        raise ValueError(f"feature columns missing: {sorted(missing)}")
    return baseline, kronos


def _candidate_definitions(
    baseline_features: tuple[str, ...],
    kronos_features: tuple[str, ...],
    backends: Sequence[str],
) -> list[_CandidateDefinition]:
    definitions = [
        _CandidateDefinition(
            name="side_time_base_rate",
            tier="side_time_base_rate",
            backend="side_time_rate",
            features=(),
            complexity=0,
        )
    ]
    for offset, backend in enumerate(backends):
        if backend not in {"logistic", "histgb"}:
            raise ValueError(f"unsupported backend: {backend}")
        definitions.append(
            _CandidateDefinition(
                name=f"mover_history_{backend}",
                tier="mover_history",
                backend=backend,
                features=baseline_features,
                complexity=1 + offset,
            )
        )
        definitions.append(
            _CandidateDefinition(
                name=f"baseline_plus_kronos_{backend}",
                tier="baseline_plus_kronos",
                backend=backend,
                features=baseline_features + kronos_features,
                complexity=3 + offset,
            )
        )
    return definitions


class NestedMoverDirectionModel:
    """Nested session walk-forward directional probability evaluator."""

    def __init__(
        self,
        *,
        seed: int = 42,
        backends: Sequence[str] = ("logistic", "histgb"),
        reliability_bins: int = 10,
        reliability_min_sessions: int = 5,
        reliability_confidence_z: float = 1.645,
    ):
        self.seed = int(seed)
        self.backends = tuple(backends)
        self.reliability_bins = int(reliability_bins)
        self.reliability_min_sessions = int(
            reliability_min_sessions
        )
        self.reliability_confidence_z = float(
            reliability_confidence_z
        )
        self.metrics: dict = {}
        self.fitted_: _FittedCandidate | None = None
        self.reliability_: SessionBlockReliability | None = None
        self.baseline_features_: tuple[str, ...] = ()
        self.kronos_features_: tuple[str, ...] = ()
        self.side_column_: str | None = None
        self.checkpoint_column_: str | None = None

    @staticmethod
    def _prepare(
        frame: pd.DataFrame,
        *,
        label_column: str,
        end_time_column: str,
        baseline_features: Sequence[str],
        kronos_features: Sequence[str],
        time_column: str,
        session_column: str,
        side_column: str,
        checkpoint_column: str,
    ) -> tuple[pd.DataFrame, pd.DataFrame, tuple[str, ...], tuple[str, ...]]:
        required = {
            label_column,
            end_time_column,
            time_column,
            session_column,
            side_column,
            checkpoint_column,
        }
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(f"model frame missing columns: {sorted(missing)}")
        baseline, kronos = _validate_features(
            frame, baseline_features, kronos_features
        )
        source_index = frame.index.to_numpy(copy=True)
        work = frame.copy().reset_index(drop=True)
        work["__source_index"] = source_index
        work["__source_position"] = np.arange(len(work), dtype=int)
        work["__time"] = pd.to_datetime(
            work[time_column], errors="coerce"
        )
        work["__end_time"] = pd.to_datetime(
            work[end_time_column], errors="coerce"
        )
        work["__session"] = pd.to_datetime(
            work[session_column], errors="coerce"
        ).dt.normalize()
        work["__label"] = pd.to_numeric(
            work[label_column], errors="coerce"
        )
        work["__side"] = work[side_column].astype("string")
        work["__checkpoint"] = work[checkpoint_column].astype("string")
        valid_label = work["__label"].isin([0, 1])
        valid_metadata = (
            work["__time"].notna()
            & work["__end_time"].notna()
            & work["__session"].notna()
            & work["__side"].notna()
            & work["__checkpoint"].notna()
            & work["__end_time"].ge(work["__time"])
        )
        eligible = valid_label & valid_metadata
        valid = work.loc[eligible].sort_values(
            ["__time", "__source_position"], kind="stable"
        ).reset_index(drop=True)
        return work, valid, baseline, kronos

    def evaluate(
        self,
        frame: pd.DataFrame,
        *,
        label_column: str,
        end_time_column: str,
        baseline_features: Sequence[str],
        kronos_features: Sequence[str],
        time_column: str = "decision_time",
        session_column: str = "date",
        side_column: str = "desired_direction",
        checkpoint_column: str = "checkpoint",
        n_splits: int = 5,
        embargo_days: float = 2.0,
        min_fit_sessions: int = 30,
        min_calibration_sessions: int = 10,
        min_validation_sessions: int = 10,
        min_test_sessions: int = 10,
    ) -> pd.DataFrame:
        """Return fold-role predictions plus explicit residual unscored rows.

        A source episode may legitimately appear more than once: for example,
        as the outer test row of one expanding fold and the outer validation
        row of a later fold.  Rows are therefore unique at
        ``evaluation_fold/split_role/source_position`` rather than at source
        position alone.

        Both validation and test probabilities are generated by estimators
        fitted only on the fold's fit block and calibrated only on its
        calibration block.  The calibration method and reliability-bin lower
        bounds are fixed before validation is inspected.  Validation labels
        choose the challenger; test labels never affect that choice.
        """

        work, valid, baseline, kronos = self._prepare(
            frame,
            label_column=label_column,
            end_time_column=end_time_column,
            baseline_features=baseline_features,
            kronos_features=kronos_features,
            time_column=time_column,
            session_column=session_column,
            side_column=side_column,
            checkpoint_column=checkpoint_column,
        )
        if valid.empty:
            raise ValueError("no valid directional labels")
        definitions = _candidate_definitions(
            baseline, kronos, self.backends
        )
        folds = grouped_nested_walk_forward_splits(
            valid["__time"],
            valid["__end_time"],
            valid["__session"],
            n_splits=n_splits,
            embargo_days=embargo_days,
            min_fit_sessions=min_fit_sessions,
            min_calibration_sessions=min_calibration_sessions,
            min_validation_sessions=min_validation_sessions,
            min_test_sessions=min_test_sessions,
        )

        identifier_columns = [
            column
            for column in (
                "candidate_id",
                "candidate_key",
                "checkpoint_candidate_id",
                "episode_id",
                "symbol",
                session_column,
                checkpoint_column,
                time_column,
            )
            if column in work
        ]
        base_result = work[identifier_columns].copy()
        base_result["source_position"] = work["__source_position"]
        base_result["source_index"] = work["__source_index"]
        base_result["label"] = work["__label"]
        base_result["score_status"] = np.where(
            work["__label"].isin([0, 1]),
            "warmup_unscored",
            "label_unavailable",
        )
        invalid_metadata = (
            work["__label"].isin([0, 1])
            & (
                work["__time"].isna()
                | work["__end_time"].isna()
                | work["__session"].isna()
                | work["__side"].isna()
                | work["__checkpoint"].isna()
                | work["__end_time"].lt(work["__time"])
            )
        )
        base_result.loc[invalid_metadata, "score_status"] = (
            "invalid_event_metadata"
        )
        base_result["evaluation_fold"] = pd.Series(
            pd.array([pd.NA] * len(base_result), dtype="Int64")
        )
        base_result["split_role"] = "unscored"
        base_result["selected_candidate"] = pd.NA
        base_result["selected_tier"] = pd.NA
        base_result["probability"] = np.nan
        base_result["probability_lower"] = np.nan
        base_result["calibration_method"] = pd.NA
        base_result["probability_lower_fit_role"] = pd.NA
        for definition in definitions:
            base_result[f"p_challenger__{definition.name}"] = np.nan

        fold_diagnostics: list[dict] = []
        validation_leaderboard: list[dict] = []
        role_outputs: list[pd.DataFrame] = []
        emitted_source_positions: set[int] = set()
        valid_source_positions = valid["__source_position"].to_numpy(
            dtype=int
        )
        y_all = valid["__label"].to_numpy(dtype=int)

        def role_frame(
            source_positions: np.ndarray,
            *,
            fold_number: int,
            role: str,
        ) -> pd.DataFrame:
            output = base_result.iloc[source_positions].copy()
            output["evaluation_fold"] = int(fold_number)
            output["split_role"] = str(role)
            output["score_status"] = "fold_unscored"
            emitted_source_positions.update(
                int(value) for value in source_positions
            )
            return output

        for fold in folds:
            fit = valid.iloc[fold.fit_idx]
            calibration = valid.iloc[fold.calibration_idx]
            validation = valid.iloc[fold.validation_idx]
            test = valid.iloc[fold.test_idx]
            y_fit = y_all[fold.fit_idx]
            y_calibration = y_all[fold.calibration_idx]
            y_validation = y_all[fold.validation_idx]
            y_test = y_all[fold.test_idx]
            fit_weights = session_uniqueness_weights(fit["__session"])
            calibration_weights = session_uniqueness_weights(
                calibration["__session"]
            )
            fitted: dict[str, _FittedCandidate] = {}
            validation_predictions: dict[str, np.ndarray] = {}
            test_predictions: dict[str, np.ndarray] = {}
            calibration_reliability: dict[
                str, SessionBlockReliability
            ] = {}

            for candidate_number, definition in enumerate(definitions):
                row = {
                    "fold": fold.fold,
                    "candidate": definition.name,
                    "tier": definition.tier,
                    "backend": definition.backend,
                    "status": "failed",
                }
                try:
                    candidate = _fit_candidate(
                        definition,
                        fit,
                        y_fit,
                        fit_weights,
                        calibration,
                        y_calibration,
                        calibration_weights,
                        seed=self.seed
                        + fold.fold * 101
                        + candidate_number,
                    )
                    p_calibration = candidate.predict(calibration)
                    p_validation = candidate.predict(validation)
                    p_test = candidate.predict(test)
                    reliability = SessionBlockReliability(
                        bins=self.reliability_bins,
                        confidence_z=self.reliability_confidence_z,
                        min_sessions=self.reliability_min_sessions,
                    ).fit(
                        p_calibration,
                        y_calibration,
                        calibration["__session"],
                    )
                    candidate_metrics = probability_metrics(
                        y_validation,
                        p_validation,
                        rank_groups=validation[
                            ["__session", "__checkpoint"]
                        ],
                        sessions=validation["__session"],
                    )
                    row.update(candidate_metrics)
                    row["status"] = "ok"
                    row["calibration_method"] = type(
                        candidate.calibrator
                    ).__name__.lstrip("_")
                    row["probability_lower_fit_role"] = "calibration"
                    fitted[definition.name] = candidate
                    validation_predictions[definition.name] = p_validation
                    test_predictions[definition.name] = p_test
                    calibration_reliability[definition.name] = reliability
                except Exception as exc:
                    row["error"] = f"{type(exc).__name__}: {exc}"[:500]
                validation_leaderboard.append(row)

            eligible_rows = [
                row
                for row in validation_leaderboard
                if row["fold"] == fold.fold and row["status"] == "ok"
            ]
            validation_positions = valid_source_positions[
                fold.validation_idx
            ]
            test_positions = valid_source_positions[fold.test_idx]
            validation_output = role_frame(
                validation_positions,
                fold_number=fold.fold,
                role="validation",
            )
            test_output = role_frame(
                test_positions,
                fold_number=fold.fold,
                role="test",
            )
            if not eligible_rows:
                role_outputs.extend([validation_output, test_output])
                fold_diagnostics.append(
                    {
                        "fold": fold.fold,
                        "status": "no_fitted_challenger",
                        "n_validation": len(validation),
                        "n_test": len(test),
                    }
                )
                continue
            chosen_row = min(
                eligible_rows,
                key=lambda row: (
                    float(row["brier"]),
                    float(row["log_loss"]),
                    next(
                        definition.complexity
                        for definition in definitions
                        if definition.name == row["candidate"]
                    ),
                ),
            )
            chosen_name = str(chosen_row["candidate"])
            chosen = fitted[chosen_name]
            p_validation = validation_predictions[chosen_name]
            p_test = test_predictions[chosen_name]
            reliability = calibration_reliability[chosen_name]
            calibration_method = type(
                chosen.calibrator
            ).__name__.lstrip("_")
            validation_lower = reliability.lower_bound(p_validation)
            test_lower = reliability.lower_bound(p_test)
            for definition in definitions:
                validation_candidate = validation_predictions.get(
                    definition.name
                )
                test_candidate = test_predictions.get(definition.name)
                if validation_candidate is not None:
                    validation_output[
                        f"p_challenger__{definition.name}"
                    ] = validation_candidate
                if test_candidate is not None:
                    test_output[
                        f"p_challenger__{definition.name}"
                    ] = test_candidate
            for output, probabilities, lower in (
                (validation_output, p_validation, validation_lower),
                (test_output, p_test, test_lower),
            ):
                output["score_status"] = "scored"
                output["selected_candidate"] = chosen_name
                output["selected_tier"] = chosen.definition.tier
                output["probability"] = probabilities
                output["probability_lower"] = lower
                output["calibration_method"] = calibration_method
                output["probability_lower_fit_role"] = "calibration"
            role_outputs.extend([validation_output, test_output])
            for row in validation_leaderboard:
                if row["fold"] == fold.fold:
                    row["selected"] = row.get("candidate") == chosen_name
            fold_diagnostics.append(
                {
                    "fold": fold.fold,
                    "status": "scored",
                    "chosen_candidate": chosen_name,
                    "chosen_tier": chosen.definition.tier,
                    "fit_sessions": len(
                        pd.unique(fit["__session"])
                    ),
                    "calibration_sessions": len(
                        pd.unique(calibration["__session"])
                    ),
                    "validation_sessions": len(
                        pd.unique(validation["__session"])
                    ),
                    "test_sessions": len(pd.unique(test["__session"])),
                    "n_fit": len(fit),
                    "n_calibration": len(calibration),
                    "n_validation": len(validation),
                    "n_test": len(test),
                    "test_start": min(fold.test_sessions).isoformat(),
                    "test_end": max(fold.test_sessions).isoformat(),
                    "test_base_rate": float(np.mean(y_test)),
                    "calibration_method": calibration_method,
                    "probability_lower_fit_role": "calibration",
                    "reliability": reliability.records(),
                }
            )

        residual = base_result.loc[
            ~base_result["source_position"].isin(emitted_source_positions)
        ].copy()
        result = pd.concat(
            [*role_outputs, residual],
            ignore_index=True,
            sort=False,
        )
        role_order = result["split_role"].map(
            {"validation": 0, "test": 1, "unscored": 2}
        )
        result = (
            result.assign(__role_order=role_order)
            .sort_values(
                [
                    "evaluation_fold",
                    "__role_order",
                    time_column,
                    "source_position",
                ],
                kind="stable",
                na_position="last",
            )
            .drop(columns="__role_order")
            .reset_index(drop=True)
        )

        test_scored = result["score_status"].eq("scored") & result[
            "split_role"
        ].eq("test")
        validation_scored = result["score_status"].eq("scored") & result[
            "split_role"
        ].eq("validation")
        rank_groups = result.loc[
            test_scored, [session_column, checkpoint_column]
        ].reset_index(drop=True)
        chosen_metrics = probability_metrics(
            result.loc[test_scored, "label"].to_numpy(dtype=float),
            result.loc[test_scored, "probability"].to_numpy(dtype=float),
            rank_groups=rank_groups,
            sessions=result.loc[test_scored, session_column],
        )
        chosen_validation_metrics = probability_metrics(
            result.loc[validation_scored, "label"].to_numpy(dtype=float),
            result.loc[
                validation_scored, "probability"
            ].to_numpy(dtype=float),
            rank_groups=result.loc[
                validation_scored,
                [session_column, checkpoint_column],
            ].reset_index(drop=True),
            sessions=result.loc[
                validation_scored, session_column
            ].reset_index(drop=True),
        )
        challenger_metrics: dict[str, dict] = {}
        for definition in definitions:
            column = f"p_challenger__{definition.name}"
            mask = (
                result[column].notna()
                & result["label"].isin([0, 1])
                & result["split_role"].eq("test")
            )
            challenger_metrics[definition.name] = probability_metrics(
                result.loc[mask, "label"].to_numpy(dtype=float),
                result.loc[mask, column].to_numpy(dtype=float),
                rank_groups=result.loc[
                    mask, [session_column, checkpoint_column]
                ].reset_index(drop=True),
                sessions=result.loc[
                    mask, session_column
                ].reset_index(drop=True),
            )
            challenger_metrics[definition.name].update(
                {
                    "tier": definition.tier,
                    "backend": definition.backend,
                }
            )
        self.metrics = {
            "protocol": "nested_session_walk_forward",
            "label_column": label_column,
            "n_input": int(len(frame)),
            "n_emitted": int(len(result)),
            "n_label_valid": int(work["__label"].isin([0, 1]).sum()),
            "n_scored_validation": int(validation_scored.sum()),
            "n_scored_test": int(test_scored.sum()),
            "status_counts": {
                str(key): int(value)
                for key, value in result["score_status"]
                .value_counts(dropna=False)
                .items()
            },
            "chosen_oos": chosen_metrics,
            "chosen_validation": chosen_validation_metrics,
            "challenger_oos": challenger_metrics,
            "folds": fold_diagnostics,
            "validation_leaderboard": validation_leaderboard,
            "baseline_features": list(baseline),
            "kronos_features": list(kronos),
            "embargo_days": float(embargo_days),
            "selection_loss_weighting": "session_equal",
            "numeric_imputation_allowed": False,
            "challenger_support": "common_complete_finite_rows",
            "probability_lower_fit_role": "calibration",
        }
        self.baseline_features_ = baseline
        self.kronos_features_ = kronos
        self.side_column_ = side_column
        self.checkpoint_column_ = checkpoint_column
        return result

    def fit_final(
        self,
        frame: pd.DataFrame,
        *,
        label_column: str,
        end_time_column: str,
        baseline_features: Sequence[str],
        kronos_features: Sequence[str],
        time_column: str = "decision_time",
        session_column: str = "date",
        side_column: str = "desired_direction",
        checkpoint_column: str = "checkpoint",
        embargo_days: float = 2.0,
        min_fit_sessions: int = 60,
        min_calibration_sessions: int = 15,
        min_validation_sessions: int = 15,
    ) -> dict:
        """Fit a research artifact using a final chronological validation block.

        The selected candidate remains the one fitted on the fit block and
        calibrated on the calibration block.  Validation is used only for
        challenger selection and reliability bounds; it is not silently folded
        back into the estimator.
        """

        _, valid, baseline, kronos = self._prepare(
            frame,
            label_column=label_column,
            end_time_column=end_time_column,
            baseline_features=baseline_features,
            kronos_features=kronos_features,
            time_column=time_column,
            session_column=session_column,
            side_column=side_column,
            checkpoint_column=checkpoint_column,
        )
        sessions = pd.DatetimeIndex(
            valid["__session"].unique()
        ).sort_values()
        calibration_count = max(
            min_calibration_sessions, int(len(sessions) * 0.15)
        )
        validation_count = max(
            min_validation_sessions, int(len(sessions) * 0.15)
        )
        fit_count = len(sessions) - calibration_count - validation_count
        if fit_count < min_fit_sessions:
            raise ValueError("insufficient sessions for final nested fit")
        fit_sessions = sessions[:fit_count]
        calibration_sessions = sessions[
            fit_count : fit_count + calibration_count
        ]
        validation_sessions = sessions[fit_count + calibration_count :]
        embargo = pd.Timedelta(days=float(embargo_days))
        fit_idx = _purge_before(
            _positions_for_sessions(valid["__session"], fit_sessions),
            times=valid["__time"],
            end_times=valid["__end_time"],
            later_start=calibration_sessions[0],
            embargo=embargo,
        )
        calibration_idx = _purge_before(
            _positions_for_sessions(
                valid["__session"], calibration_sessions
            ),
            times=valid["__time"],
            end_times=valid["__end_time"],
            later_start=validation_sessions[0],
            embargo=embargo,
        )
        validation_idx = _positions_for_sessions(
            valid["__session"], validation_sessions
        )
        if not all(len(x) for x in (fit_idx, calibration_idx, validation_idx)):
            raise ValueError("empty block after final-fit embargo")
        y = valid["__label"].to_numpy(dtype=int)
        fit = valid.iloc[fit_idx]
        calibration = valid.iloc[calibration_idx]
        validation = valid.iloc[validation_idx]
        definitions = _candidate_definitions(
            baseline, kronos, self.backends
        )
        fitted: list[tuple[_FittedCandidate, dict, np.ndarray]] = []
        for number, definition in enumerate(definitions):
            try:
                candidate = _fit_candidate(
                    definition,
                    fit,
                    y[fit_idx],
                    session_uniqueness_weights(fit["__session"]),
                    calibration,
                    y[calibration_idx],
                    session_uniqueness_weights(
                        calibration["__session"]
                    ),
                    seed=self.seed + number,
                )
                p = candidate.predict(validation)
                metrics = probability_metrics(
                    y[validation_idx],
                    p,
                    rank_groups=validation[
                        ["__session", "__checkpoint"]
                    ],
                    sessions=validation["__session"],
                )
                fitted.append((candidate, metrics, p))
            except Exception:
                continue
        if not fitted:
            raise ValueError("no final challenger could be fitted")
        chosen, validation_metrics, p_validation = min(
            fitted,
            key=lambda item: (
                float(item[1]["brier"]),
                float(item[1]["log_loss"]),
                item[0].definition.complexity,
            ),
        )
        reliability = SessionBlockReliability(
            bins=self.reliability_bins,
            confidence_z=self.reliability_confidence_z,
            min_sessions=self.reliability_min_sessions,
        ).fit(
            p_validation,
            y[validation_idx],
            validation["__session"],
        )
        self.fitted_ = chosen
        self.reliability_ = reliability
        self.baseline_features_ = baseline
        self.kronos_features_ = kronos
        self.side_column_ = side_column
        self.checkpoint_column_ = checkpoint_column
        final_metrics = {
            "status": "research_only",
            "selected_candidate": chosen.definition.name,
            "selected_tier": chosen.definition.tier,
            "validation": validation_metrics,
            "n_fit": int(len(fit)),
            "n_calibration": int(len(calibration)),
            "n_validation": int(len(validation)),
            "training_cutoff": pd.Timestamp(
                valid["__time"].max()
            ).isoformat(),
            "reliability": reliability.records(),
        }
        self.metrics["final_fit"] = final_metrics
        return final_metrics

    def predict(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Predict point and session-block lower-bound probabilities."""

        if self.fitted_ is None or self.reliability_ is None:
            raise RuntimeError("fit_final must be called before predict")
        if self.side_column_ is None or self.checkpoint_column_ is None:
            raise RuntimeError("fitted feature schema is incomplete")
        required = set(
            self.fitted_.definition.features
            + (self.side_column_, self.checkpoint_column_)
        )
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(f"prediction frame missing: {sorted(missing)}")
        work = frame.copy()
        work["__side"] = work[self.side_column_].astype("string")
        work["__checkpoint"] = work[self.checkpoint_column_].astype("string")
        probability = self.fitted_.predict(work)
        lower = self.reliability_.lower_bound(probability)
        return pd.DataFrame(
            {
                "probability": probability,
                "probability_lower": lower,
                "selected_candidate": self.fitted_.definition.name,
                "selected_tier": self.fitted_.definition.tier,
            },
            index=frame.index,
        )

    def save(self, path: Path) -> None:
        """Persist a fitted research artifact."""

        if self.fitted_ is None:
            raise RuntimeError("no final model to save")
        import joblib

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: Path) -> "NestedMoverDirectionModel":
        import joblib

        model = joblib.load(Path(path))
        if not isinstance(model, cls):
            raise TypeError("artifact is not a NestedMoverDirectionModel")
        return model
