"""Frozen causal ML challenger for the intraday mover thesis.

The model is fit on 2023 only.  A fixed selection threshold is derived from
2023 predictions, then tested sequentially on 2024 and 2025.  The 2026 parquet
rows are not loaded unless both pre-holdout years pass their locked gates.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from kronos_dhan.config import CACHE_DIR

INPUT = CACHE_DIR / "option_mover" / "underlying_study" / "events.parquet"
OUT = CACHE_DIR / "option_mover" / "underlying_study"
HORIZON = 12
TARGET = f"return_{HORIZON}bar_pct"
FIT_END = pd.Timestamp("2023-12-31 23:59:59")
DEVELOPMENT_END = pd.Timestamp("2025-12-31 23:59:59")
MIN_EVENTS_YEAR = 300
MIN_SESSIONS_YEAR = 150
MIN_HAC_T_YEAR = 1.5
HOLDOUT_MIN_EVENTS = 150
HOLDOUT_MIN_SESSIONS = 75
HOLDOUT_MIN_HAC_T = 1.5
MIN_P_WIN = 0.52
TRAIN_SCORE_QUANTILE = 0.80
BOOTSTRAP_SAMPLES = 2_000
SEED = 20260728

NUMERIC_FEATURES = [
    "rank_return_pct",
    "distance_vwap_atr",
    "bar_range_atr",
    "volume_ratio",
    "atr_pct",
    "minutes_from_open",
    "selection_rank",
    "selection_return_pct",
    "selection_checkpoint_minute",
    "selection_accumulated_count",
    "structure_risk_pct",
    "atr_risk_pct",
]
CATEGORICAL_FEATURES = ["source_setup", "direction", "selection_side"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def _read_through(end: pd.Timestamp) -> pd.DataFrame:
    try:
        frame = pd.read_parquet(
            INPUT,
            filters=[("timestamp", "<=", end.to_pydatetime())],
        )
    except (TypeError, ValueError):
        frame = pd.read_parquet(INPUT)
        frame = frame[pd.to_datetime(frame["timestamp"]).le(end)]
    frame["timestamp"] = pd.to_datetime(frame["timestamp"])
    frame["source_signal_time"] = pd.to_datetime(frame["source_signal_time"])
    return frame


def build_examples(frame: pd.DataFrame) -> pd.DataFrame:
    actual = frame[frame["sample"].eq("setup")].copy()
    placebo = frame[frame["sample"].eq("time_placebo")][
        ["source_event_id", TARGET]
    ].copy()
    placebo = placebo.rename(columns={TARGET: "time_placebo_return_pct"})
    examples = actual.merge(
        placebo,
        on="source_event_id",
        how="inner",
        validate="one_to_one",
    )
    examples["paired_delta_pct"] = (
        examples[TARGET] - examples["time_placebo_return_pct"]
    )
    examples["win"] = examples[TARGET].gt(0).astype(int)
    examples = examples.dropna(subset=[TARGET, "paired_delta_pct"])
    return examples.sort_values(["timestamp", "symbol", "source_setup"]).reset_index(
        drop=True
    )


def _preprocessor() -> ColumnTransformer:
    numeric = Pipeline([("imputer", SimpleImputer(strategy="median"))])
    categorical = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )
    return ColumnTransformer(
        [
            ("numeric", numeric, NUMERIC_FEATURES),
            ("categorical", categorical, CATEGORICAL_FEATURES),
        ],
        sparse_threshold=0.0,
    )


def _regressor() -> Pipeline:
    return Pipeline(
        [
            ("features", _preprocessor()),
            (
                "model",
                HistGradientBoostingRegressor(
                    learning_rate=0.05,
                    max_iter=200,
                    max_leaf_nodes=15,
                    min_samples_leaf=100,
                    l2_regularization=1.0,
                    early_stopping=False,
                    random_state=SEED,
                ),
            ),
        ]
    )


def _classifier() -> Pipeline:
    return Pipeline(
        [
            ("features", _preprocessor()),
            (
                "model",
                HistGradientBoostingClassifier(
                    learning_rate=0.05,
                    max_iter=200,
                    max_leaf_nodes=15,
                    min_samples_leaf=100,
                    l2_regularization=1.0,
                    early_stopping=False,
                    random_state=SEED,
                ),
            ),
        ]
    )


def session_weights(frame: pd.DataFrame) -> np.ndarray:
    sessions = frame["source_signal_time"].dt.normalize()
    counts = sessions.map(sessions.value_counts())
    weights = 1.0 / counts.to_numpy(dtype=float)
    return weights / weights.mean()


def predict(
    examples: pd.DataFrame,
    actual_model: Pipeline,
    delta_model: Pipeline,
    win_model: Pipeline,
) -> pd.DataFrame:
    result = examples.copy()
    result["predicted_return_pct"] = actual_model.predict(result[FEATURES])
    result["predicted_delta_pct"] = delta_model.predict(result[FEATURES])
    result["predicted_win_probability"] = win_model.predict_proba(
        result[FEATURES]
    )[:, 1]
    result["model_score"] = (
        result["predicted_return_pct"] + result["predicted_delta_pct"]
    )
    return result


def select(predictions: pd.DataFrame, score_threshold: float) -> pd.DataFrame:
    selected = predictions[
        predictions["predicted_win_probability"].ge(MIN_P_WIN)
        & predictions["predicted_return_pct"].gt(0)
        & predictions["predicted_delta_pct"].gt(0)
        & predictions["model_score"].ge(score_threshold)
    ].copy()
    # Baseline and a named setup can fire for the same stock and timestamp.  A
    # live engine can take only the highest-scored one without future knowledge.
    return (
        selected.sort_values(
            ["timestamp", "symbol", "model_score"],
            ascending=[True, True, False],
        )
        .drop_duplicates(["timestamp", "symbol"], keep="first")
        .sort_values(["timestamp", "symbol"])
    )


def hac_t_stat(values: pd.Series, lags: int = 12) -> float:
    array = pd.to_numeric(values, errors="coerce").dropna().to_numpy(dtype=float)
    if len(array) < 3:
        return float("nan")
    residuals = array - array.mean()
    n = len(array)
    variance = float(residuals @ residuals) / n
    for lag in range(1, min(lags, n - 1) + 1):
        covariance = float(residuals[lag:] @ residuals[:-lag]) / n
        variance += 2.0 * (1.0 - lag / (lags + 1.0)) * covariance
    if variance <= 0 or not np.isfinite(variance):
        return float("nan")
    return float(array.mean() / math.sqrt(variance / n))


def weekly_lcb(frame: pd.DataFrame) -> float:
    weekly = frame.assign(
        week=frame["source_signal_time"].dt.to_period("W")
    ).groupby("week")["paired_delta_pct"].mean().dropna()
    if len(weekly) < 10:
        return float("nan")
    values = weekly.to_numpy(dtype=float)
    rng = np.random.default_rng(SEED)
    means = np.empty(BOOTSTRAP_SAMPLES)
    for index in range(BOOTSTRAP_SAMPLES):
        means[index] = rng.choice(values, len(values), replace=True).mean()
    return float(np.quantile(means, 0.025))


def metrics(selected: pd.DataFrame) -> dict:
    daily = selected.assign(
        session=selected["source_signal_time"].dt.normalize()
    ).groupby("session")[TARGET].mean().sort_index()
    return {
        "events": int(len(selected)),
        "sessions": int(len(daily)),
        "mean_return_pct": float(selected[TARGET].mean()),
        "positive_rate": float(selected[TARGET].gt(0).mean()),
        "mean_paired_delta_pct": float(selected["paired_delta_pct"].mean()),
        "paired_weekly_delta_lcb_95_pct": weekly_lcb(selected),
        "daily_hac_t": hac_t_stat(daily),
        "calls": int(selected["direction"].eq("call").sum()),
        "puts": int(selected["direction"].eq("put").sum()),
        "symbols": int(selected["symbol"].nunique()),
    }


def passes(result: dict, *, holdout: bool = False) -> bool:
    minimum_events = HOLDOUT_MIN_EVENTS if holdout else MIN_EVENTS_YEAR
    minimum_sessions = HOLDOUT_MIN_SESSIONS if holdout else MIN_SESSIONS_YEAR
    minimum_hac = HOLDOUT_MIN_HAC_T if holdout else MIN_HAC_T_YEAR
    return bool(
        result["events"] >= minimum_events
        and result["sessions"] >= minimum_sessions
        and result["mean_return_pct"] > 0
        and result["mean_paired_delta_pct"] > 0
        and result["paired_weekly_delta_lcb_95_pct"] > 0
        and result["daily_hac_t"] >= minimum_hac
        and result["calls"] > 0
        and result["puts"] > 0
    )


def run() -> dict:
    study_summary = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))
    if study_summary.get("status") != "complete" or study_summary.get("failure_count"):
        raise RuntimeError("underlying study is incomplete; refusing ML challenger")

    development = build_examples(_read_through(DEVELOPMENT_END))
    fit = development[development["timestamp"].le(FIT_END)].copy()
    if fit.empty or fit["win"].nunique() != 2:
        raise RuntimeError("2023 fit sample is missing or single-class")
    weights = session_weights(fit)
    actual_model = _regressor()
    delta_model = _regressor()
    win_model = _classifier()
    actual_model.fit(fit[FEATURES], fit[TARGET], model__sample_weight=weights)
    delta_model.fit(
        fit[FEATURES],
        fit["paired_delta_pct"],
        model__sample_weight=weights,
    )
    win_model.fit(fit[FEATURES], fit["win"], model__sample_weight=weights)

    fit_predictions = predict(fit, actual_model, delta_model, win_model)
    threshold_pool = fit_predictions[
        fit_predictions["predicted_win_probability"].ge(0.5)
        & fit_predictions["predicted_return_pct"].gt(0)
        & fit_predictions["predicted_delta_pct"].gt(0)
    ]["model_score"]
    if threshold_pool.empty:
        raise RuntimeError("model produced no positive 2023 threshold candidates")
    score_threshold = float(threshold_pool.quantile(TRAIN_SCORE_QUANTILE))

    evaluations: list[dict] = []
    pre_holdout_passed = True
    selected_outputs: list[pd.DataFrame] = []
    for year in (2024, 2025):
        year_examples = development[development["timestamp"].dt.year.eq(year)]
        year_selected = select(
            predict(year_examples, actual_model, delta_model, win_model),
            score_threshold,
        )
        result = metrics(year_selected)
        result["year"] = year
        result["passed"] = passes(result)
        evaluations.append(result)
        year_selected = year_selected.assign(evaluation_year=year)
        selected_outputs.append(year_selected)
        if not result["passed"]:
            pre_holdout_passed = False
            break

    holdout_loaded = False
    holdout_passed = False
    if pre_holdout_passed and len(evaluations) == 2:
        holdout_loaded = True
        full = build_examples(_read_through(pd.Timestamp("2026-12-31 23:59:59")))
        holdout_examples = full[full["timestamp"].dt.year.eq(2026)]
        holdout_selected = select(
            predict(holdout_examples, actual_model, delta_model, win_model),
            score_threshold,
        )
        result = metrics(holdout_selected)
        result["year"] = 2026
        result["passed"] = passes(result, holdout=True)
        evaluations.append(result)
        holdout_passed = bool(result["passed"])
        selected_outputs.append(holdout_selected.assign(evaluation_year=2026))

    if selected_outputs:
        pd.concat(selected_outputs, ignore_index=True).to_parquet(
            OUT / "ml_challenger_selected_events.parquet",
            index=False,
        )
    report = {
        "status": "complete",
        "fit_year": 2023,
        "fixed_horizon_bars": HORIZON,
        "features": FEATURES,
        "minimum_win_probability": MIN_P_WIN,
        "training_score_quantile": TRAIN_SCORE_QUANTILE,
        "frozen_score_threshold": score_threshold,
        "session_balanced_training_weights": True,
        "evaluations": evaluations,
        "holdout_2026_loaded": holdout_loaded,
        "option_history_fetch_authorized": holdout_passed,
    }
    (OUT / "ml_challenger_summary.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    run()
