"""Nested, chronological probability models for option-mover targets.

The outer fold is never used for model selection, calibration, or thresholds.
Within each expanding outer fold, fit, calibration, and validation slices are
strictly separated before the untouched test block. This fixes optimistic
calibration/model-selection reuse present in the legacy breakout meta-model.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .meta_model import purged_walk_forward_splits


@dataclass
class FittedTarget:
    target_r: int
    backend: str
    model: object
    calibrator: object
    features: list[str]
    calibration_n: int


def uniqueness_weights(symbols: pd.Series, times: pd.Series) -> np.ndarray:
    # Cross-sectional signals from one market session share the same index,
    # volatility, and liquidity shocks. Give each session unit total weight
    # instead of treating every simultaneously selected stock as independent.
    keys = pd.to_datetime(times).dt.strftime("%Y-%m-%d")
    counts = keys.map(keys.value_counts()).astype(float)
    return (1.0 / counts).to_numpy()


def expected_calibration_error(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    total = len(y)
    value = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (p >= lo) & (p < hi if hi < 1 else p <= hi)
        if mask.any():
            value += mask.mean() * abs(float(y[mask].mean()) - float(p[mask].mean()))
    return float(value) if total else float("nan")


def _model_candidates(seed: int) -> list[tuple[str, object]]:
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    models: list[tuple[str, object]] = [
        (
            "logistic",
            make_pipeline(
                SimpleImputer(strategy="median"),
                StandardScaler(),
                LogisticRegression(C=0.25, max_iter=2000, random_state=seed),
            ),
        ),
        (
            "histgb",
            make_pipeline(
                SimpleImputer(strategy="median"),
                HistGradientBoostingClassifier(
                    max_iter=250,
                    learning_rate=0.04,
                    max_leaf_nodes=15,
                    min_samples_leaf=30,
                    l2_regularization=2.0,
                    random_state=seed,
                ),
            ),
        ),
    ]
    try:
        from lightgbm import LGBMClassifier

        models.append(
            (
                "lightgbm",
                LGBMClassifier(
                    n_estimators=300,
                    learning_rate=0.03,
                    num_leaves=15,
                    min_child_samples=30,
                    colsample_bytree=0.75,
                    reg_lambda=2.0,
                    random_state=seed,
                    verbosity=-1,
                ),
            )
        )
    except ImportError:
        pass
    return models


def _fit_with_weights(model: object, X: pd.DataFrame, y: pd.Series, weights: np.ndarray) -> None:
    try:
        model.fit(X, y, sample_weight=weights)
    except (TypeError, ValueError):
        last_name = model.steps[-1][0] if hasattr(model, "steps") else ""
        model.fit(X, y, **({f"{last_name}__sample_weight": weights} if last_name else {}))


def _calibrator(raw: np.ndarray, y: np.ndarray):
    if len(y) >= 500 and len(np.unique(raw)) >= 10:
        from sklearn.isotonic import IsotonicRegression

        model = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1)
        model.fit(raw, y)
        return model
    from sklearn.linear_model import LogisticRegression

    model = LogisticRegression(C=0.5, max_iter=1000)
    model.fit(raw.reshape(-1, 1), y)
    return model


def _calibrate(model: object, raw: np.ndarray) -> np.ndarray:
    if hasattr(model, "out_of_bounds"):
        return np.asarray(model.predict(raw), dtype=float)
    return np.asarray(model.predict_proba(raw.reshape(-1, 1))[:, 1], dtype=float)


class NestedOptionMetaModel:
    TARGETS = (1, 2, 3, 4)

    def __init__(self, seed: int = 42):
        self.seed = seed
        self.models: dict[int, FittedTarget] = {}
        self.metrics: dict = {}
        self.feature_names: list[str] = []

    def evaluate(
        self,
        X: pd.DataFrame,
        labels: pd.DataFrame,
        *,
        times: pd.Series,
        end_times: pd.Series,
        symbols: pd.Series,
        n_splits: int = 5,
        embargo_days: float = 2.0,
    ) -> pd.DataFrame:
        from sklearn.metrics import brier_score_loss, roc_auc_score

        order = np.argsort(pd.to_datetime(times).values, kind="stable")
        X = X.iloc[order].reset_index(drop=True)
        labels = labels.iloc[order].reset_index(drop=True)
        times = pd.to_datetime(times.iloc[order]).reset_index(drop=True)
        end_times = pd.to_datetime(end_times.iloc[order]).reset_index(drop=True)
        symbols = symbols.iloc[order].reset_index(drop=True)
        self.feature_names = list(X.columns)
        splits = purged_walk_forward_splits(
            times, end_times, n_splits, pd.Timedelta(days=embargo_days)
        )
        if len(splits) < n_splits:
            raise ValueError(f"only {len(splits)} valid outer folds; need {n_splits}")
        oof = pd.DataFrame(
            {"time": times, "end_time": end_times, "symbol": symbols}
        )
        fold_rows = []
        for target in self.TARGETS:
            y = labels[f"hit_{target}r"].astype(int)
            oof[f"p{target}"] = np.nan
            for fold, (train_idx, test_idx) in enumerate(splits):
                fit_end = max(30, int(len(train_idx) * 0.70))
                cal_end = max(fit_end + 15, int(len(train_idx) * 0.85))
                fit_idx = train_idx[:fit_end]
                cal_idx = train_idx[fit_end:cal_end]
                validation_idx = train_idx[cal_end:]
                if (
                    len(cal_idx) < 15
                    or len(validation_idx) < 15
                    or y.iloc[fit_idx].nunique() < 2
                    or y.iloc[cal_idx].nunique() < 2
                ):
                    raise ValueError(
                        "fold lacks enough separate fit/calibration/validation observations"
                    )
                weights = uniqueness_weights(symbols.iloc[fit_idx], times.iloc[fit_idx])
                base_rate = float(y.iloc[fit_idx].mean())
                chosen = None
                for name, candidate in _model_candidates(self.seed + fold + target):
                    _fit_with_weights(candidate, X.iloc[fit_idx], y.iloc[fit_idx], weights)
                    raw_cal = candidate.predict_proba(X.iloc[cal_idx])[:, 1]
                    cal = _calibrator(raw_cal, y.iloc[cal_idx].to_numpy())
                    pred_validation = _calibrate(
                        cal,
                        candidate.predict_proba(
                            X.iloc[validation_idx]
                        )[:, 1],
                    )
                    brier = float(
                        brier_score_loss(
                            y.iloc[validation_idx],
                            pred_validation,
                        )
                    )
                    baseline_brier = float(
                        brier_score_loss(
                            y.iloc[validation_idx],
                            np.full(len(validation_idx), base_rate),
                        )
                    )
                    if brier >= baseline_brier:
                        continue
                    if chosen is None or brier < chosen[0] - 1e-6 or (
                        abs(brier - chosen[0]) <= 1e-6 and name == "logistic"
                    ):
                        chosen = (brier, name, candidate, cal)
                if chosen is None:
                    # Fail closed for this fold. The base rate remains in
                    # diagnostics, but a rejected model emits zero actionable
                    # probability so it cannot pass the trade gate.
                    p_test = np.zeros(len(test_idx))
                    backend = "base_rate_reject"
                else:
                    _, backend, model, cal = chosen
                    p_test = _calibrate(cal, model.predict_proba(X.iloc[test_idx])[:, 1])
                oof.loc[test_idx, f"p{target}"] = p_test
                fold_rows.append(
                    {
                        "target_r": target,
                        "fold": fold,
                        "backend": backend,
                        "n_train": len(fit_idx),
                        "n_calibration": len(cal_idx),
                        "n_validation": len(validation_idx),
                        "n_test": len(test_idx),
                        "brier_test": float(brier_score_loss(y.iloc[test_idx], p_test)),
                        "auc_test": (
                            float(roc_auc_score(y.iloc[test_idx], p_test))
                            if y.iloc[test_idx].nunique() == 2
                            else np.nan
                        ),
                    }
                )
            mask = oof[f"p{target}"].notna()
            self.metrics[f"target_{target}r"] = {
                "n_oos": int(mask.sum()),
                "base_rate": float(y[mask].mean()),
                "brier": float(brier_score_loss(y[mask], oof.loc[mask, f"p{target}"])),
                "ece": expected_calibration_error(
                    y[mask].to_numpy(), oof.loc[mask, f"p{target}"].to_numpy()
                ),
            }
        # Enforce a coherent target distribution per untouched outer prediction.
        cols = [f"p{x}" for x in self.TARGETS]
        values = oof[cols].to_numpy(dtype=float)
        for row in values:
            for col in range(1, len(row)):
                row[col] = min(row[col], row[col - 1])
        oof[cols] = values
        self.metrics["folds"] = fold_rows
        self.metrics["n_events"] = len(X)
        return oof

    def fit_final(
        self,
        X: pd.DataFrame,
        labels: pd.DataFrame,
        *,
        times: pd.Series,
        symbols: pd.Series,
    ) -> None:
        """Fit deployable research artifacts with a final chronological calibrator."""
        order = np.argsort(pd.to_datetime(times).values, kind="stable")
        X = X.iloc[order].reset_index(drop=True)
        labels = labels.iloc[order].reset_index(drop=True)
        times = pd.to_datetime(times.iloc[order]).reset_index(drop=True)
        symbols = symbols.iloc[order].reset_index(drop=True)
        fit_end = int(len(X) * 0.70)
        cal_end = int(len(X) * 0.85)
        if (
            fit_end < 100
            or cal_end - fit_end < 30
            or len(X) - cal_end < 30
        ):
            raise ValueError(
                "insufficient history for final fit/calibration/validation"
            )
        for target in self.TARGETS:
            y = labels[f"hit_{target}r"].astype(int)
            fit_idx = np.arange(fit_end)
            cal_idx = np.arange(fit_end, cal_end)
            validation_idx = np.arange(cal_end, len(X))
            if (
                y.iloc[fit_idx].nunique() < 2
                or y.iloc[cal_idx].nunique() < 2
            ):
                continue
            weights = uniqueness_weights(symbols.iloc[fit_idx], times.iloc[fit_idx])
            base = float(y.iloc[fit_idx].mean())
            best = None
            from sklearn.metrics import brier_score_loss

            for name, model in _model_candidates(self.seed + target):
                _fit_with_weights(model, X.iloc[fit_idx], y.iloc[fit_idx], weights)
                raw = model.predict_proba(X.iloc[cal_idx])[:, 1]
                cal = _calibrator(raw, y.iloc[cal_idx].to_numpy())
                p = _calibrate(
                    cal,
                    model.predict_proba(X.iloc[validation_idx])[:, 1],
                )
                score = float(
                    brier_score_loss(y.iloc[validation_idx], p)
                )
                baseline = float(
                    brier_score_loss(
                        y.iloc[validation_idx],
                        np.full(len(validation_idx), base),
                    )
                )
                if score < baseline and (best is None or score < best[0]):
                    best = (score, name, model, cal)
            if best is not None:
                _, name, model, cal = best
                self.models[target] = FittedTarget(
                    target,
                    name,
                    model,
                    cal,
                    list(X.columns),
                    int(
                        pd.to_datetime(times.iloc[cal_idx])
                        .dt.normalize()
                        .nunique()
                    ),
                )

    def predict(self, X: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        probabilities, lowers = {}, {}
        for target in self.TARGETS:
            fitted = self.models.get(target)
            if fitted is None:
                probabilities[target] = np.zeros(len(X))
                lowers[target] = np.zeros(len(X))
                continue
            raw = fitted.model.predict_proba(X.reindex(columns=fitted.features))[:, 1]
            p = _calibrate(fitted.calibrator, raw)
            margin = 1.645 * np.sqrt(np.maximum(p * (1 - p), 1e-6) / fitted.calibration_n)
            probabilities[target] = p
            lowers[target] = np.clip(p - margin, 0, 1)
        for mapping in (probabilities, lowers):
            for target in (2, 3, 4):
                mapping[target] = np.minimum(mapping[target], mapping[target - 1])
        return pd.DataFrame(probabilities), pd.DataFrame(lowers)

    def save_registry(self, path: Path, *, training_cutoff: pd.Timestamp) -> None:
        import joblib

        path.mkdir(parents=True, exist_ok=True)
        artifact = path / "model.joblib"
        joblib.dump(self, artifact)
        digest = hashlib.sha256(artifact.read_bytes()).hexdigest()
        schema = hashlib.sha256(
            json.dumps(self.feature_names, separators=(",", ":")).encode()
        ).hexdigest()
        manifest = {
            "status": "research_only",
            "training_cutoff": pd.Timestamp(training_cutoff).isoformat(),
            "artifact_sha256": digest,
            "feature_schema_sha256": schema,
            "features": self.feature_names,
            "targets": sorted(self.models),
            "metrics": self.metrics,
        }
        (path / "manifest.json").write_text(
            json.dumps(manifest, indent=2, default=str), encoding="utf-8"
        )
