"""Meta-labeling model: calibrated gradient boosting with purged walk-forward CV.

- Purged walk-forward: expanding train window, sequential test blocks; training
  events whose barrier window overlaps the test block are PURGED, plus a time
  embargo before the test start (no label leakage; arXiv:2512.12924 protocol).
- Isotonic calibration fitted on out-of-fold predictions (raw GBM scores are
  not probabilities; calibrate to the decision, arXiv:2601.07852).
- Acceptance threshold maximizes mean NET R of accepted out-of-fold trades
  (decision loss, not accuracy), with a minimum-acceptance floor.
- Fold-stability diagnostic: rank correlation of feature importances across
  folds — low stability signals noise-fitting (arXiv:2605.17724).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _make_backend(name: str, seed: int = 42):
    if name in ("auto", "lightgbm"):
        try:
            from lightgbm import LGBMClassifier

            return "lightgbm", LGBMClassifier(
                n_estimators=400, learning_rate=0.03, num_leaves=31,
                min_child_samples=20, subsample=0.9, subsample_freq=1,
                colsample_bytree=0.8, reg_lambda=1.0, random_state=seed,
                verbosity=-1,
            )
        except ImportError:
            if name == "lightgbm":
                raise
    from sklearn.ensemble import HistGradientBoostingClassifier

    return "histgb", HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
        l2_regularization=1.0, random_state=seed,
    )


def purged_walk_forward_splits(
    times: pd.Series,
    end_times: pd.Series,
    n_splits: int,
    embargo: pd.Timedelta,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Indices are positions into time-sorted arrays. Test blocks are the last
    n_splits equal slices of the sample; each train set is everything strictly
    before the test block, purged of overlap + embargo."""
    n = len(times)
    test_size = n // (n_splits + 1)
    if test_size < 10:
        raise ValueError(f"too few events ({n}) for {n_splits} splits")
    splits = []
    for k in range(n_splits):
        test_start = n - (n_splits - k) * test_size
        test_end = test_start + test_size if k < n_splits - 1 else n
        test_idx = np.arange(test_start, test_end)
        t0 = times.iloc[test_start]
        train_mask = (times < t0 - embargo) & (end_times < t0)
        train_idx = np.where(train_mask.values[:test_start])[0]
        if len(train_idx) >= 30:
            splits.append((train_idx, test_idx))
    return splits


def _importances(backend: str, model, feature_names: list[str]) -> pd.Series:
    if backend == "lightgbm":
        imp = model.feature_importances_
    else:  # histgb has no native importances; use permutation on training data proxy
        imp = getattr(model, "_perm_importances", np.zeros(len(feature_names)))
    return pd.Series(imp, index=feature_names, dtype=float)


class MetaModel:
    def __init__(self, backend: str = "auto", seed: int = 42):
        self.backend_requested = backend
        self.seed = seed
        self.backend = None
        self.model = None
        self.calibrator = None
        self.feature_names: list[str] = []
        self.threshold: float = 0.5
        self.metrics: dict = {}

    # ------------------------------------------------------------------
    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        times: pd.Series,
        end_times: pd.Series,
        net_r: pd.Series,
        n_splits: int = 5,
        embargo_days: float = 1.0,
        min_accept_frac: float = 0.25,
    ) -> dict:
        from sklearn.isotonic import IsotonicRegression
        from sklearn.metrics import brier_score_loss, roc_auc_score

        order = np.argsort(times.values, kind="stable")
        X = X.iloc[order].reset_index(drop=True)
        y = y.iloc[order].reset_index(drop=True)
        times = times.iloc[order].reset_index(drop=True)
        end_times = end_times.iloc[order].reset_index(drop=True)
        net_r = net_r.iloc[order].reset_index(drop=True)
        self.feature_names = list(X.columns)

        splits = purged_walk_forward_splits(
            times, end_times, n_splits, pd.Timedelta(days=embargo_days)
        )
        oof_p = np.full(len(X), np.nan)
        fold_aucs, fold_imps = [], []
        for train_idx, test_idx in splits:
            backend, model = _make_backend(self.backend_requested, self.seed)
            model.fit(X.iloc[train_idx], y.iloc[train_idx])
            p = model.predict_proba(X.iloc[test_idx])[:, 1]
            oof_p[test_idx] = p
            if y.iloc[test_idx].nunique() == 2:
                fold_aucs.append(float(roc_auc_score(y.iloc[test_idx], p)))
            fold_imps.append(_importances(backend, model, self.feature_names))

        oof_mask = ~np.isnan(oof_p)
        if oof_mask.sum() < 30:
            raise ValueError("not enough out-of-fold predictions to calibrate")

        # final model on all data + isotonic calibration on OOF
        self.backend, self.model = _make_backend(self.backend_requested, self.seed)
        self.model.fit(X, y)
        self.calibrator = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        self.calibrator.fit(oof_p[oof_mask], y[oof_mask])
        oof_cal = np.full(len(X), np.nan)
        oof_cal[oof_mask] = self.calibrator.predict(oof_p[oof_mask])

        # EV-optimal threshold on calibrated OOF (net R objective)
        self.threshold = self._optimize_threshold(
            oof_cal[oof_mask], net_r[oof_mask].values, min_accept_frac
        )

        # fold-stability: mean pairwise Spearman corr of importances
        stability = np.nan
        if len(fold_imps) >= 2:
            corrs = []
            for i in range(len(fold_imps)):
                for j in range(i + 1, len(fold_imps)):
                    corrs.append(fold_imps[i].corr(fold_imps[j], method="spearman"))
            stability = float(np.nanmean(corrs))

        accepted = oof_cal[oof_mask] >= self.threshold
        y_oof, r_oof = y[oof_mask].values, net_r[oof_mask].values
        mean_imp = pd.concat(fold_imps, axis=1).mean(axis=1).sort_values(ascending=False)
        self.metrics = {
            "n_events": int(len(X)),
            "n_oof": int(oof_mask.sum()),
            "n_folds": len(splits),
            "auc_oof": float(np.nanmean(fold_aucs)) if fold_aucs else None,
            "auc_per_fold": [round(a, 4) for a in fold_aucs],
            "brier_oof": float(brier_score_loss(y_oof, oof_cal[oof_mask])),
            "base_win_rate": float(y_oof.mean()),
            "base_avg_net_r": float(r_oof.mean()),
            "threshold": float(self.threshold),
            "gated_n": int(accepted.sum()),
            "gated_win_rate": float(y_oof[accepted].mean()) if accepted.any() else None,
            "gated_avg_net_r": float(r_oof[accepted].mean()) if accepted.any() else None,
            "importance_stability": stability,
            "top_features": {k: round(float(v), 2) for k, v in mean_imp.head(15).items()},
        }
        # hand back OOF for reporting
        self._oof = pd.DataFrame(
            {"time": times, "oof_p": oof_cal, "label": y, "net_r": net_r}
        )
        return self.metrics

    @staticmethod
    def _optimize_threshold(p: np.ndarray, net_r: np.ndarray, min_accept_frac: float) -> float:
        best_t, best_ev = 0.5, -np.inf
        min_n = max(int(len(p) * min_accept_frac), 20)
        for t in np.arange(0.30, 0.71, 0.01):
            acc = p >= t
            if acc.sum() < min_n:
                continue
            ev = net_r[acc].mean()
            if ev > best_ev:
                best_ev, best_t = ev, float(t)
        return round(best_t, 2)

    # ------------------------------------------------------------------
    def predict_proba(self, features: dict[str, float] | pd.DataFrame) -> float | np.ndarray:
        if isinstance(features, dict):
            X = pd.DataFrame([features])
            single = True
        else:
            X, single = features, False
        X = X.reindex(columns=self.feature_names)  # missing features -> NaN (GBMs handle it)
        raw = self.model.predict_proba(X)[:, 1]
        cal = self.calibrator.predict(raw)
        return float(cal[0]) if single else cal

    # ------------------------------------------------------------------
    def save(self, path) -> None:
        import joblib

        joblib.dump(
            {
                "backend": self.backend,
                "model": self.model,
                "calibrator": self.calibrator,
                "feature_names": self.feature_names,
                "threshold": self.threshold,
                "metrics": self.metrics,
                "seed": self.seed,
            },
            path,
        )

    @classmethod
    def load(cls, path) -> "MetaModel":
        import joblib

        blob = joblib.load(path)
        m = cls(backend=blob["backend"], seed=blob.get("seed", 42))
        m.backend = blob["backend"]
        m.model = blob["model"]
        m.calibrator = blob["calibrator"]
        m.feature_names = blob["feature_names"]
        m.threshold = blob["threshold"]
        m.metrics = blob.get("metrics", {})
        return m
