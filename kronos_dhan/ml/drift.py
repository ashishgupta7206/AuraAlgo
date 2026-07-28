"""Concept-drift monitoring via Population Stability Index (PSI).

The meta-model was trained on one market; when live feature distributions
shift materially (regime change, liquidity change, new volatility structure),
its probabilities stop meaning anything. PSI per feature between the training
reference and recent live signals gives an early alarm — the autonomous loop
halts or warns based on it (no human required to notice).

Rule of thumb: PSI < 0.10 stable | 0.10-0.25 warn | >= 0.25 drift.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

STABLE, WARN, DRIFT = "stable", "warn", "drift"


def psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    ref = reference[~np.isnan(reference)]
    cur = current[~np.isnan(current)]
    if len(ref) < 50 or len(cur) < 20:
        return float("nan")
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return float("nan")
    edges[0], edges[-1] = -np.inf, np.inf
    p = np.histogram(ref, bins=edges)[0] / len(ref)
    q = np.histogram(cur, bins=edges)[0] / len(cur)
    p = np.clip(p, 1e-4, None)
    q = np.clip(q, 1e-4, None)
    return float(np.sum((p - q) * np.log(p / q)))


class DriftMonitor:
    """Stores training-time feature distributions; scores recent live data."""

    def __init__(self, max_ref_rows: int = 3000):
        self.max_ref_rows = max_ref_rows
        self.reference: dict[str, np.ndarray] = {}

    def fit(self, X: pd.DataFrame) -> "DriftMonitor":
        n = len(X)
        take = X if n <= self.max_ref_rows else X.sample(self.max_ref_rows, random_state=0)
        self.reference = {
            c: take[c].to_numpy(dtype=float) for c in X.columns
            if pd.api.types.is_numeric_dtype(X[c])
        }
        return self

    def score(self, recent: pd.DataFrame) -> tuple[float, str, pd.Series]:
        """(overall score = mean of 5 worst PSIs, verdict, per-feature PSIs)."""
        scores = {}
        for c, ref in self.reference.items():
            if c in recent.columns:
                scores[c] = psi(ref, recent[c].to_numpy(dtype=float))
        s = pd.Series(scores).dropna().sort_values(ascending=False)
        if s.empty:
            return float("nan"), WARN, s
        overall = float(s.head(5).mean())
        verdict = STABLE if overall < 0.10 else (WARN if overall < 0.25 else DRIFT)
        return overall, verdict, s
