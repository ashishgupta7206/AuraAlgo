"""Market-regime model: Gaussian Mixture over daily volatility/trend/volume.

Chosen over HMM for stability and zero extra dependencies (see ML_DESIGN.md #5/#6).
Regimes are canonically ordered by volatility and named calm/normal/volatile so
ids are comparable across retrains. Used both as model features and as a report
dimension ("what kind of market does the strategy work in").
"""

from __future__ import annotations

import numpy as np
import pandas as pd

REGIME_NAMES = ["calm", "normal", "volatile", "extreme"]  # first n_components used


def daily_regime_features(daily: pd.DataFrame) -> pd.DataFrame:
    """Per-day feature rows from a daily OHLCV frame (causal, trailing)."""
    c = daily["close"]
    ret = np.log(c / c.shift(1))
    feats = pd.DataFrame(index=daily.index)
    feats["vol20"] = ret.rolling(20).std() * np.sqrt(252) * 100
    feats["ret20"] = (c / c.shift(20) - 1.0) * 100
    feats["vol_ratio20"] = daily["volume"] / daily["volume"].rolling(20).mean()
    feats["hl_range20"] = ((daily["high"] - daily["low"]) / c).rolling(20).mean() * 100
    return feats.dropna()


class RegimeModel:
    def __init__(self, n_components: int = 3, seed: int = 42):
        self.n_components = n_components
        self.seed = seed
        self.scaler = None
        self.gmm = None
        self.order = None  # component index -> canonical rank (by vol)

    def fit(self, daily_frames: list[pd.DataFrame]) -> "RegimeModel":
        from sklearn.mixture import GaussianMixture
        from sklearn.preprocessing import StandardScaler

        rows = pd.concat([daily_regime_features(d) for d in daily_frames if len(d) >= 40])
        rows = rows.replace([np.inf, -np.inf], np.nan).dropna()
        if len(rows) < 50 * self.n_components:
            raise ValueError(f"not enough daily rows ({len(rows)}) to fit regimes")
        self.scaler = StandardScaler().fit(rows.values)
        X = self.scaler.transform(rows.values)
        self.gmm = GaussianMixture(
            n_components=self.n_components, covariance_type="full",
            random_state=self.seed, n_init=3,
        ).fit(X)
        # canonical order: ascending mean vol20 (first scaled column)
        vol_means = self.gmm.means_[:, 0]
        self.order = {comp: rank for rank, comp in enumerate(np.argsort(vol_means))}
        return self

    def _predict_row(self, row: np.ndarray) -> tuple[int, np.ndarray]:
        X = self.scaler.transform(row.reshape(1, -1))
        probs_raw = self.gmm.predict_proba(X)[0]
        probs = np.zeros(self.n_components)
        for comp, rank in self.order.items():
            probs[rank] = probs_raw[comp]
        return int(np.argmax(probs)), probs

    def regime_of(self, daily: pd.DataFrame) -> tuple[int, str, np.ndarray] | None:
        """Regime for the LAST row of a daily frame. None if insufficient history."""
        feats = daily_regime_features(daily)
        if feats.empty or self.gmm is None:
            return None
        rid, probs = self._predict_row(feats.iloc[-1].values)
        return rid, REGIME_NAMES[rid], probs

    def feature_dict(self, daily: pd.DataFrame | None) -> dict[str, float]:
        """Regime features to merge into the meta-model feature vector."""
        out = {"regime_id": np.nan}
        for i in range(self.n_components):
            out[f"regime_p_{REGIME_NAMES[i]}"] = np.nan
        if daily is None or self.gmm is None:
            return out
        res = self.regime_of(daily)
        if res is None:
            return out
        rid, _, probs = res
        out["regime_id"] = float(rid)
        for i in range(self.n_components):
            out[f"regime_p_{REGIME_NAMES[i]}"] = float(probs[i])
        return out
