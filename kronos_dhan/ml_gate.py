"""Live ML gate: calibrated P(win) filter + edge-based sizing for signals.

Loads the latest trained artifact. If none exists (or ml.enabled is false) the
gate passes everything through unchanged — the system degrades gracefully to
the pure Kronos+breakout strategy.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from datetime import datetime

import pandas as pd

from .config import ROOT
from .ml.artifacts import load_latest
from .ml.features import FeatureContext, extract_features
from .ml.regimes import RegimeModel

LIVE_LOG = ROOT / "logs" / "live_signals.jsonl"


@dataclass
class GateResult:
    p_win: float | None
    threshold: float | None
    accept: bool
    regime: str | None
    size_factor: float
    note: str = ""
    features: dict = field(default_factory=dict)


def log_live_signal(symbol: str, result: "GateResult") -> None:
    """Append the signal's features to the live log — fuel for drift monitoring."""
    try:
        LIVE_LOG.parent.mkdir(exist_ok=True)
        with open(LIVE_LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps({
                "time": datetime.now().isoformat(timespec="seconds"),
                "symbol": symbol,
                "p_win": result.p_win,
                "accept": result.accept,
                "features": {k: (None if pd.isna(v) else round(float(v), 6))
                             for k, v in result.features.items()},
            }) + "\n")
    except Exception:
        pass  # logging must never break trading


class MLGate:
    def __init__(self, cfg: dict):
        self.cfg = cfg["ml"]
        self.enabled = bool(self.cfg.get("enabled", True))
        self.fail_closed = bool(self.cfg.get("fail_closed", True))
        self.ready = False
        self.block_reason = ""
        self.meta = None
        self.regime_model: RegimeModel | None = None
        if not self.enabled:
            return
        loaded = load_latest()
        if loaded is None:
            self.block_reason = (
                "no trained artifact (run `python main.py backtest` then "
                "`python main.py train`)"
            )
            print(f"ML gate BLOCKED: {self.block_reason}.")
            return
        self.meta, self.regime_model, meta_info = loaded
        metrics = {**(self.meta.metrics or {}), **(meta_info or {})}
        n_train = int(metrics.get("n_events", 0) or 0)
        min_needed = int(self.cfg.get("min_train_events", 150))
        reasons = []
        if n_train < min_needed:
            reasons.append(f"only {n_train} events (< {min_needed})")
        auc = float(metrics.get("auc_oof", float("nan")))
        min_auc = float(self.cfg.get("min_oof_auc", 0.52))
        if not math.isfinite(auc) or auc < min_auc:
            reasons.append(f"OOF AUC {auc:.3f} < {min_auc:.3f}")
        avg_net_r = float(metrics.get("gated_avg_net_r", float("nan")))
        min_net_r = float(self.cfg.get("min_oof_avg_net_r", 0.0))
        if not math.isfinite(avg_net_r) or avg_net_r <= min_net_r:
            reasons.append(f"OOF gated EV {avg_net_r:+.3f}R <= {min_net_r:+.3f}R")
        gated_n = int(metrics.get("gated_n", 0) or 0)
        min_gated_n = int(self.cfg.get("min_oof_gated_trades", 30))
        if gated_n < min_gated_n:
            reasons.append(f"only {gated_n} gated OOF trades (< {min_gated_n})")
        schema_version = int(metrics.get("backtest_schema_version", 0) or 0)
        min_schema = int(self.cfg.get("min_backtest_schema_version", 2))
        if schema_version < min_schema:
            reasons.append(
                f"backtest schema v{schema_version} < required v{min_schema}"
            )
        if reasons:
            self.block_reason = "; ".join(reasons)
            print(f"ML gate BLOCKED: {self.block_reason}.")
            return
        self.ready = True

    # ------------------------------------------------------------------
    def evaluate(self, ctx: FeatureContext) -> GateResult:
        if not self.enabled:
            return GateResult(None, None, True, None, 1.0, "gate off")
        if not self.ready or self.meta is None:
            if self.fail_closed:
                return GateResult(
                    None,
                    None,
                    False,
                    None,
                    0.0,
                    f"ML safety gate unavailable: {self.block_reason}",
                )
            return GateResult(
                None,
                None,
                True,
                None,
                1.0,
                f"gate bypassed: {self.block_reason}",
            )

        feats = extract_features(ctx)
        regime_name = None
        if self.regime_model is not None and ctx.daily is not None:
            feats.update(self.regime_model.feature_dict(ctx.daily))
            res = self.regime_model.regime_of(ctx.daily)
            if res is not None:
                regime_name = res[1]

        p = self.meta.predict_proba(feats)
        thr = float(self.meta.threshold)
        accept = p >= thr

        # edge-proportional sizing, bounded [0.5, 1.0] (fractional-Kelly spirit)
        size = 1.0
        if accept and self.cfg.get("size_by_edge", True):
            span = max(0.85 - thr, 0.05)
            size = 0.5 + 0.5 * min(1.0, max(0.0, (p - thr) / span))
        return GateResult(
            p_win=round(float(p), 3),
            threshold=thr,
            accept=bool(accept),
            regime=regime_name,
            size_factor=round(size, 2),
            note="" if accept else f"p_win {p:.2f} < threshold {thr:.2f}",
            features=feats,
        )
