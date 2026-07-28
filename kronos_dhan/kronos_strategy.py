"""Kronos-primary strategy: vol-normalized multi-timeframe composite scoring.

The research-grounded way to trade Kronos forecasts directly (see the Kronos
paper's own evaluation, arXiv:2508.02739): treat each forecast as a RANKING
signal, normalize by volatility so timeframes are comparable, combine across
timeframes, and trade only the strongest names.

Per timeframe:
    norm_tf = exp_move_pct / (per-bar ATR% * sqrt(pred_len))
i.e., the forecast move expressed in "volatility units" over its own horizon
(a forecast Sharpe). Composite = weight-averaged norm across timeframes;
consensus = fraction of timeframes agreeing on direction.

Trade plan without a broken level: ATR-based stop (entry - k*ATR14) and
R-multiple target, optionally tightened to the nearest clustered resistance.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import pandas as pd

from .kronos_model import Forecast
from .ml.features import atr

DEFAULT_TF_WEIGHTS = {
    "5m": 0.5, "15m": 0.75, "30m": 1.0, "1h": 1.25, "2h": 1.25, "3h": 1.5, "1d": 2.0,
}


@dataclass
class CompositeScore:
    score: float                 # weighted mean of vol-normalized forecasts
    consensus: float             # fraction of timeframes forecasting up
    n_timeframes: int
    per_tf: dict[str, float] = field(default_factory=dict)

    def __repr__(self) -> str:
        tf = " ".join(f"{k}:{v:+.2f}" for k, v in self.per_tf.items())
        return f"KronosScore({self.score:+.3f}, consensus={self.consensus:.0%}, [{tf}])"


class KronosScorer:
    def __init__(self, cfg: dict):
        strat = cfg.get("strategy") or {}
        self.weights = dict(DEFAULT_TF_WEIGHTS)
        self.weights.update(strat.get("tf_weights") or {})
        self.tf_cfg = cfg["timeframes"]

    def composite(
        self,
        forecasts: dict[str, Forecast | None],
        data: dict[str, pd.DataFrame],
    ) -> CompositeScore | None:
        per_tf: dict[str, float] = {}
        num = den = ups = n = 0.0
        for tf, fc in forecasts.items():
            if fc is None:
                continue
            df = data.get(tf)
            if df is None or len(df) < 20:
                continue
            a = atr(df, 14).iloc[-1]
            close = float(df["close"].iloc[-1])
            if not close or math.isnan(a) or a <= 0:
                continue
            natr_bar_pct = a / close * 100.0
            horizon_vol = natr_bar_pct * math.sqrt(int(self.tf_cfg[tf]["pred_len"]))
            if horizon_vol <= 0:
                continue
            norm = fc.exp_move_pct / horizon_vol
            per_tf[tf] = round(norm, 3)
            w = float(self.weights.get(tf, 1.0))
            num += w * norm
            den += w
            ups += 1.0 if fc.exp_move_pct > 0 else 0.0
            n += 1
        if den == 0 or n == 0:
            return None
        return CompositeScore(
            score=round(num / den, 4),
            consensus=round(ups / n, 3),
            n_timeframes=int(n),
            per_tf=per_tf,
        )


def atr_trade_plan(
    trigger_df: pd.DataFrame,
    atr_stop_mult: float,
    target_r_multiple: float,
) -> tuple[float, float, float] | None:
    """(entry, stop, target) from the last closed bar using ATR risk."""
    if len(trigger_df) < 20:
        return None
    entry = float(trigger_df["close"].iloc[-1])
    a = float(atr(trigger_df, 14).iloc[-1])
    if math.isnan(a) or a <= 0:
        return None
    stop = entry - atr_stop_mult * a
    if stop <= 0 or stop >= entry:
        return None
    target = entry + target_r_multiple * (entry - stop)
    return entry, stop, target
